"""Dev-only, causal boundary regression using available endpoint kinetics.

No physical site is retained after the last contact. Two local quantities
already used by BrainCell augment voltage: the density-current slope and
the ionic contribution to dV/dt. Both precede the new voltage solve.
"""
from pathlib import Path
import json,argparse,ctypes as C,subprocess
from hashlib import sha256
import numpy as np
from itertools import combinations_with_replacement
from emit_step import digest,kernel,plan
import pf_load_screen as pf

HERE=Path(__file__).resolve().parent
DEFAULT=(0,3,6,9,13)
# [signal index, low-pass time constant in ms]; 0 means instant.
FILTERS=[(0,t) for t in [0.,.04,.12,.4,1.5,6.,24.]]+[(j,t) for j in [1,2] for t in [0.,.075,.3,2.]]
TYPES={'linear':(1,1.e-6,0.),'bilinear':(2,1.e-6,0.),
       'charge':(2,1.e-6,1.),'light':(2,1.e-5,1.)}


def kinetics(model,region,v,dt,folder):
    # Only the voltage at this *retained* site is needed to derive local gates.
    r=plan(model['states'])[0][region]
    site=r['lo']
    r.update(offset=0,hi=site+1)
    folder.mkdir(exist_ok=True,parents=True)
    z=[model['states'][k] for k in r['fields']]
    init=np.asarray([x[ids.index(site)] for _,ids,x in z])
    src='#include <cmath>\nconstexpr int fields='+str(len(z))+';\n'
    for tag,decl in [('initial','read_local(const double *w,const double *x,double *a,double *b)'),
        ({.025:'step25',.0125:'step125'}[dt],
         'advance_local(const double *v,const double *w,const double *x,double *y,double *a,double *b)')]:
        src+='static inline void '+decl+' {\n  constexpr int n=1,j=0,p=0;\n'+kernel(model,region,site,r,tag)+'\n}\n'
    (folder/'single.h').write_text(src)
    so=folder/'record.so'
    subprocess.run(['g++','-fopenmp','-ffp-contract=off','-fPIC','-O3','-shared','-std=c++17',
        '-I',str(folder),str(HERE/'sampled.cpp'),'-o',str(so)],check=True)
    fn=C.CDLL(str(so.resolve())).train
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[C.c_int]*3+[arr]*3
    fn.restype=C.c_int
    wave=np.ascontiguousarray(v.transpose(1,0,2))
    out=np.zeros(wave.shape+(2,))
    assert fn(*wave.shape,init,wave,out)==0 and np.isfinite(out).all()
    return out.transpose(1,0,2,3)


def basis(v,ab,dt):
    a,b=ab.transpose(2,0,1)
    current=a*v+b
    baseline=[-65.,float(a[0,0]),float(current[0,0])]
    signal=(np.stack([v,a,current],axis=-1)-baseline)/[100.,10.,500.]
    index,tau=np.array(FILTERS).T
    decay=np.exp(-dt/np.maximum(tau,1.e-8))
    mem=np.zeros((signal.shape[1],len(index)))
    x=np.empty(signal.shape[:2]+(len(index)+1,))
    raw=signal[:,:,index.astype(int)]
    for t,s in enumerate(raw):
        mem=decay*mem+(1-decay)*s
        x[t,:,:-1]=mem
    x[:,:,-1]=1.
    return x,baseline


def learn(x,target):
    # Keep the initial DC response fixed. The target excludes D*(v_new-v_old).
    n=len(FILTERS)
    terms=np.array([[i,n] for i in range(n)]+list(combinations_with_replacement(range(n),2)),int)
    bias=float(np.median(target[0]))
    y=(target-bias).reshape(-1)
    f=x.reshape(-1,n+1)
    M=f[:,terms[:,0]]*f[:,terms[:,1]]
    scale=np.maximum(np.sqrt((M*M).mean(axis=0)),.0025)
    M/=scale
    full=np.column_stack([M,y])
    gram=full.T@full/len(y)
    penalty=np.zeros_like(gram)
    for w,factor in ((.5,2.),(3.,8.),(15.,20.)):
        size=round(w/pf.DT)
        num=len(target)//size
        avg=full[:num*size*target.shape[1]].reshape(num,size,target.shape[1],-1).mean(1).reshape(-1,len(terms)+1)
        penalty+=factor*(avg.T@avg)/len(avg)
    for label,(order,reg,beta) in TYPES.items():
        z=n if order==1 else len(terms)
        cov=gram+beta*penalty
        th=np.linalg.solve(cov[:z,:z]+reg*np.eye(z),cov[:z,-1])
        coef=np.zeros(len(terms))
        coef[:z]=th/scale[:z]
        err=(M[:,:z]@th-y).reshape(target.shape)
        yield label,dict(pairs=terms.tolist(),coef=coef.tolist(),bias=bias,
              train_rms_pA=float(np.mean(err**2)**.5),
              train_peak_charge_fC=float(pf.DT*np.max(abs(err.sum(axis=0)))),
              amplitude_limit_pA=float(1.2*np.max(abs(target))))


def fit(a,dt):
    pf.DT=dt
    prefix=f'dev_{dt}_ref'
    info=json.loads((a.raw/(prefix+'.json')).read_text())
    raw=np.load(a.raw/(prefix+'.npy'),mmap_mode='r')
    assert sha256(raw).hexdigest()==info['traces_sha256'] and raw.shape==(round(120/dt)+1,25,62)
    assert info['labels'][7:58]==['aa117']+[f'pf{10+k*20}' for k in range(50)]
    graph=json.loads(a.graph.read_text())
    stage=a.work/str(dt)
    prof={}
    for reg,group in [('aa6',[k for k in a.keep if k==0]),('pf',[k for k in a.keep if k>0])]:
        if group:
            states=kinetics(graph,reg,raw[:-1,:,7+np.array(group)],dt,stage/reg)
            for i,k in enumerate(group):prof[k]=states[:,:,i]
    result=dict(dt=dt,filters=FILTERS,tau=[p[1] for p in FILTERS],source_sha256=info['traces_sha256'],
          model_sha256=digest(a.graph),input_sha256=info['input_sha256'],variants=[],script_sha256=digest(Path(__file__)))
    for k in a.keep:
        v=raw[:,:,7+k]
        target=pf.geometry(k)[0]*(v[1:]-raw[1:,:,8+k])
        x,base=basis(v[:-1],prof[k],dt)
        _,D=pf.passive(v[:1],k)
        for method,q in learn(x,target-D*np.diff(v,axis=0)):
            print(k,method,round(q['train_rms_pA'],6),round(q['train_peak_charge_fC'],4),flush=True)
            result['variants'].append(dict(name=f'{method}_{k}',kind=method,keep=k,direct=D,baseline=base,**q))
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/f'local_{dt}_fit.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('graph','raw','work','out'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--dt',type=float,nargs='+',default=[.025])
    p.add_argument('--keep',type=int,nargs='+',default=DEFAULT)
    a=p.parse_args()
    for dt in a.dt:fit(a,dt)
