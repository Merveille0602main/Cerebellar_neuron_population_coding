"""Development-only screen of reduced ionic states inside a one-port.

Keep inexpensive cable voltages. Evaluate active kinetics at a subset of the
locations, plus a replica driven by the port. The first distal site is NEVER
one of the selected gates. All coefficients are frozen before causal testing.
The model selection procedure must never see challenge or archive voltages.
"""
import argparse
import time
import ctypes as C
import subprocess
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from check_load import compile_load,geometry,PF,digest,HERE


def compile_sample(graph,dt,work):
    _,init,h=compile_load(graph,dt,work)
    lib=work/'sample.so'
    subprocess.run(['g++','-fopenmp','-ffp-contract=off','-fPIC','-O3','-shared','-std=c++17',
        '-I',str(work),str(HERE/'sampled.cpp'),'-o',str(lib)],check=True)
    f=C.CDLL(str(lib.resolve()))
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ia=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    f.train.argtypes=[C.c_int]*3+[array]*3
    f.train.restype=C.c_int
    f.sample_load.argtypes=[C.c_int]*4+[C.c_double]*4+[array,array,ia,array,array]
    f.sample_load.restype=C.c_int
    return f,init,h


def train(f,init,v):
    volt=np.ascontiguousarray(v[:,:,7:58].transpose(1,0,2))
    out=np.empty(volt.shape+(2,))
    assert f.train(*volt.shape,init,volt,out)==0 and np.isfinite(out).all()
    assert np.max(out[:,:,:,0])<0.
    # Moment matrices only. No reference waveform, current or state at inference.
    x=out.reshape(-1,51,2)
    a=x[:,:,0].copy()
    b=x[:,:,1].copy()
    return np.stack([d.T@d/len(d) for d in (a,b/85.,(b-50.*a)/40.)])


def weights(g,selected,penalty):
    # Homogeneous input/response is reproduced exactly to solve precision.
    h=g[np.ix_(selected,selected)]
    reg=np.mean(np.diag(h))*penalty
    sol=np.linalg.solve(h+reg*np.eye(len(h)),np.column_stack([g[selected],np.ones(len(h))]))
    w,u=sol[:,:-1],sol[:,-1]
    w+=np.outer(u,(1.-w.sum(axis=0))/u.sum())
    w[:,selected]=np.eye(len(selected))
    np.testing.assert_allclose(w.sum(axis=0),1.,atol=1.e-8)
    return w.T


def choose(g,rank,mode):
    width=len(g)
    if mode=='uniform':
        sel=np.rint(np.linspace(0,width-1,rank)).astype(int)
        if sel[1]==1:sel[1:]=np.rint(np.linspace(2,width-1,rank-1)).astype(int)
        return sel
    selected=[0]
    for j in range(1,rank):
        w=weights(g,selected,1.e-10)
        residual=np.eye(width)
        residual[:,selected]-=w
        cov=residual@g@residual.T
        score=np.diag(cov).copy()
        if mode=='priority':
            score/=1.+np.arange(width)/5.
        score[[*selected,1]]=-1.e6
        selected.append(int(np.argmax(score)))
    return np.sort(selected)


def law(moment,k,rank,mode='priority',penalty=1e-8,separate=False):
    m=50-k
    cov=moment[:,k:,k:]
    pooled=cov.sum(axis=0)
    sel=choose(pooled,rank,mode)
    assert sel[0]==0 and sel[1]>1 and len(set(sel))==len(sel)
    data=np.stack([weights(g,sel,penalty)[1:] for g in (cov[:2] if separate else (pooled,pooled))])
    return dict(keep=k,rank=rank,mode=mode,penalty=penalty,separate=separate,sites=sel.tolist(),map=data.tolist())


def simulate(f,init,law,v,dt):
    k=law['keep']
    m=50-k
    port=np.ascontiguousarray(v[:,:,7+k].T)
    n,ts=port.shape
    est=np.full((n,ts-1,5),np.nan)
    ix=np.array(law['sites'],np.int32)
    w=np.array(law['map'],float)
    assert w.shape==(2,m,len(ix))
    assert f.sample_load(ts,n,m,len(ix),geometry(k)[0],geometry(1)[0],PF[1],dt,init,port,ix,w,est)==0
    return est


def grade(f,init,law,v,dt):
    k=law['keep']
    start=time.monotonic()
    test=simulate(f,init,law,v,dt)
    truth=geometry(k)[0]*(v[1:,:,7+k]-v[1:,:,8+k]).T
    err=test[:,:,0]-truth
    invalid=int(np.sum(~np.isfinite(test).all(axis=(1,2))))
    d=dict(invalid=invalid,wall_s=time.monotonic()-start)
    if not invalid:
        d.update(rms_pA=float(np.sqrt((err**2).mean())),peak_pA=float(abs(err).max()),
            worst_charge_fC=float(np.max(abs(dt*err.sum(axis=1)))),
            worst_window_fC=float(np.max(np.ptp(np.cumsum(err,axis=1),axis=1))*dt),
            max_tip_mV=float(abs(test[:,:,2]-v[1:,:,57].T).max()))
    return d


def main(a):
    dt=.025
    raw=a.raw/f'dev_{dt}_ref'
    meta=json.loads(Path(str(raw)+'.json').read_text())
    v=np.load(str(raw)+'.npy',mmap_mode='r')
    assert len(meta['cases'])==25 and meta['labels'][7]=='aa117' and meta['labels'][57]=='pf990'
    assert hashlib_sha(v)==meta['traces_sha256'] and meta['dt_ms']==dt
    f,init,h=compile_sample(a.graph,dt,a.work)
    moment=train(f,init,v)
    np.save(a.work/'moment.npy',moment)
    rows=[]
    a.out.mkdir(parents=True,exist_ok=True)
    for k in a.keep:
        for rank in a.ranks:
            for mode in a.mode:
                cfg=law(moment,k,rank,mode=mode,penalty=a.ridge)
                d=grade(f,init,cfg,v,dt)
                print(k,rank,mode,d,flush=True)
                rows.append({**{x:y for x,y in cfg.items() if x!='map'},**d})
                summary=dict(reference=meta['traces_sha256'],header=h,compiled_source=digest(HERE/'sampled.cpp'),
                     script=digest(Path(__file__)),graph=digest(a.graph),dt=dt,steps=4800,cases=25,rows=rows,
                     scope='Training bank only. Port clamped, free response and speed are not inferred.')
                (a.out/'screen.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.save(a.out/'moment.npy',moment)


def hashlib_sha(data):
    return sha256(data).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('graph','work','raw','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--keep',type=int,nargs='+',default=[13,0])
    p.add_argument('--ranks',type=int,nargs='+',default=[12,18,24,30,36])
    p.add_argument('--mode',nargs='+',default=['uniform','priority'])
    p.add_argument('--ridge',type=float,default=1.e-8)
    main(p.parse_args())
