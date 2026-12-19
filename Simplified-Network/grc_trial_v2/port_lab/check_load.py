"""Clamp a causal PF one-port with only the upstream trace, including t=0."""
import argparse
from pathlib import Path
import time
import ctypes as C
import json
import hashlib
import subprocess
import numpy as np
from emit_step import plan,kernel,digest
from pf_load_screen import geometry,PF

HERE=Path(__file__).resolve().parent


def compile_load(graph,dt,work):
    model=json.loads(graph.read_text())
    r=plan(model['states'])[0]['pf']
    names=r['fields']
    r.update(offset=0,hi=15)
    init=[]
    for name in names:
        _,idx,v=model['states'][name]
        assert idx[0]==14 or idx[0]==0
        assert np.all(np.asarray(v)[-50:]==v[-1])
        init.append(v[idx.index(14)])
    src=f'constexpr int fields={len(names)};\n'
    for tag,decl in [('initial','read_local(const double *w,const double *x,double *a,double *b)'),
        ({.025:'step25',.0125:'step125'}[dt],
         'advance_local(const double *v,const double *w,const double *x,double *y,double *a,double *b)')]:
        expr=kernel(model,'pf',14,r,tag)
        assert all(kernel(model,'pf',site,r,tag)==expr for site in range(15,64))
        src+='static inline void '+decl+' {\n  constexpr int n=1,j=0,p=0;\n'+expr+'\n}\n'
    work.mkdir(parents=True,exist_ok=True)
    (work/'single.h').write_text(src)
    lib=work/'load.so'
    subprocess.run(['g++','-fopenmp','-ffp-contract=off','-fPIC','-O3','-shared','-std=c++17',
        '-I',str(work),str(HERE/'load.cpp'),'-o',str(lib)],check=True)
    solver=C.CDLL(str(lib.resolve())).run_load
    matrix=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    solver.argtypes=[C.c_int]*3+[C.c_double]*4+[matrix]*3
    solver.restype=C.c_int
    return solver,np.array(init),digest(work/'single.h')


def forward(fn,init,v,k,dt):
    # v[case,t], NO reference voltages beyond the port enter the C++ routine.
    port=np.ascontiguousarray(v,dtype=np.float64)
    assert np.all(port[:,0]==-65.) and np.isfinite(port).all()
    n,ts=port.shape
    out=np.empty((n,ts-1,5))
    if fn(ts,n,50-k,geometry(k)[0],geometry(1)[0],PF[1],dt,init,port,out)!=0:
        raise ValueError('Nonfinite port dynamics')
    assert np.isfinite(out).all()
    return out


def compare(fn,init,v,k,dt):
    start=time.perf_counter()
    test=forward(fn,init,v[:,:,7+k].T,k,dt)
    elapsed=time.perf_counter()-start
    port,adj,tip=[np.asarray(v[1:,:,j]).T for j in (7+k,8+k,57)]
    truth=geometry(k)[0]*(port-adj)
    diff=test[:,:,0]-truth
    relation=test[:,:,0]-geometry(k)[0]*(port-test[:,:,1])
    return dict(keep=k,tail_states_per_site=len(init),cells=len(port),samples=diff.size,
        max_reference_pA=float(np.max(abs(truth))),rms_reference_pA=float(np.mean(truth**2)**.5),
        peak_error_pA=float(np.max(abs(diff))),rms_error_pA=float(np.mean(diff**2)**.5),
        max_abs_charge_error_fC=float(np.max(abs(diff.sum(axis=1)*dt))),
        peak_adjacent_error_mV=float(np.max(abs(adj-test[:,:,1]))),
        peak_tip_error_mV=float(np.max(abs(tip-test[:,:,2]))),
        internal_identity_error_pA=float(np.max(abs(relation))),
        admittance_range_nS=[float(f(test[:,:,3])) for f in (np.min,np.max)],elapsed_cpu_wall_s=elapsed)


def main(a):
    a.output.mkdir(exist_ok=True,parents=True)
    for dt in a.dt:
        fn,init,h=compile_load(a.graph,dt,a.work/str(dt))
        for key in a.banks:
            f=a.raw/f'{key}_{dt}_ref'
            meta=json.loads(Path(str(f)+'.json').read_text())
            v=np.load(str(f)+'.npy',mmap_mode='r')
            assert meta['model']=='ref' and meta['n_cv']==64 and meta['dt_ms']==dt
            assert v.shape[2]==62 and meta['labels'][7:58]==['aa117']+[f'pf{i*20+10}' for i in range(50)]
            assert hashlib.sha256(v).hexdigest()==meta['traces_sha256']
            rows=[]
            for k in a.keep:
                if k not in range(14):raise ValueError(k)
                r=compare(fn,init,v,k,dt)
                print(key,dt,k,r['peak_error_pA'],r['peak_tip_error_mV'],round(r['elapsed_cpu_wall_s'],2),flush=True)
                rows.append(r)
                d=dict(bank=key,dt_ms=dt,reference=meta['traces_sha256'],inputs=meta['input_sha256'],
                       scope='Voltage-clamped distal PF. Full internal order, no distal observations after reset.',
                       graph=digest(a.graph),generated=h,code=digest(HERE/'load.cpp'),runner=digest(Path(__file__)),
                       pf_capacitance_pF=PF[1],pf_to_pf_nS=geometry(1)[0],aa_to_pf_nS=geometry(0)[0],rows=rows)
                (a.output/f'{key}_{dt}_clamp.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('raw','graph','output','work'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    p.add_argument('--banks',nargs='+',default=['dev','challenge'])
    p.add_argument('--keep',type=int,nargs='+',default=[13,0,3,6,9,1,2,4,5,7,8,10,11,12])
    main(p.parse_args())
