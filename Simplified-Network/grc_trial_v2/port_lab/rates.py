"""Paired rate-first screen. The embedded full control is solved by a Schur one-port.
All fitted models in this run replace the cable immediately after the selected CV.
Only real pre-boundary detectors count. Padding is not a speed benchmark.
"""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import validate_gpu as gpu
from validate_gpu import bank,setup,u,model_v1,bs,jnp,jax,sha
from free_run import configure
from packed import Forward,digest
from boundary import HistoryPort
import variants as laws
import pf_load_screen as pf
from contextlib import ExitStack

HERE=Path(__file__).resolve().parent
SITES=['soma','aa63']+[f'pf{10+20*j}' for j in range(13)]
SAMPLES=np.array([0,10]+list(range(14,27)))
T0=time.monotonic()


def say(*msg):print(round(time.monotonic()-T0,2),*msg,flush=True)


def get_laws(args,dt):
    if dt==.025 and args.law=='quad' and args.endpoints==[0,3,6,9,13]:
        f=args.frozen
    else:
        f=args.out/f'dev_{args.law}_{dt}_fit.json'
        with patch.object(laws,'K',tuple(args.endpoints)),patch.object(laws,'CASES',(args.law,)):
            laws.run(SimpleNamespace(dt=dt,ports=args.raw,out=f))
    fit=json.loads(f.read_text())
    fit['variants']=[v for v in fit['variants'] if v['kind']==args.law]
    assert [v['keep'] for v in fit['variants']]==args.endpoints
    assert fit['input_sha256']==sha(json.dumps(bank('dev')[0],sort_keys=True).encode())
    return fit,digest(f)


def run(args,dt):
    fit,fit_sha=get_laws(args,dt)
    banks={k:bank(k) for k in args.banks}
    cases=sum((cs for cs,d in banks.values()),[])
    duration=max(d for cs,d in banks.values())
    num=len(cases)
    names=['ref']+[m['name'] for m in fit['variants']]
    keep=np.array([50]+args.endpoints)
    n=len(names)*num
    cuts=np.concatenate([np.arange(num)%14,np.repeat(keep[1:],num)]).astype(np.int32)
    rows=np.repeat(np.arange(len(names)),num)
    block=400
    assert all(round(d/dt)%block==0 for cs,d in banks.values())
    stop=np.tile(np.concatenate([np.full(len(cs),round(d/dt),int) for cs,d in banks.values()]),len(names))
    say('rate screen',dt,n,names)
    with model_v1.profile():
        net,gr=setup('ref',cases*len(names),dt,duration)
        port=HistoryPort(args.root/'port.so',gr,dt,fit,rows,cuts,monitor=True)
        kernel=Forward(args.root/{.025:'bin25',.0125:'bin125'}[dt],dt,boundary=port).attach(gr)
        say('built')
        net.prepare_run(dt=dt*u.ms)
        support=kernel.reset(gr)
        say('prepared',support['endpoint_histogram'])
        keep_site=np.arange(len(SITES))[None,:] <= np.repeat(keep,num)[:,None]+1
        assert np.all(keep_site[:num])
        ca=kernel.ca
        idx=np.arange(num)
        loc=13+cuts[:num]
        g=jnp.asarray([pf.geometry(k)[0] for k in cuts[:num]])
        @bs.transform.jit
        def scan(ts):
            def advance(carry,t):
                flags,peak=carry
                gr._set_current_time(t*u.ms)
                prev=gr.V.value.to_decimal(u.mV)[:,SAMPLES]
                net.update()
                allv=gr.V.value.to_decimal(u.mV)
                v=allv[:,SAMPLES]
                valid=jnp.isfinite(allv).all(axis=1)&jnp.isfinite(ca.value.to_decimal(u.mM)).all(axis=1)
                valid&=jnp.isfinite(port.history.value).all(axis=1)
                event=(prev<-20.)&(v>=-20.)&keep_site
                end=allv[idx,loc]
                law=port.law.value[:,:num]
                err=jnp.abs(law[0]*end+law[1]-g*(end-allv[idx,loc+1]))
                return (flags|~valid,jnp.maximum(peak,err)),event.astype(jnp.uint8)
            return bs.transform.scan(advance,(jnp.zeros(n,bool),jnp.zeros(num,jnp.float64)),ts)
        elapsed=[]
        invalid=np.zeros(n,dtype=bool)
        check=0.
        events=[]
        for t in range(0,round(duration/dt),block):
            grid=jnp.asarray((np.arange(block)+t)*dt,dtype=jnp.float64)
            tic=time.monotonic()
            (bad,residual),sp=jax.block_until_ready(scan(grid))
            elapsed.append(time.monotonic()-tic)
            invalid|=np.asarray(bad)&(t<stop)
            check=max(check,float(np.max(np.asarray(residual))))
            tick,j,site=np.nonzero(np.asarray(sp))
            good=tick+t<stop[j]
            events.append(np.column_stack([j//num,j%num,site,tick+t+1])[good].astype(np.int32))
            if t==0 or (t+block)%round(50./dt)==0:say('through',(t+block)*dt,elapsed[-1],int(invalid.sum()),check)
        if invalid[:num].any() or not np.isfinite(check) or check>1.e-7:raise ValueError(('Full control',check))
        ev=np.concatenate(events)
        say('all events',len(ev))
        assert abs(float(gr.current_time.to_decimal(u.ms))-duration)<1.e-6
        stem=f'{args.law}_{dt}'
        path=args.out/(stem+'.npz')
        np.savez_compressed(path,events=ev,invalid=invalid.reshape(len(names),num),control_boundaries=cuts[:num],
                            stop=stop[:num],keep=keep)
        info=dict(sha256=digest(path),dt_ms=dt,bank_sizes={k:len(cs) for k,(cs,_) in banks.items()},
            banks={k:sha(json.dumps(cs,sort_keys=True).encode()) for k,(cs,_) in banks.items()},
            cases=cases,names=names,labels=SITES,columns=['model','case','site','poststep_tick'],
            control_law_max_error_pA=check,grid='upward -20 mV crossing at the end of a step',
            device=jax.devices()[0].device_kind,support=support,fit_sha256=fit_sha,
            coefficients='0.025 ms reuses the frozen dev laws. Finer grid is identified on that grid, dev only.',
            scripts={f:digest(HERE/f) for f in ('rates.py','packed.py','boundary.py','port.cu','variants.py')},
            elapsed_s=elapsed,note='Padded electrophysiology test only. Disconnected sites have no output credit.')
        (args.out/(stem+'.json')).write_text(json.dumps(info,allow_nan=False,indent=2)+'\n')
        say('saved',path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','out','raw','frozen'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    p.add_argument('--law',choices=['quad','cubic','cubic_charge'],default='quad')
    p.add_argument('--banks',nargs='+',default=['dev','challenge','archive'])
    p.add_argument('--endpoints',type=int,nargs='+',default=[0,3,6,9,13])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    configure()
    for dt in a.dt:
        run(a,dt)
        import gc
        gc.collect()
