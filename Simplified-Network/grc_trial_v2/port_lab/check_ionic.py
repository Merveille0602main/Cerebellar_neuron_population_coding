"""Compare every packed GrC field against native BrainCell at prescribed voltage.

Neither side is allowed to use the other side's updated gates during the test.
The electrical solve is separately tested in the free-running protocols.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import trace_grc as trace
from trace_grc import jax,jnp,model_v1,u
from packed import ops,coordinates,initial,digest


def run(folder,dt,steps):
    n=3
    rng=np.random.default_rng(20439)
    t=np.arange(steps+1)[:,None]*dt
    drive=np.arange(64)*.043
    wave=104*np.exp(-((t-drive-1.2)/.24)**2)-12*np.exp(-((t-drive-2.)/.5)**2)-65.
    wave2=-61.+25.*np.sin(t*2.5+drive)
    wave3=rng.uniform(-85.,40.,size=wave.shape)
    volts=np.stack([wave,wave2,wave3],axis=1)
    volts[0]=-65.
    with model_v1.profile():
        net,gr=trace.refnet(n)
        net.prepare_run(dt=dt*u.ms)
        ms=trace.mechanisms(gr)
        values,step,read=trace.local_functions(gr,ms,dt)
        m,start,advance=ops(folder,n,dt)
        ix=coordinates(m)
        x=jnp.broadcast_to(jnp.asarray(initial(m,ix,ms))[:,None],(m['packed'],n))
        def compare(stepvals,fast,slow,ab):
            terms=[]
            for name,x1 in zip(ms,stepvals,strict=True):
                if name in ix:
                    ids,packed=ix[name]
                    diff=x1[:,ids]-fast[packed,:].T
                else:
                    diff=x1-values[list(ms).index(name)]
                terms.append(jnp.max(jnp.abs(diff)))
            terms+= [jnp.max(jnp.abs(r-s.T)) for r,s in zip(slow,ab,strict=True)]
            return jnp.stack(terms)
        @jax.jit
        def audit(seq,values,x):
            begin=compare(values,x,read(seq[0],*values),start(seq[0].T,x))
            def tick(carry,pair):
                ref,x=carry
                v,w=pair
                y,a,b=advance(v.T,w.T,x)
                ref=step(v,w,*ref)
                return (ref,y),compare(ref,y,read(w,*ref),(a,b))
            _,errors=jax.lax.scan(tick,(values,x),(seq[:-1],seq[1:]))
            return begin,jnp.max(errors,axis=0)
        print('tracing independent kinetic checks',dt,flush=True)
        a,b=[np.asarray(x) for x in audit(jnp.asarray(volts),tuple(values),x)]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        keys=list(ms)+['density_slope_per_ms','density_intercept_mV_per_ms']
        print('maxima',dt,a.max(),b[:-2].max(),keys[b[:-2].argmax()],b[-2:],flush=True)
        return dict(dt_ms=dt,steps=steps,voltage_cases=n,n_cv=64,packed=m['packed'],values='native unit mantissas',
            reset=dict(zip(keys,a.tolist())),worst=dict(zip(keys,b.tolist())),
            graph=m['source_sha'],binary=digest(folder/'ionic.so'),test=digest(__file__))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    a=p.parse_args()
    trace.init()
    a.out.mkdir(parents=True,exist_ok=True)
    for dt in a.dt:
        result=run(a.root/{.025:'bin25',.0125:'bin125'}[dt],dt,round(8./dt))
        (a.out/f'ionic_{dt}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
