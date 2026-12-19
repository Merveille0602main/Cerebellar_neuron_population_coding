"""Regression for per-site currents, including nonuniform NMDA voltage block and histories."""
from pathlib import Path
import argparse
import numpy as np
import network
import brainstate as bs
import brainunit as u
import jax,jax.numpy as jnp
import equal_inputs as ei
import sparse_kinetics as sk
from protocol import DT
from streams import write_result


def one(cls,seed):
    rng=np.random.default_rng(seed)
    m=7
    inverse=np.r_[np.arange(m),rng.integers(0,m,69)].astype(np.int32)
    first=np.arange(m,dtype=np.int32)
    rng.shuffle(inverse)
    first=np.unique(inverse,return_index=True)[1].astype(np.int32)
    n=len(inverse)
    base=cls((n,),temperature_celsius=32.)
    model=cls((n,),temperature_celsius=32.)
    for s in (base,model):s.init_state()
    ei.group_node(model,first,inverse)
    events=(rng.random((1120,m))<.015).astype(float)
    events[20:25]=1.
    events[0,1]=1.
    events[::20,3]=1.
    current=rng.uniform(-85.,33.,(len(events),n))
    @bs.transform.jit
    def trial(all_events,voltage):
        def step(t,x,y):
            with bs.environ.context(t=t*u.ms,dt=DT*u.ms):
                rows=[]
                for syn in (base,model):
                    syn.apply_events(x*u.uS,y*u.mV)
                    syn.pre_integral(y*u.mV)
                    rows.append(jnp.stack((syn.current(y*u.mV).to_decimal(u.pA),syn.g.to_decimal(u.nS))))
                return jnp.stack(rows)
        return bs.transform.for_loop(step,jnp.arange(len(events))*DT,all_events,voltage)
    ev=events[:,inverse]
    observed=np.asarray(trial(jnp.asarray(ev),jnp.asarray(current)))
    if not np.isfinite(observed).all():raise ValueError('Unexpected invalid current')
    err=np.max(abs(observed[:,1]-observed[:,0]),axis=(0,2))
    np.testing.assert_allclose(observed[:,1],observed[:,0],atol=1.e-10,rtol=1.e-12)
    # Deliberately desynchronize contacts sharing one source. Empty payloads
    # will still fail closed if the history-equality flag was cleared.
    bad=ev.copy()
    bad[1,-1]=1-bad[1,-1]
    if np.sum(inverse==inverse[-1])==1:raise ValueError('Need a duplicate source')
    probe=np.asarray(trial(jnp.asarray(bad),jnp.asarray(current)))
    if not (np.isnan(probe[-1,1]).any() and not bool(model._equal_events.value)):raise AssertionError('Missing guard')
    return dict(max_pA=err[0],max_nS=err[1],tested_steps=len(events),sites=n,histories=m,guard_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--result',required=True,type=Path)
    args=p.parse_args()
    bs.environ.set(precision=64)
    sk.install(extended=True)
    out={}
    for i,c in enumerate(ei.ALLOWED):
        out[c.__name__]=one(c,i+311)
        print(c.__name__,out[c.__name__],flush=True)
    write_result(args.result,out)
