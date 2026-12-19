"""Independent dense-vs-supported integration of all GrC Markov schemes."""
import argparse
from pathlib import Path
import network
import brainstate as bs
import brainunit as u
from braincell._base_channel import IonInfo
import numpy as np
import jax
import jax.numpy as jnp
import painted
import sparse_kinetics
from protocol import DT
from streams import write_result


def one(cls,cols,seed):
    rng=np.random.default_rng(seed)
    rows,n=7,64
    shape=(rows,n)
    mask=np.zeros(shape)
    mask[:,cols]=rng.uniform(.001,.05,(rows,len(cols)))
    base=cls(shape)
    trial=cls(shape)
    g=jnp.asarray(mask)*u.mS/u.cm**2
    v=jnp.full(shape,-65.)*u.mV
    k=IonInfo(145.*u.mM,3.*u.mM,-90.*u.mV,1.)
    na=IonInfo(10.*u.mM,150.*u.mM,60.*u.mV,1.)
    def ions(x):
        ca=IonInfo(x*u.mM,2.*u.mM,120.*u.mV,2.)
        return (k,ca) if cls is painted.Kca1p1_MA2020_GrC else (na,)
    for node in (base,trial):
        node.g_max=g
        node.init_state(v,*ions(jnp.full(shape,.001)))
    state=rng.dirichlet(np.ones(len(base.state_names)+1),size=shape)
    for i,name in enumerate(base.state_names):
        for node in (base,trial):getattr(node,name).value=jnp.asarray(state[...,i])
    assert painted.restrict(trial)==cols
    @bs.transform.jit
    def test(vs,cs):
        def step(v,c):
            voltage=v*u.mV
            with bs.environ.context(dt=DT*u.ms):
                for node in (base,trial):node.make_integration(voltage,*ions(c))
                error=jnp.stack([getattr(base,k).value[:,cols]-getattr(trial._painted,k).value
                                 for k in base.state_names])
                def current(node):return node.current(voltage,*ions(c)).to_decimal(u.uA/u.cm**2)
                return jnp.max(jnp.abs(error)),jnp.max(jnp.abs(current(base)-current(trial)))
        return bs.transform.for_loop(step,vs,cs)
    steps=450
    vs=rng.uniform(-89.,45.,(steps,*shape))
    cs=np.exp(rng.uniform(-11,-3,(steps,*shape)))
    state,cur=map(np.asarray,test(jnp.asarray(vs),jnp.asarray(cs)))
    errors=np.array([state.max(),cur.max()])
    np.testing.assert_allclose(errors,0.,atol=1.e-10,rtol=0.)
    return dict(steps=steps,n_cells=rows,columns=cols,state_error=errors[0],current_error_uA_cm2=errors[1])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--result',required=True,type=Path)
    args=p.parse_args()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    report={}
    for i,(cls,cols) in enumerate([(painted.Nav_MA2020_GrC,list(range(6,13))),
                                   (painted.Nav_MA2020_GrC,list(range(14,64))),
                                   (painted.NaFHF_MA2020_GrC,[3]),
                                   (painted.Kca1p1_MA2020_GrC,[1,3,5,7])]):
        key=cls.__name__+'_'+str(len(cols))
        report[key]=one(cls,cols,231+i)
        print(key,report[key]['state_error'],report[key]['current_error_uA_cm2'],flush=True)
    write_result(args.result,report)
