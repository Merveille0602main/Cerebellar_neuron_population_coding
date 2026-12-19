"""Independent comparison with BrainCell's unmodified dense backward Euler."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R/'vendor/braincell'),str(R/'src'),str(R/'Simplified-Network/validation_v2')]
import brainstate as bs
import brainunit as u
import jax
import jax.numpy as jnp
from braincell.channel import Nav_MA2020_GrC, NaFHF_MA2020_GrC
import sparse_kinetics as sk
from cerebellar_reproduction import paper_synapses as syn


def run(precision):
    bs.environ.set(precision=precision)
    dtype = np.float32 if precision == 32 else np.float64
    report = {'precision': precision, 'device': str(jax.devices()[0])}
    N = 2048
    r = np.random.default_rng(603)
    v = jnp.asarray(np.linspace(-110,65,N,dtype=dtype)) * u.mV
    for cls in (Nav_MA2020_GrC,NaFHF_MA2020_GrC):
        c = cls((N,))
        c.init_state(v,None)
        z = r.dirichlet(np.ones(len(c.state_names)+1),size=N).T.astype(dtype)
        z[:,::7] = 0.
        z[0,::7] = 1.
        for i, k in enumerate(c.state_names):
            getattr(c,k).value = jnp.asarray(z[i])

        @bs.transform.jit
        def compare(x):
            proposal = sk.solve_channel(c,x,None)
            c.make_integration(x,None)
            return jnp.stack([proposal[k] for k in c.state_names]), jnp.stack([getattr(c,k).value for k in c.state_names])

        with bs.environ.context(t=0.*u.ms,dt=.025*u.ms):
            fast, dense = map(np.asarray,compare(v))
            err = fast-dense
        assert err.dtype == dtype
        peak=np.unravel_index(np.argmax(abs(err)),err.shape)
        interior = (np.arange(N)%7!=0)
        report[cls.__name__] = {'max':float(np.max(abs(err))), 'rms':float(np.sqrt(np.mean(err**2))),
                                'dense_at_max':float(dense[peak]),'mV_at_max':float(v[peak[1]].to_decimal(u.mV)),
                                'interior_max':float(abs(err[:,interior]).max()),
                                'max_scaled':float(np.max(abs(err)/np.maximum(1.,abs(dense))))}
        print(cls.__name__,report[cls.__name__],flush=True)
        report[cls.__name__]['absolute_check'] = bool(np.all(np.isfinite(err)) and np.max(abs(err)) < (8e-5 if precision==32 else 5e-12))
    for n, pairs in sk.EDGES.items():
        q = np.zeros((N,n,n),dtype=dtype)
        for i,j in pairs:
            q[:,i,j], q[:,j,i] = np.exp(r.uniform(-7,6,(2,N))).astype(dtype)
        ix=np.arange(n)
        q[:,ix,ix]=-q.sum(axis=1)
        z=r.dirichlet(np.ones(n),size=N).astype(dtype)
        sol=sk.solve_receptor(jnp.asarray(z.T),jnp.asarray(q),.025)
        result=np.stack([np.asarray(sol[i]) for i in range(n)],axis=1)
        ref=np.linalg.solve(np.eye(n)-.025*q.astype(float),z[...,None])[...,0]
        err=abs(ref-result)
        report[f'receptor{n}']={'max':float(err.max()),'rms':float(np.sqrt((err**2).mean()))}
        np.testing.assert_allclose(result,ref,atol=1e-5 if precision==32 else 1e-12,rtol=0)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    result=[run(bits) for bits in (32,64)]
    print(json.dumps(result,indent=2))
    if args.output:
        args.output.write_text(json.dumps(result,indent=2)+'\n')
