"""Test a numerical hypothesis about the GoC onset offset, in isolation.

NEURON ParallelContext's fixed-step target sees the previously transferred
peer potential, while the local point process contributes a conductance to
the present voltage equation. Compare this discretization with BrainCell's
simultaneous voltage solve. No change to the default junction implementation.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import replace
import argparse,hashlib
from pathlib import Path
import numpy as np


def endpoints(member,cv,g):
    if member.shape!=cv.shape or member.shape!=(len(g),2):raise ValueError('Endpoint shape')
    a=np.r_[member[:,0],member[:,1]]
    b=np.r_[cv[:,0],cv[:,1]]
    return a,b,np.roll(a,len(g)),np.roll(b,len(g)),np.tile(g,2)


def stamp(old,dt_ms,capacitance,diagonal,rhs,i,j,partner,peer_cv,conductance):
    from jax import numpy as jnp
    coefficient=dt_ms*conductance/capacitance
    diag=jnp.zeros_like(diagonal).at[i,j].add(coefficient)
    src=jnp.zeros_like(rhs).at[i,j].add(coefficient*old[partner,peer_cv])
    return diagonal+diag,rhs+src


def sanity():
    import jax
    import jax.numpy as jnp
    with jax.experimental.enable_x64(True) if hasattr(jax.experimental,'enable_x64') else jax.enable_x64(True):
        member=np.array([[0,1],[0,1],[0,0]])
        cv=np.zeros_like(member)
        a,b,c,d,g=endpoints(member,cv,np.array([1.,2.,.5]))
        v=jnp.asarray([[-60.],[-65.]])
        cap=np.array([2.,4.])[a]
        diag,src=stamp(v,.025,cap,jnp.ones_like(v),v,a,b,c,d,g)
        np.testing.assert_allclose(np.asarray(diag[:,0]),1+.025*np.array([4./2,3./4]),atol=1.e-12,rtol=0)
        np.testing.assert_allclose(np.asarray(src[:,0]),[-60.+.025*(-65.*3-60.)/2,
                                                       -65.+.025*(-60.*3)/4],atol=1.e-12,rtol=0)
        flat=jnp.full((2,1),-65.)
        diag,src=stamp(flat,.025,cap,jnp.ones_like(flat),flat,a,b,c,d,g)
        np.testing.assert_allclose(src/diag,flat,atol=2.e-13,rtol=0)


@contextmanager
def lagged(module):
    import brainunit as u
    import jax.numpy as jnp
    from braincell.network import _junctions as junctions
    from braincell.quad._staggered import _prepare_dhs_voltage_system,_solve_dhs_voltage_system
    from protocol import GOC
    before=module.make
    advance=junctions.JunctionSolve.advance
    bundle=[]
    def make(gap):
        if not gap:raise ValueError('Peer timing requires active junctions')
        net,meta=before(gap)
        batch=net._junctions['gap_goc']
        if batch.left_name!=GOC or batch.right_name!=GOC:raise ValueError('Expected only GoCs')
        member,cv=[np.column_stack(x) for x in zip(
            junctions._endpoint_rows(batch.left,70),junctions._endpoint_rows(batch.right,70),strict=True)]
        g=batch.conductance_ns
        if len(g)!=1041 or not np.all(g==1.):raise ValueError('Unexpected conductance')
        identical=(member[:,0]==member[:,1])&(cv[:,0]==cv[:,1])
        if identical.sum()!=4:raise ValueError('Same-node count changed')
        bundle.append(endpoints(member,cv,g))
        meta.update(integration='local implicit, partner potential at preceding step',
                    numerical_sensitivity=True,endpoint_currents=2*len(g),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return net,meta
    def solve(self,populations,t,dt):
        if len(bundle)!=1 or self.left.size!=1037:raise ValueError('Unexpected coupling graph')
        a,cv,c,d,g=bundle[0]
        cell=populations[GOC].cell
        cell.cache_ion_total_currents(cell.V.value)
        source,num,shape=_prepare_dhs_voltage_system(cell,t,dt)
        idx=source.dynamic_rows_np[cv]
        cap=(source.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=jnp.broadcast_to(cap,shape).reshape((-1,source.n_point))[a,idx]
        diag,rhs=stamp(cell.V.value.to_decimal(u.mV),dt.to_decimal(u.ms),scale,
                       u.get_mantissa(num.diags),num.solves.to_decimal(u.mV),a,idx,c,d,g)
        system=replace(num,diags=diag,solves=u.Quantity(rhs,u.mV))
        return {GOC:_solve_dhs_voltage_system(source,system,shape)}
    try:
        module.make=make
        junctions.JunctionSolve.advance=solve
        yield
    finally:
        module.make=before
        junctions.JunctionSolve.advance=advance


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--end',type=int,choices=(35,90,200),default=200)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    sanity()
    print('Verified parallel, same-node and constant voltage examples',flush=True)
    if not a.test:
        import brain_go
        if not a.root or not a.out:p.error('Need --root and --out for simulation')
        a.gap=a.chemical='center'
        a.shared=True
        with lagged(brain_go):brain_go.run(a)
