"""Avoid a redundant population-sized steady-state LU during local preflight.

Only the initial, spatially homogeneous GrC channel reset is modified.
For each CV check all rates, mass and shape before reusing the solution.
"""
import brainstate
import brainunit as u
import jax
import jax.numpy as jnp
import numpy as np
from braincell.channel._base import _steady_state_inputs,_finish_steady_state


def repeated_granule_reset(ch,V,*ions):
    st=ch._state_names()
    dep=st.index(ch._dependent_state_name())
    template=jnp.asarray(u.get_magnitude(ch._state_zero()))
    shape=template.shape
    n=shape[-1]
    mass,transitions,rates=_steady_state_inputs(
        ch,V,ions,np,lambda x:np.asarray(jax.device_get(x)),shape,int(template.size))
    dtype=np.dtype(jnp.result_type(np.asarray(jax.device_get(template)),mass,*rates))
    def repeat(x):
        x=np.asarray(x,dtype=dtype).reshape(-1,n)
        if not np.all(x==x[:1]):
            raise ValueError("Nonidentical reset rates")
        return x[0]
    norm=repeat(mass)
    A=np.zeros((n,len(st),len(st)),dtype=dtype)
    for pair,f,b in transitions:
        i,j=st.index(pair.src),st.index(pair.dst)
        a=repeat(f)
        A[:,i,i]-=a
        A[:,j,i]+=a
        if b is not None:
            a=repeat(b)
            A[:,i,j]+=a
            A[:,j,j]-=a
    A[:,dep,:]=1
    rhs=np.zeros((n,len(st)),dtype=dtype)
    rhs[:,dep]=norm
    sol=np.linalg.solve(A,rhs[...,None])[...,0]
    initial=_finish_steady_state(ch,np,sol,norm,st,(n,),check=True)
    return {k:jnp.broadcast_to(x,shape) for k,x in initial.items()}


def install():
    from braincell.channel import Nav_MA2020_GrC, NaFHF_MA2020_GrC,Kca1p1_MA2020_GrC
    for c in (Nav_MA2020_GrC,NaFHF_MA2020_GrC,Kca1p1_MA2020_GrC):
        c._solve_steady_state_host=repeated_granule_reset
