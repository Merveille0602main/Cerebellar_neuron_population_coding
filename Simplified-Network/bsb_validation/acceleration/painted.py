"""Exact support restriction for forward GrC Markov channel integration.

All 64 CVs, all membrane currents and all calcium pools remain in place. Only
gates that have no route to any current (their g_max is fixed to exactly zero
in every cell) are omitted from the private kinetic solve. Unpainted gating
state must not be read from a compact run. No gradients or parameter changes.
"""
from copy import copy
from types import MethodType
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
import numpy as np
from braincell.channel import Nav_MA2020_GrC,NaFHF_MA2020_GrC,Kca1p1_MA2020_GrC
from protocol import GRC
from sparse_kinetics import integrate_channel

ALLOWED=(Nav_MA2020_GrC,NaFHF_MA2020_GrC,Kca1p1_MA2020_GrC)


def narrow(value,cols,n):
    shape=np.shape(value)
    if not shape or shape[-1]==1:return value
    if shape[-1]!=n:raise ValueError(f'Unexpected CV axis {shape}')
    return value[...,cols]


def solve_active(self,V,*ions):
    child=self._painted
    cols=self._active_columns
    n=V.shape[-1]
    def pack(info):
        return type(info)(*(narrow(x,cols,n) for x in info)) if info is not None else None
    integrate_channel(child,narrow(V,cols,n),*map(pack,ions))
    # Only these independent states enter the native OhmicMarkov current.
    # The original channel and full voltage grid own the current and its JVP.
    for name in child.open_states:
        state=getattr(self,name)
        q=getattr(child,name).value
        if isinstance(cols,slice):
            state.value=jnp.pad(q,((0,0),(cols.start,n-cols.stop)))
        else:
            state.value=jnp.zeros_like(state.value).at[...,cols].set(q)


def restrict(node):
    if type(node) not in ALLOWED or hasattr(node,'_painted'):
        raise TypeError('Unsupported channel')
    if node.make_integration.__func__ is not integrate_channel:
        raise RuntimeError('Requires the checked sparse backward Euler solver')
    g=np.asarray(u.get_mantissa(node.g_max))
    rows,n=node.varshape
    if g.shape!=(rows,n) or not np.isfinite(g).all():raise ValueError('Static spatial g_max required')
    ix=np.flatnonzero(np.any(g!=0,axis=0))
    if not len(ix):raise ValueError('Completely unpainted channel')
    if any(k not in node.state_names for k in node.open_states):
        raise ValueError('Algebraically dependent conducting state')
    cols=slice(int(ix[0]),int(ix[-1])+1) if np.all(np.diff(ix)==1) else ix.astype(np.int32)
    child=copy(node)
    if vars(child) is vars(node):raise ValueError('Shared attribute store')
    child.size=(rows,len(ix))
    for key in ('_phi_memo','_point_mask'):
        if key in vars(child):delattr(child,key)
    for key in ('g_max','temp','q10_base'):
        if hasattr(node,key):
            # A bound channel wraps parameters in shared RuntimeParameterState
            # instances. Detach the copied field before the channel's setter
            # can write into the original parameter store.
            full=getattr(node,key)
            vars(child).pop(key,None)
            setattr(child,key,narrow(full,cols,n))
            np.testing.assert_array_equal(u.get_mantissa(getattr(node,key)),u.get_mantissa(full))
    np.testing.assert_array_equal(u.get_mantissa(node.g_max),g)
    for name in node.state_names:
        x=getattr(node,name).value
        if x.shape!=g.shape:raise ValueError('Kinetic shape')
        vars(child).pop(name,None)
        setattr(child,name,bs.ShortTermState(narrow(x,cols,n)))
    # All other rate constants in the whitelisted classes are scalars.
    for key,x in vars(child).items():
        if isinstance(x,bs.State) or key in ('g_max','temp','q10_base'):continue
        if hasattr(x,'shape') and np.prod(x.shape)>1:raise ValueError('Unexpected spatial constant '+key)
    node._painted=child
    node._active_columns=cols
    node.make_integration=MethodType(solve_active,node)
    return ix.tolist()


def install(net):
    cell=net.populations[GRC].cell
    layout=[]
    for _,wrapper in cell._family_channel_nodes():
        node=getattr(wrapper,'_channel',wrapper)
        if type(node) not in ALLOWED:continue
        cols=restrict(node)
        layout.append(dict(channel=type(node).__name__,columns=cols,states=len(node.state_names)))
    if sorted(len(x['columns']) for x in layout)!=[1,1,4,7,50]:
        raise ValueError(f'Unexpected conductance support {layout}')
    return layout


def instrument():
    import record
    original=record.recording
    def setup(net,*args,**kwargs):
        scan=original(net,*args,**kwargs)
        net._painted_layout=install(net)
        print('active Markov columns',net._painted_layout,flush=True)
        return scan
    record.recording=setup
