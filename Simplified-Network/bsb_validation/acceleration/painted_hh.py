"""Optional GrC gate support benchmark. Uses BrainCell's native ind_exp_euler_step."""
from copy import copy
from dataclasses import dataclass
from importlib import import_module
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
import numpy as np
from braincell.quad.protocol import DiffEqGroupState
from braincell.channel._base import HH
from braincell._parameter_schema import RuntimeParameterState
from protocol import GRC
from painted import narrow

cell_module=import_module('braincell._multi_compartment.cell')
step_dense=cell_module.ind_exp_euler_step
ALLOWED={'CaHVA_MA2020_GrC','Kir2p3_MA2020_GrC','Kv1p1_MA2020_GrC','Kv1p5_MA2020_GrC',
         'Kv2p2_0010_MA2020_GrC','Kv3p4_MA2020_GrC','Kv4p3_MA2020_GrC','KM_MA2020_GrC'}


@dataclass
class Support:
    node: object
    names: tuple
    cols: slice


def configure(node):
    if type(node).__name__ not in ALLOWED or not isinstance(node,HH):
        raise TypeError(type(node).__name__)
    rows,n=node.varshape
    if hasattr(node,'_gate_support'):raise RuntimeError('Duplicate HH support')
    g=np.asarray(u.get_mantissa(node.g_max))
    if g.shape!=(rows,n) or not np.all(np.isfinite(g)):raise ValueError('Spatial conductance')
    gate_names=[gate.name for gate in node._iter_gates()]
    mask=np.asarray(node._point_mask,dtype=bool)
    mask=np.broadcast_to(mask,g.shape)
    if np.any(g[~mask]!=0):raise ValueError('Off-mask conductance')
    ix=np.flatnonzero(mask.any(axis=0))
    if not len(ix):raise ValueError('Empty mask')
    if not np.all(np.diff(ix)==1):raise ValueError('Expected a contiguous subregion')
    sl=slice(int(ix[0]),int(ix[-1])+1)
    child=copy(node)
    if vars(child) is vars(node):raise AssertionError('Shared attributes')
    child.size=(rows,len(ix))
    for name,val in vars(node).items():
        if name=='_point_mask' or name.endswith('_memo'):
            vars(child).pop(name,None)
        elif name in gate_names:
            if not isinstance(val,DiffEqGroupState):raise TypeError(name)
            vars(child)[name]=DiffEqGroupState(narrow(val.value,sl,n))
        elif isinstance(val,RuntimeParameterState) or (hasattr(val,'shape') and len(val.shape)):
            vars(child)[name]=narrow(getattr(node,name),sl,n)
        elif isinstance(val,bs.State):raise TypeError(name)
    np.testing.assert_array_equal(u.get_mantissa(node.g_max),g)
    node._gate_support=Support(node=child,names=tuple(gate_names),cols=sl)
    return dict(channel=type(node).__name__,columns=ix.tolist(),gates=gate_names)


def step(target,*args,**kwargs):
    if not hasattr(target,'_gate_support'):return step_dense(target,*args,**kwargs)
    if kwargs:raise ValueError('Unexpected partial HH step')
    rec=target._gate_support
    V,*ions=args
    n=V.shape[-1]
    def pack(info):
        if info is None:return None
        return type(info)(*(narrow(x,rec.cols,n) for x in info))
    step_dense(rec.node,narrow(V,rec.cols,n),*map(pack,ions))
    for name in rec.names:
        state=getattr(target,name)
        v=getattr(rec.node,name).value
        state.value=jnp.pad(v,((0,0),(rec.cols.start,n-rec.cols.stop)))


def instrument():
    import record
    base=record.recording
    if cell_module.ind_exp_euler_step is not step_dense:raise RuntimeError('Changed gate solver')
    cell_module.ind_exp_euler_step=step
    def setup(net,*args,**kw):
        scan=base(net,*args,**kw)
        layout=[]
        for _,wrapper in net.populations[GRC].cell._family_channel_nodes():
            node=getattr(wrapper,'_channel',wrapper)
            if isinstance(node,HH):
                layout.append(configure(node))
        if not layout:raise RuntimeError('No HH channels in this model')
        net._gate_layout=layout
        print('HH support',len(layout),'channels',sum(len(r['gates']) for r in layout),'gates',flush=True)
        return scan
    record.recording=setup
