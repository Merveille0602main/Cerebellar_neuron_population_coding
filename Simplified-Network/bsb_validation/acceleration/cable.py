"""Opt-in CUDA Hines solve for *forward* inference with the pinned BrainCell."""
from pathlib import Path
import ctypes,os
import hashlib
import numpy as np
import jax
import jax.numpy as jnp
import brainunit as u

MODULE=None
NAME=None


def register():
    global MODULE,NAME
    if MODULE is None:
        src=Path(__file__).with_name('tree_kernel.cu')
        path=Path(os.environ.get('BSB_CABLE_LIBRARY',src.with_suffix('.so')))
        NAME='bsb_solve_'+hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        MODULE=ctypes.CDLL(str(path.resolve()))
        jax.ffi.register_ffi_target(NAME,jax.ffi.pycapsule(MODULE.BsbTreeSolve),platform='CUDA')
        jax.ffi.register_ffi_target(NAME+'_thin',jax.ffi.pycapsule(MODULE.BsbThinSolve),platform='CUDA')


def pack(edges,level_offsets,n):
    """The final (n-1)-th row is a sentinel and the first row is the root."""
    n=int(n)
    e=np.asarray(edges,np.int32)
    levels=np.asarray(level_offsets,np.int32)
    if n<3 or n>2000 or e.shape!=(n-2,2) or levels[0]!=0 or levels[-1]!=len(e) or np.any(np.diff(levels)<=0):
        raise ValueError('Expected a single connected cable tree')
    if not np.array_equal(np.sort(e[:,0]),np.arange(1,n-1)) or np.any(e[:,1]<0) or np.any(e[:,1]>=n-1):
        raise ValueError('Inconsistent parent indices')
    previous=set()
    layer=[0]
    parents=[]
    children=[]
    par=[]
    pointers=[0]
    for a,b in zip(levels[:-1],levels[1:]):
        cur=e[a:b]
        previous.update(cur[:,0])
        if previous.intersection(cur[:,1]):raise ValueError('Non-topological elimination order')
        groups={}
        for child,parent in cur:
            groups.setdefault(int(parent),[]).append(int(child))
        for p,c in groups.items():
            parents.append(p)
            children.extend(c)
            par.extend([p]*len(c))
            pointers.append(len(children))
        layer.append(len(parents))
    return np.asarray([len(layer)-1,len(parents),*layer,*parents,*pointers,*children,*par],np.int32)


def solve(diag,rhs,lo,up,layout):
    n=diag.shape[1]
    lo=lo.reshape((-1,n))
    up=up.reshape((-1,n))
    if diag.dtype!=jnp.float64 or rhs.shape!=diag.shape or up.shape!=lo.shape or lo.shape[0] not in (1,diag.shape[0]):
        raise ValueError('Unsupported solver batch')
    op=jax.ffi.ffi_call(NAME,jax.ShapeDtypeStruct(diag.shape,diag.dtype),vmap_method='sequential')
    return op(diag,rhs,lo,up,jnp.asarray(layout,dtype=jnp.int32))


def pack_thin(edges,level_offsets,n):
    pack(edges,level_offsets,n)
    parent=np.zeros(n-1,np.int32)
    ch=[[] for _ in range(n-1)]
    for c,p in edges:
        parent[c]=p
        ch[p].append(int(c))
    # Postorder keeps unary paths consecutive even in an asymmetric tree.
    nodes=[]
    def visit(node):
        for c in ch[node]:visit(c)
        nodes.append(node)
    visit(0)
    assert len(nodes)==n-1
    idx=np.cumsum([0]+[len(x) for x in ch])
    return np.asarray([*nodes,*parent,*idx,*(c for row in ch for c in row)],np.int32)


def thin(diag,rhs,lo,up,layout):
    n=diag.shape[-1]
    if diag.dtype!=jnp.float64 or rhs.shape!=diag.shape or lo.size!=n or up.size!=n:
        raise ValueError('Expected uniform cable parameters')
    result=jax.ShapeDtypeStruct(diag.T.shape,diag.dtype)
    op=jax.ffi.ffi_call(NAME+'_thin',(result,result),vmap_method='sequential')
    _,sol=op(diag.T,rhs.T,lo.reshape(1,n),up.reshape(1,n),jnp.asarray(layout,dtype=jnp.int32))
    return sol.T


def cable(source,numeric,target_shape,*,rhs=None):
    from braincell.quad import _staggered as st
    mode=(source.n_point==123 and numeric.lowers.size==124)
    layout=(pack_thin if mode else pack)(source.edges_np,source.level_offsets_np,source.n_point+1)
    b=numeric.solves if rhs is None else rhs
    voltage=(thin if mode else solve)(u.get_mantissa(numeric.diags),b.to_decimal(u.mV),u.get_mantissa(numeric.lowers),
                  u.get_mantissa(numeric.uppers),layout)
    return st._restore_point_voltage(voltage*u.mV,point_id_to_row=source.point_id_to_row_np,target_shape=target_shape)


def install():
    from braincell.quad import _staggered as st
    from braincell.network import _junctions
    register()
    st._solve_dhs_voltage_system=cable
    _junctions._solve_dhs_voltage_system=cable
