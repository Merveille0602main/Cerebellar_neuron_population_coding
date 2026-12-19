"""Explicit, full-order distal PF one-port, specialized to the frozen tree."""
from pathlib import Path
import ctypes
import numpy as np
from packed import digest,LIBS
import jax
import jax.numpy as jnp
import brainunit as u
import brainstate as bs
from braincell.quad import _staggered as st
import cable


def layout(src,keep):
    """Permute rows so the tail is always eliminated before the retained problem."""
    n=src.n_point+1
    if n!=124 or len(src.dynamic_rows_np)!=64:raise ValueError('Expected 64 CVs on the 123-point tree')
    if keep.ndim!=1 or len(keep)==0 or keep.min()<0 or keep.max()>13:raise ValueError('Invalid cut')
    meta=cable.pack_thin(src.edges_np,src.level_offsets_np,n)
    parent=meta[n-1:2*(n-1)]
    kids=[[] for _ in parent]
    for j,p in src.edges_np:kids[p].append(int(j))
    chain=[]
    # Start at the sealed tip and follow all intermediate algebraic rows.
    c=int(src.dynamic_rows_np[63])
    # A terminal branch end can have its own massless sealed row.
    tip=0
    while kids[c]:
        if len(kids[c])!=1 or tip>1:raise ValueError('Unexpected terminal topology')
        c=kids[c][0]
        if c in src.dynamic_rows_np:raise ValueError('Missing a distal dynamic site')
        tip+=1
    cost={}
    while c!=int(src.dynamic_rows_np[13]):
        chain.append(c)
        p=int(parent[c])
        if p==c or kids[p]!=[c] or len(chain)>n:
            raise ValueError('Unexpected extra branch on the PF')
        c=p
        cost[c]=len(chain)
    aa=int(src.dynamic_rows_np[13])
    ordered=chain+[aa]
    cut=np.array([cost[int(src.dynamic_rows_np[13+k])] for k in range(14)],np.int32)
    np.testing.assert_array_equal(cut,2*(50-np.arange(14))+tip)
    rest=[int(k) for k in meta[:n-1] if k not in set(ordered)]
    meta[:n-1]=ordered+rest
    pos=np.argsort(meta[:n-1])
    assert len(meta)==4*n-4 and meta[n-2]==0
    np.testing.assert_array_equal(np.sort(meta[:n-1]),np.arange(n-1))
    assert all(pos[c]<pos[p] for c,p in src.edges_np)
    for k,count in enumerate(cut):
        assert meta[count]==src.dynamic_rows_np[13+k] and kids[meta[count]]==[meta[count-1]]
    return np.r_[meta,cut[keep]].astype(np.int32)


class Port:
    def __init__(self,path,keep,dt,monitor=False):
        self.path=Path(path)
        tag='grc_port_'+digest(path)[:22]
        if tag not in LIBS:
            lib=ctypes.CDLL(str(self.path.resolve()))
            LIBS[tag]=lib
            jax.ffi.register_ffi_target(tag,jax.ffi.pycapsule(lib.GrCPort),platform='CUDA')
        self.tag=tag
        self.dt=float(dt)
        k=np.asarray(keep)
        if k.dtype.kind not in 'iu' or k.ndim!=1 or not len(k) or k.min()<0 or k.max()>13:
            raise ValueError('An integer per cell, 0 (AA) to 13, is required')
        self.keep=k.astype(np.int32)
        self.law=bs.ShortTermState(jnp.zeros((2,len(k)),dtype=jnp.float64)) if monitor else None

    def parameters(self,src,shape):
        return jnp.zeros((3,len(self.keep)),dtype=jnp.float64)

    def solve(self,src,num,shape,*,rhs=None):
        n=len(self.keep)
        if shape!=(n,123) or rhs is not None:raise ValueError((shape,'Expected an uncoupled GrC batch'))
        meta=layout(src,self.keep)
        d=u.get_mantissa(num.diags).T
        b=num.solves.to_decimal(u.mV).T
        lo=u.get_mantissa(num.lowers).reshape(-1,124).T
        up=u.get_mantissa(num.uppers).reshape(-1,124).T
        if d.dtype!=jnp.float64 or b.shape!=d.shape or lo.shape!=up.shape:raise ValueError('Port dtype or layout')
        out=jax.ShapeDtypeStruct(d.shape,d.dtype)
        co=jax.ShapeDtypeStruct((2,n),d.dtype)
        fn=jax.ffi.ffi_call(self.tag,(out,out,co),vmap_method='sequential')
        _,z,params=fn(d,b,lo,up,jnp.asarray(meta),self.parameters(src,shape))
        if self.law is not None:
            row=src.dynamic_rows_np[13+self.keep]
            capacitance=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
            c=jnp.broadcast_to(capacitance,shape)[np.arange(n),row]
            self.law.value=params*c[None,:]/self.dt
        return st._restore_point_voltage(z.T*u.mV,point_id_to_row=src.point_id_to_row_np,target_shape=shape)


class HistoryPort(Port):
    """An implicit, stateful current law at each cell's selected contact.

    Full rows serve as within-batch controls. All disconnected distal entries
    are padding. They receive no voltage updates or detector credit.
    """
    def __init__(self,path,gr,dt,fit,model_index,keep,monitor=False):
        super().__init__(path,keep,dt,monitor=monitor)
        if dt!=fit['dt']:raise ValueError('Mismatched law timestep')
        self.gr=gr
        self.decay=jnp.exp(-dt/jnp.asarray(fit['tau']))
        self.history=bs.ShortTermState(jnp.zeros((len(self.keep),len(self.decay)),dtype=jnp.float64))
        self.index=np.asarray(model_index,np.int32)
        self.tag_names=['full']+[m['name'] for m in fit['variants']]
        self.use=jnp.asarray(self.index!=0,jnp.float64)
        models=[{}]+fit['variants']
        if self.index.shape!=self.keep.shape or not np.all((self.index>=0)&(self.index<len(models))):
            raise ValueError('Missing laws')
        key=np.array([m.get('keep',-1) for m in models])[self.index]
        if not np.all((self.index==0)|(self.keep==key)):raise ValueError('Wrong endpoint for fitted law')
        table=np.asarray(models[1]['powers'],dtype=np.int32)
        if not all(m['powers']==models[1]['powers'] for m in models[1:]):raise ValueError('Inconsistent features')
        if not set(table.ravel())<=set([*range(7),13]):raise ValueError('No tapped delays in this evaluator')
        self.terms=np.where(table==13,7,table).T
        self.direct=jnp.asarray([m.get('direct',0.) for m in models])[self.index]
        self.bias=jnp.asarray([m.get('bias',0.) for m in models])[self.index]
        self.coef=jnp.asarray([m.get('coef',[0.]*len(table)) for m in models])[self.index]

    def parameters(self,src,shape):
        n=len(self.keep)
        ix=np.arange(n)
        cv=13+self.keep
        row=src.dynamic_rows_np[cv]
        cap=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=self.dt/jnp.broadcast_to(cap,shape)[ix,row]
        old=self.gr.V.value.to_decimal(u.mV)[ix,cv]
        v=(old+65.)/100.
        mem=self.decay*self.history.value+(1.-self.decay)*v[:,None]
        self.history.value=mem
        x=jnp.concatenate([v[:,None],mem,jnp.ones_like(v[:,None])],axis=1)
        a,b,c=self.terms
        base=self.bias+jnp.sum(self.coef*(x[:,a]*x[:,b]*x[:,c]),axis=1)
        return jnp.stack([self.use,scale*self.direct,scale*(base-self.direct*old)])
