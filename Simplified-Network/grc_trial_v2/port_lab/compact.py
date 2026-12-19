"""Evaluate the PF mechanisms on retained sites only, with an indexed state vector.

Native tree, V and electrical scratch storage remain padded. Disabled voltages
and calcium slots are placeholders only and must not be used as measurements.
All full-control cells in the same batch keep all 50 PF sites.
"""
import ctypes
import numpy as np
from packed import Forward,digest,LIBS,bs,jax,jnp
from boundary import HistoryPort


class Compact(Forward):
    def reset(self,gr):
        if not isinstance(self.boundary,HistoryPort):raise ValueError('Requires per-cell history load flags')
        info=super().reset(gr)
        n=gr.V.value.shape[0]
        r=self.m['regions']['pf']
        if (r['lo'],r['hi'],r['offset'],len(r['fields']))!=(14,64,410,30):raise ValueError('Layout')
        self.n=n
        self.pf_fields=r['fields']
        self.lengths=np.where(self.boundary.index==0,50,self.boundary.keep)
        mask=np.arange(50)[:,None]<self.lengths[None,:]
        sel=np.flatnonzero(mask).astype(np.int32)
        self.picks=sel
        slot=sel+14*n if len(sel) else np.array([-1],np.int32)
        assert (len(sel)==0 or np.all((slot>=14*n)&(slot<64*n))) and len(sel)==int(self.lengths.sum())
        self.slots=jnp.asarray(slot,jnp.int32)
        state=self.x.value
        self.x=bs.ShortTermState((state[:410],state[410:].reshape(30,-1)[:,sel if len(sel) else np.array([0])]))
        code=self.folder/'compact.so'
        tag='grc_masked_'+digest(code)[:22]
        if tag not in LIBS:
            lib=ctypes.CDLL(str(code.resolve()))
            LIBS[tag]=lib
            jax.ffi.register_ffi_target(tag,jax.ffi.pycapsule(lib.GrCActive),platform='CUDA')
        block=jax.ShapeDtypeStruct((410,n),jnp.float64)
        pf=jax.ShapeDtypeStruct((30,len(slot)),jnp.float64)
        sites=jax.ShapeDtypeStruct((64,n),jnp.float64)
        self.call=jax.ffi.ffi_call(tag,(block,pf,sites,sites),vmap_method='sequential')
        self.step=self.indexed_step
        info.update(indexed_binary=digest(code),indexed_header=digest(self.folder/'compact.cuh'),
             active_pf=int(len(sel)),total_pf=50*n,updated_ionic_scalars=int(410*n+30*len(sel)),
             full_ionic_scalars=1910*n,padded_voltage=True)
        return info

    def indexed_step(self,v,w,x):
        y,p,a,b=self.call(v,w,*x,self.slots)
        return (y,p),a,b

    def values(self,key):
        if key not in self.ix:return super().values(key)
        pre,pf=self.x.value
        idx=self.ix[key][1]
        left=pre[idx[idx<410],:].T
        if key not in self.pf_fields:return left
        p=self.pf_fields.index(key)
        fill=float(self.m['init'][410+p*50])
        base=jnp.full((50*self.n,),fill,dtype=jnp.float64)
        if len(self.picks):base=base.at[self.picks].set(pf[p])
        return jnp.concatenate((left,base.reshape(50,self.n).T),axis=1)
