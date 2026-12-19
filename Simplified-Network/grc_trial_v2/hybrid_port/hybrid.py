"""Adaptive correction of the frozen quadratic PF one-port.

Interface equations use the same sign and implicit diagonal as port_lab.
The default mode never infers a gate reset at a mode transition.
"""
import ctypes,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import brainstate as bs
import brainunit as u
from boundary import HistoryPort, Port
from packed import Forward,LIBS,digest
from pf_load_screen import geometry
from profile_check import check

BIN={.025:'bin25',.0125:'bin125'}

def fit_laws(parent,dt):
    parent=Path(parent)
    paths={.025:['circuit/laws14.json'],.0125:['rates/dev_quad_0.0125_fit.json','expanded/extra_fit_0.0125.json']}[dt]
    laws={}
    hashes={}
    for rel in paths:
        path=parent/rel
        raw=json.loads(path.read_text())
        hashes[rel]=digest(path)
        if raw['dt']!=dt:raise ValueError('Wrong fit grid')
        if laws:
            assert all(fit[k]==raw[k] for k in ['train_sha256','input_sha256','tau','dt'])
        else:fit=raw.copy()
        for m in raw['variants']:
            if m['kind']!='quad':continue
            k=m['keep']
            if k in laws:assert m==laws[k]
            if len(m['coef'])!=35 or m['direct']<=0.:raise ValueError('Not the frozen quadratic')
            laws[k]=m
    fit['variants']=[laws[k] for k in range(14)]
    return fit,hashes

def extrap(x,x1,x2):
    d=x-x1
    return x+d+(d-(x1-x2))

def signed_slots(keep):
    # Store retained sites in native order, then group the tail threads by cell.
    # The memory layout of the actual voltage and calcium observations is unchanged.
    n=len(keep)
    ix=np.arange(50*n,dtype=np.int32).reshape(50,n)+14*n
    mask=(np.arange(50)[:,None]<keep[None,:])
    slots=np.concatenate((ix[mask],-1-ix.T[~mask.T]))
    indices=np.where(slots>=0,slots,-slots-1)
    assert np.array_equal(np.sort(indices),ix.ravel())
    assert np.array_equal(indices[slots<0]//n>=14+keep[indices[slots<0]%n],np.ones((slots<0).sum(),bool))
    return slots,np.argsort(indices).astype(np.int32)

# Columns correspond to exact anchors, prediction slots per cycle, voltage
# slope, curvature (physical units per ms, per ms^2), upper bound in mV, mode.
# Mode 1 is quadratic plus residual, 2 removes the residual correction,
# 3 removes the fitted predictor (finite-difference residual extrapolation only).
def configuration(anchors=3,skips=2,slope=.6,curve=2.,ceiling=-57.,mode=1):
    if anchors<3 or skips not in range(5) or mode not in (0,1,2,3) or slope<0. or curve<0.:
        raise ValueError('Invalid cycle')
    return [anchors,skips,slope,curve,ceiling,mode]

class Adaptive(HistoryPort):
    def __init__(self,path,gr,dt,fit,keep,policies):
        n=len(keep)
        super().__init__(path,gr,dt,fit,np.asarray(keep)+1,keep,monitor=True)
        p=np.asarray(policies)
        if p.shape!=(n,6):raise ValueError('One policy per cell')
        if not np.isfinite(p).all() or not all(configuration(*v.tolist())==v.tolist() for v in np.unique(p,axis=0)):
            raise ValueError('Invalid adaptive policy')
        self.policy=p
        self.anchors,self.skips,self.slope,self.curve,self.ceiling,self.mode=map(jnp.asarray,p.T)
        self.clock=bs.ShortTermState(jnp.int32(0))
        self.cool=bs.ShortTermState(jnp.zeros(n,jnp.int32))
        self.v1=bs.ShortTermState(jnp.full((n,64),-65.,jnp.float64))
        self.v2=bs.ShortTermState(self.v1.value)
        self.errors=bs.ShortTermState(jnp.zeros((3,n),jnp.float64))
        self.usage=bs.ShortTermState(jnp.zeros(n,jnp.int32))
        self.skip=bs.ShortTermState(jnp.zeros(n,jnp.float64))
        self.q=bs.ShortTermState(jnp.zeros(n,jnp.float64))
        self.corr=bs.ShortTermState(jnp.zeros(n,jnp.float64))
        self.g=jnp.asarray([geometry(int(k))[0] for k in keep])
        self.first=14+self.keep
        self.mask=jnp.asarray(np.arange(64)[None,:]>=self.first[:,None])
        self.axial=bs.ShortTermState(jnp.zeros(n,jnp.float64))

    def parameters(self,src,shape):
        n=len(self.keep)
        old=self.gr.V.value.to_decimal(u.mV)
        step=self.clock.value
        self.clock.value=step+1
        # Both the proximal warning and the distal wave must be quiet.
        # Inputs at the current transition and reference voltages are never read here.
        dv=old-self.v1.value
        dd=dv-(self.v1.value-self.v2.value)
        quiet=(jnp.max(old,axis=1)<self.ceiling)&(jnp.max(jnp.abs(dv),axis=1)<self.dt*self.slope)
        quiet&=(jnp.max(jnp.abs(dd),axis=1)<self.dt**2*self.curve)
        since=jnp.where(quiet,self.cool.value+1,0).astype(jnp.int32)
        self.cool.value=since
        period=(self.anchors+self.skips).astype(jnp.int32)
        allowed=(step%period>=self.anchors)&(step*self.dt>=2.)&(since>=4)&(self.mode!=0)
        # Update the six canonical histories even on the exact steps.
        raw=super().parameters(src,shape)
        k=13+self.keep
        row=src.dynamic_rows_np[k]
        cap=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=self.dt/jnp.broadcast_to(cap,shape)[np.arange(n),row]
        v=old[np.arange(n),k]
        q=raw[2]/scale+self.direct*v
        q=jnp.where(self.mode==3,0.,q)
        e=self.errors.value
        corr=jnp.where(self.mode==2,0.,extrap(e[0],e[1],e[2]))
        self.q.value=q
        self.corr.value=corr
        self.skip.value=allowed.astype(jnp.float64)
        self.usage.value=self.usage.value+allowed.astype(jnp.int32)
        return jnp.stack((self.skip.value,raw[1],scale*(q+corr-self.direct*v)))

    def solve(self,src,num,shape,*,rhs=None):
        n=len(self.keep)
        ix=np.arange(n)
        old=self.gr.V.value.to_decimal(u.mV)
        k=13+self.keep
        # A guard decision precedes the solve and is used by both kernels.
        point=super().solve(src,num,shape,rhs=rhs)
        cv=np.asarray(self.gr.node_tree.cv_to_mid_node_id,dtype=int)
        np.testing.assert_array_equal(src.point_id_to_row_np[cv],src.dynamic_rows_np)
        z=point.to_decimal(u.mV)
        y,b=self.law.value
        before=old[ix,k]
        after=z[ix,cv[k]]
        e=y*before+b-self.q.value
        self.errors.value=jnp.stack([e,*self.errors.value[:2]])
        # Match the predicted interface current exactly. Spread the consistency
        # correction down the hidden chain with the passive one-step response.
        v=extrap(old,self.v1.value,self.v2.value)
        prediction=after-(y*after+b)/self.g
        fix=prediction-v[ix,k+1]
        g=geometry(1)[0]
        cap,leak=geometry(1)[1:3]
        a=2.+(cap/self.dt+leak)/g
        factor=2./(a+np.sqrt(a*a-4.))
        weights=factor**np.maximum(np.arange(64)[None,:]-self.first[:,None],0)
        v=v+fix[:,None]*weights
        use=self.skip.value>0
        self.v2.value=self.v1.value
        self.v1.value=old
        result=jnp.where(self.mask&use[:,None],v,z[:,cv])
        self.axial.value=y*after+b-self.g*(after-result[ix,k+1])
        z=z.at[:,cv].set(result)
        # Restore algebraic midpoints on skipped rows. Distal points have no stimulus or output.
        pa=np.full(123,-1,dtype=int)
        pa[src.edges_np[:,0]]=src.edges_np[:,1]
        nodes=pa[src.dynamic_rows_np[14:]]
        np.testing.assert_array_equal(pa[nodes],src.dynamic_rows_np[13:63])
        ids=np.argsort(src.point_id_to_row_np)[nodes]
        ratio=np.full(50,.5)
        ratio[0]=geometry(0)[0]/(2*geometry(0)[3])
        mid=result[:,13:63]+ratio[None,:]*(result[:,14:]-result[:,13:63])
        z=z.at[:,ids].set(jnp.where(self.mask[:,14:]&use[:,None],mid,z[:,ids]))
        tip=src.edges_np[src.edges_np[:,1]==src.dynamic_rows_np[63],0]
        if len(tip):
            assert len(tip)==1
            tip_id=int(np.argsort(src.point_id_to_row_np)[tip[0]])
            z=z.at[:,tip_id].set(jnp.where(use,result[:,63],z[:,tip_id]))
        return z*u.mV

class Hybrid(Forward):
    def __init__(self,root,binroot,dt,port):
        super().__init__(Path(root)/BIN[dt],dt,boundary=port)
        self.bindir=Path(binroot)/BIN[dt]

    def reset(self,gr):
        fields=check(gr)
        meta=super().reset(gr)
        n=len(self.boundary.keep)
        slots,rev=signed_slots(self.boundary.keep)
        self.rev=rev
        self.slots=jnp.asarray(slots)
        p=self.m['regions']['pf']
        assert len(p['fields'])==30 and p['offset']==410
        self.pf_fields=p['fields']
        initial=np.asarray(self.m['init'][410:]).reshape(30,50)
        assert np.all(initial==initial[:,0:1])
        self.x1=bs.ShortTermState(self.x.value)
        self.x2=bs.ShortTermState(self.x.value)
        libpath=self.bindir/'hybrid.so'
        h=digest(libpath)
        tag='grc_hybrid_'+h[:22]
        if tag not in LIBS:
            lib=ctypes.CDLL(str(libpath.resolve()))
            LIBS[tag]=lib
            jax.ffi.register_ffi_target(tag,jax.ffi.pycapsule(lib.GrCHybrid),platform='CUDA')
        data=jax.ShapeDtypeStruct((1910,n),jnp.float64)
        site=jax.ShapeDtypeStruct((64,n),jnp.float64)
        self.call=jax.ffi.ffi_call(tag,(data,site,site),vmap_method='sequential')
        self.step=self.switched
        return dict(meta,hybrid_binary=h,hybrid_header=digest(self.bindir/'hybrid.cuh'),guard_fields=fields,
                    retained_pf=int((slots>=0).sum()),tail_pf=int((slots<0).sum()))

    def switched(self,v,w,x):
        y,a,b=self.call(v,w,x,self.x1.value,self.x2.value,self.boundary.skip.value,self.slots)
        self.x2.value=self.x1.value
        self.x1.value=x
        return y,a,b

    def values(self,key):
        if key not in self.pf_fields:return super().values(key)
        v=self.x.value
        n=v.shape[1]
        ids=self.ix[key][1]
        pre=v[ids[ids<410]].T
        post=v[410:].reshape(30,-1)[self.pf_fields.index(key),self.rev].reshape(50,n).T
        return jnp.concatenate([pre,post],axis=1)

def attach(root,binroot,fit,gr,keep,policies):
    dt=fit['dt']
    port=Adaptive(Path(root)/'port.so',gr,dt,fit,keep,policies)
    step=Hybrid(root,binroot,dt,port).attach(gr)
    return step,port
