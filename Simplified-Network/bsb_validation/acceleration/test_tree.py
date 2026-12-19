"""Algebraic, batched GPU and real topology checks of the isolated solver."""
import argparse,time
from pathlib import Path
import network
from network import layer,bc
from streams import write_result
from protocol import GRC,GOC,DT,SIM
from braincell.quad import _staggered as st
import brainstate as bs
import brainunit as u
import jax,jax.numpy as jnp
import numpy as np
import cable


def generic(n,rows,batched,seed=119):
    rng=np.random.default_rng(seed)
    p=[0]
    depth=[0]
    for c in range(1,n-1):
        p.append(int(rng.integers(c)))
        depth.append(depth[p[-1]]+1)
    e=np.array([(i,p[i]) for i in sorted(range(1,n-1),key=lambda x:-depth[x])],np.int32)
    levels=np.r_[0,np.bincount(depth)[1:][::-1].cumsum()].astype(np.int32)
    schedule=cable.pack(e,levels,n)
    size=rows if batched else 1
    lo=-np.exp(rng.uniform(-4,2,(size,n)))
    up=-np.exp(rng.uniform(-4,2,(size,n)))
    lo[:,[0,-1]]=up[:,[0,-1]]=0.
    a=rng.uniform(.2,4,(rows,n))
    rhs=rng.normal(0,50,a.shape)
    rhs[:,-1]=0.
    for c,q in e:
        a[:,c]-=lo[:,c]
        a[:,q]-=up[:,c]
    sol=np.asarray(cable.solve(*map(jnp.asarray,(a,rhs,lo,up)),schedule))
    if not batched:
        thin=np.asarray(cable.thin(*map(jnp.asarray,(a,rhs,lo,up)),cable.pack_thin(e,levels,n)))
        np.testing.assert_allclose(thin,sol,rtol=1.e-11,atol=1.e-11)
    actual=a*sol
    for c,q in e:
        actual[:,c]+=lo[:,c]*sol[:,q]
        actual[:,q]+=up[:,c]*sol[:,c]
    np.testing.assert_allclose(actual,rhs,rtol=1.e-11,atol=1.e-10)
    return float(np.max(abs(rhs-actual)))


def bench(cell,batch,reps=12):
    cell.init_state()
    scheduling=cell.node_scheduling(algorithm='dhs')
    s=st._build_dhs_static_source(cell,node_tree=cell.node_tree,scheduling=scheduling)
    n=s.n_point+1
    layout=cable.pack(s.edges_np,s.level_offsets_np,n)
    th=cable.pack_thin(s.edges_np,s.level_offsets_np,n)
    rng=np.random.default_rng(880)
    def axial(v,extra):
        return np.r_[np.asarray(u.get_mantissa(v)).reshape(-1,n-1)[0]*DT,extra]
    lo=axial(s.lowers_ms_inv,0.)
    up=axial(s.uppers_ms_inv,0.)
    d=np.tile(axial(s.diag_ms_inv,1.),(batch,1))
    d[:,s.dynamic_rows_np]+=1.+rng.uniform(-.005,.2,(batch,len(s.dynamic_rows_np)))
    rhs=np.zeros_like(d)
    rhs[:,s.dynamic_rows_np]=rng.uniform(-80.,30.,(batch,len(s.dynamic_rows_np)))
    @jax.jit
    def original(d,b,l,r):
        diag,eff=st.comp_triang_raw(d,b*u.mV,l,r,s.edges_np,s.level_offsets_np)
        sol=st.comp_backsub_raw(diag,eff,l,s.backsub_indices_np)
        return sol.to_decimal(u.mV)
    @jax.jit
    def fused(d,b,l,r):
        return cable.solve(d,b,l,r,layout)
    @jax.jit
    def thin(d,b,l,r):
        return cable.thin(d,b,l,r,th)
    def timed(fun,x):
        y=jax.block_until_ready(fun(*x))
        start=time.perf_counter()
        for _ in range(reps):
            y=fun(*x)
        jax.block_until_ready(y)
        return np.array(y),1000*(time.perf_counter()-start)/reps
    x=tuple(jnp.asarray(v) for v in (d,rhs,lo,up))
    a,ms1=timed(fused,x)
    b,ms0=timed(original,x)
    c,ms2=timed(thin,x)
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-8)
    np.testing.assert_allclose(c,b,rtol=1e-10,atol=1e-8)
    print('points',n,'cells',batch,'native_ms',ms0,'fused_ms',ms1,'thin_ms',ms2,'max_error',abs(a-b).max(),abs(c-b).max(),flush=True)
    return dict(batch=batch,points=n-1,levels=len(s.level_offsets_np)-1,max_abs=float(abs(a-b).max()),
                rms=float(np.sqrt(np.mean((a-b)**2))),original_ms=ms0,fused_ms=ms1,
                thin_ms=ms2,thin_max_abs=float(abs(c-b).max()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--result',type=Path,required=True)
    p.add_argument('--tiny',action='store_true')
    a=p.parse_args()
    bs.environ.set(precision=64)
    assert jax.devices()[0].platform=='gpu'
    cable.register()
    report={'device':jax.devices()[0].device_kind,'jax':jax.__version__}
    report['synthetic_residuals']=[generic(n,b,k) for n,b in ((3,1),(32,257),(144,197),(722,70)) for k in (False,True)]
    print(report,flush=True)
    for e,l,n in [(np.array([[1,1]]),[0,1],3),(np.array([[1,0],[1,0]]),[0,2],4)]:
        try:cable.pack(e,l,n)
        except ValueError:pass
        else:raise AssertionError('Malformed tree accepted')
    cells,_=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
    for k in (GRC,GOC):
        report[k]=bench(cells[k],3 if a.tiny else (28615 if k==GRC else 70))
    write_result(a.result,report)
