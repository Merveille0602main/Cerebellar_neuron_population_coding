"""Enumerate active PF prefix lengths and then confirm on true short cells.

screen = all lengths, exact two-way disconnection of the unused tail.
panel = complete 235 cases on a shortlist using the same disconnection.
short = one actual truncated morphology. Never use screen for cost estimates.
Each valid cell sees a six-state causal boundary. Only ref gets an intact PF.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import time
import validate_gpu as gpu
from validate_gpu import (np, jax, jnp, bs, u, st, model_v1, bank, setup, PROBES,
                          LABELS, sha, sparse_kinetics, low_memory, intrinsic_v1,
                          painted_hh, cable)

CLOCK=time.perf_counter()


def log(*x):
    print(round(time.perf_counter()-CLOCK,2),*x,flush=True)


def grid(d,masked=True):
    """Return lists of steps and electrical models in this batch."""
    if d.mode=='screen':
        keys=['dev','challenge']
        sizes=list(range(50))
    else:
        keys=['dev','challenge','archive']
        sizes=d.keep or []
        if d.mode=='short':
            assert len(sizes)==1 and 13<=sizes[0]<=49
        if d.mode=='panel':
            assert len(sizes)==len(set(sizes)) and all(0<=k<50 for k in sizes)
    models=([dict(name='ref',keep=50,kind='ref')] if masked else [])
    models.extend(dict(name=f'k{k}',kind='quadratic',keep=k) for k in sizes)
    groups={}
    for key in keys:
        cases,duration=bank(key)
        if key=='challenge' and d.mode=='screen':
            selected=['unstimulated','long8','long9','long10','long11','long12']
            cases=[row for row in cases if row['name'] in selected]
            assert [row['name'] for row in cases]==selected
        groups[key]=(cases,duration)
    return groups,models


def load_law(gr,fit,ks,dt,disconnect):
    """Stamp positive feedthrough implicitly and memory current explicitly."""
    n=len(ks)
    assert gr.V.value.dtype==jnp.float64 and gr.pop_size[0]==n
    ix=np.arange(n)
    decay=jnp.exp(-dt/jnp.asarray(fit['tau_ms']))
    assert len(decay)==6 and fit['dt_ms']==dt
    assert fit['initial_mV']==-65. and fit['voltage_scale_mV']==100.
    port=ks+13
    valid=ks!=50
    port=np.where(valid,port,13)
    weights=np.zeros((n,35))
    direct=np.zeros(n)
    bias=np.zeros(n)
    for k in np.unique(ks[valid]):
        p=fit['port'][str(k)]['quadratic']
        assert len(p['weights_pA'])==35 and p['direct_nS']>0
        direct[ks==k]=p['direct_nS']
        bias[ks==k]=p['bias_pA']
        weights[ks==k]=p['weights_pA']
    if not disconnect:
        assert np.all(ks==gr.n_cv-14)
    assert np.isfinite(weights).all() and np.isfinite(bias).all()
    memory=bs.ShortTermState(jnp.zeros((n,len(decay)),dtype=jnp.float64))
    left,right=np.triu_indices(7)
    def solve(src,num,shape,*,rhs=None):
        if rhs is not None:raise ValueError("Unsupported extra RHS")
        row=src.dynamic_rows_np[port]
        capacitance=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=dt/jnp.broadcast_to(capacitance,shape).reshape(n,src.n_point)[ix,row]
        diag=u.get_mantissa(num.diags)
        if disconnect:
            parent=np.full(src.n_point,-1,dtype=int)
            child_id,parent_id=src.edges_np.T
            parent[child_id]=parent_id
            next_row=src.dynamic_rows_np[port+1]
            node=parent[next_row]
            # Each cut has a zero-capacitance node between the two midpoints.
            assert (node>=0).all() and not np.isin(node,src.dynamic_rows_np).any()
            np.testing.assert_array_equal(parent[node],row)
            assert np.all(np.bincount(parent_id,minlength=src.n_point)[node]==1)
            lo=jnp.broadcast_to(u.get_mantissa(num.lowers),diag.shape)
            up=jnp.broadcast_to(u.get_mantissa(num.uppers),diag.shape)
            # Each axial edge contributes -offdiagonal to its own row's
            # diagonal. Delete BOTH stamps, preserving local capacitance.
            a=jnp.where(valid,lo[ix,node],0.)
            b=jnp.where(valid,up[ix,node],0.)
            diag=diag.at[ix,node].add(a).at[ix,row].add(b)
            num=replace(num,lowers=lo.at[ix,node].add(-a),uppers=up.at[ix,node].add(-b))
        old=gr.V.value.to_decimal(u.mV)[ix,port]
        z=(old+65.)/100.
        h=decay*memory.value+(1.-decay)*z[:,None]
        memory.value=h
        v=jnp.concatenate((z[:,None],h),axis=1)
        x=jnp.concatenate((v,v[:,left]*v[:,right]),axis=1)
        lag=jnp.asarray(bias)+jnp.sum(x*jnp.asarray(weights),axis=1)
        diag=diag.at[ix,row].add(scale*jnp.asarray(direct))
        b=num.solves.to_decimal(u.mV).at[ix,row].add(scale*(jnp.asarray(direct)*old-lag))
        fn=cable.cable if disconnect else gpu.thin
        return fn(src,replace(num,diags=diag,solves=u.Quantity(b,u.mV)),shape)
    st._solve_dhs_voltage_system=solve
    return memory


def run(a):
    dt=a.dt
    padded=a.mode!='short'
    groups,models=grid(a,padded)
    sources=sum((x for x,d in groups.values()),[])
    duration=max(d for x,d in groups.values())
    n=len(sources)
    keeps=np.repeat([m['keep'] for m in models],n)
    tmpl='ref' if padded else 'cut'+str(int(keeps[0]))
    log('start',a.mode,dt,'batch',len(keeps),'cases per layout',n,'template',tmpl)
    a.work.mkdir(exist_ok=True,parents=True)
    with model_v1.profile():
        net,gr=setup(tmpl,sources*len(models),dt,duration)
        log('built')
        net.prepare_run(dt=dt*u.ms)
        gpu.active_support(gr)
        fits=a.fit_dir/f'fits_{dt}.json'
        fit=json.loads(fits.read_text(encoding='utf8'))
        assert sha(json.dumps(groups['dev'][0],sort_keys=True).encode())==fit['input_sha256']
        h=load_law(gr,fit,keeps,dt,padded)
        ca=dict(gr._family_ion_nodes())[('ion_channels','ca')]
        def read():
            v=gr.V.value.to_decimal(u.mV)[:,np.array(PROBES)]
            c=ca.Ci.value.to_decimal(u.mM)[:,1:5]
            return jnp.concatenate((v,c),axis=1).reshape(len(models),n,-1)
        @bs.transform.jit
        def step(times):
            def tick(flag,t):
                gr._set_current_time(t*u.ms)
                net.update()
                bad=~(jnp.isfinite(gr.V.value.to_decimal(u.mV)).all(axis=1)&
                      jnp.isfinite(ca.Ci.value.to_decimal(u.mM)).all(axis=1)&
                      jnp.isfinite(h.value).all(axis=1))
                return flag|bad,read()
            return bs.transform.scan(tick,jnp.zeros(len(keeps),dtype=bool),times)
        log('prepared')
        start=0
        files={}
        stats=[]
        invalid=np.zeros(len(keeps),bool)
        for key,(rows,end) in groups.items():
            stem=f'{a.mode}_{key}_{dt}'
            size=round(end/dt)+1
            sl=slice(start,start+len(rows))
            start+=len(rows)
            path=a.work/(stem+'.npy')
            out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(size,len(models),len(rows),25))
            out[0]=np.asarray(read())[:,sl]
            files[key]=stem,sl,out
        block=400
        for t in range(0,round(duration/dt),block):
            now=time.perf_counter()
            times=jnp.asarray((np.arange(block)+t)*dt,dtype=jnp.float64)
            bad,samples=jax.block_until_ready(step(times))
            stats.append(time.perf_counter()-now)
            invalid |= np.asarray(bad)
            vv=np.asarray(samples)
            for key,(stem,sl,out) in files.items():
                if t+1>=len(out):continue
                out[t+1:t+block+1]=vv[:,:,sl]
                if t+block+1==len(out):
                    out.flush()
                    rows,end=groups[key]
                    info=dict(bank=key,mode=a.mode,cases=rows,labels=LABELS+['ca'+str(i) for i in range(4)],
                        dt_ms=dt,models=models,duration_ms=end,physical_cv=int(gr.n_cv),
                        device=jax.devices()[0].device_kind,braincell=__import__('braincell').__version__,
                        jax=jax.__version__,input_sha256=sha(json.dumps(rows,sort_keys=True).encode()),
                        traces_sha256=sha(out),fits_sha256=sha(fits.read_bytes()),block_seconds=stats,
                        nonfinite_rows=np.flatnonzero(invalid.reshape(len(models),n)[:,sl]).tolist(),
                        runner_sha256=sha(Path(__file__).read_bytes()),exact_disconnection=padded,
                        notes='Step times include every bank in the batch, no throughput claim.')
                    (a.work/(stem+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
                    log(stem,'saved',out.shape,'nonfinite',info['nonfinite_rows'][:15])
            if t==0 or (t+block)%(block*4)==0:log('through ms',(t+block)*dt,'seconds',round(stats[-1],3))
        assert abs(float(gr.current_time.to_decimal(u.ms))-duration)<1.e-5


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['screen','panel','short'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--fit-dir',type=Path,required=True)
    p.add_argument('--dt',type=float,choices=(.025,.0125),required=True)
    p.add_argument('--keep',type=int,nargs='*')
    args=p.parse_args()
    bs.environ.set(precision=64)
    assert jax.default_backend()=='gpu'
    sparse_kinetics.install(extended=True)
    low_memory.install()
    intrinsic_v1.install()
    painted_hh.step_dense=painted_hh.cell_module.ind_exp_euler_step
    painted_hh.cell_module.ind_exp_euler_step=painted_hh.step
    cable.register()
    run(args)
