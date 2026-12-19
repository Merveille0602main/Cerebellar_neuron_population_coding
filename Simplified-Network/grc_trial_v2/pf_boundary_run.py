"""Coupled single-GrC screen of frozen causal PF loads on a padded GPU mesh.

Original 64-CV control and oracle are positive controls. Only oracle sees a
recorded distal voltage during integration. Padded rows are never benchmarks.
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

DT=.025
KEEPS=(0,3,6,9,13)
MODELS=[dict(name='ref',kind='ref',keep=50)]+[
    dict(name=f'{kind}_{k}',kind=kind,keep=k)
    for kind in ('oracle','cut','rc_fit','linear','quadratic') for k in KEEPS]


def stamp_boundary(gr, rows, fit, g, teacher):
    """Insert I_out = d*(V_new - V_old) + f(V_old, memory) in the Hines rows."""
    gpu.active_support(gr)
    total=len(MODELS)*rows
    ra=gr._runtime.geometry['Ra']
    factors=np.ones((total,64))
    port=np.zeros(total,np.int32)
    weights=np.zeros((total,35))
    direct=np.zeros(total)
    bias=np.zeros(total)
    truth=np.zeros(total)
    for j,m in enumerate(MODELS):
        sl=slice(j*rows,(j+1)*rows)
        keep=m['keep']
        if m['kind']=='ref':continue
        port[sl]=13+keep
        # Isolate the unused distal padding just as in screen.py. Neither
        # recordings nor gates assigned to the padding are scored.
        factors[sl,14+keep]=1.e12
        if m['kind']=='cut':continue
        if m['kind']=='oracle':
            truth[sl]=g[keep]
            continue
        law=fit['port'][str(keep)][m['kind']]
        w=law['weights_pA']
        weights[sl,:len(w)]=w
        direct[sl]=law['direct_nS']
        bias[sl]=law['bias_pA']
    ra.value=ra.value*jnp.asarray(factors)
    gr._runtime.dhs_source=None
    gr._runtime.dhs_static_cache=None
    idx=np.arange(total)
    decay=jnp.exp(-DT/jnp.array(fit['tau_ms']))
    memory=bs.ShortTermState(jnp.zeros((total,len(decay)),dtype=jnp.float64))
    boundary=bs.ShortTermState(jnp.zeros((len(KEEPS),rows),dtype=jnp.float64))
    left,right=np.triu_indices(len(decay)+1)
    assert fit['dt_ms']==DT and fit['initial_mV']==-65. and fit['voltage_scale_mV']==100.

    def solve(source,num,shape,*,rhs=None):
        if rhs is not None:raise ValueError("Unexpected extra solve")
        row=source.dynamic_rows_np[port]
        capacitance=(source.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=DT/jnp.broadcast_to(capacitance,shape).reshape(total,source.n_point)[idx,row]
        old=gr.V.value.to_decimal(u.mV)[idx,port]
        z=(old+65.)/100.
        h=memory.value*decay+(1.-decay)*z[:,None]
        memory.value=h
        hist=jnp.concatenate((z[:,None],h),axis=1)
        x=jnp.concatenate((hist,hist[:,left]*hist[:,right]),axis=1)
        lag=jnp.asarray(bias)+jnp.sum(x*jnp.asarray(weights),axis=1)
        # Only the five oracle rows use the contemporaneous distal trace.
        contrib=jnp.zeros(total).at[rows:6*rows].set(boundary.value.reshape(-1))
        diag=u.get_mantissa(num.diags).at[idx,row].add(scale*jnp.asarray(direct+truth))
        source_pa=jnp.asarray(direct)*old+jnp.asarray(truth)*contrib-lag
        b=num.solves.to_decimal(u.mV).at[idx,row].add(scale*source_pa)
        return cable.cable(source,replace(num,diags=diag,solves=u.Quantity(b,u.mV)),shape)
    st._solve_dhs_voltage_system=solve
    return boundary


def run(bank_name,raw,results,out):
    start=time.perf_counter()
    def log(*x):print(round(time.perf_counter()-start,2),*x,flush=True)
    fit_path=results/'load_screen/fits.json'
    fit=json.loads(fit_path.read_text())
    report=json.loads((results/'port_reference/summary.json').read_text())
    assert fit['train_sha256']==report['banks']['dev']['sha256']
    g={r['keep']:r['g_nS'] for r in report['ports']}
    cases,duration=bank(bank_name)
    n=len(cases)
    meta=report['banks'][bank_name]
    assert sha(json.dumps(cases,sort_keys=True).encode())==meta['input_sha256']
    traces=np.load(raw/f'{bank_name}_{DT}_ref.npy',mmap_mode='r')
    assert sha(traces)==meta['raw_sha256']
    teacher=np.take(traces[1:],8+np.array(KEEPS),axis=2).transpose(0,2,1)
    out.mkdir(exist_ok=True,parents=True)
    log('input',bank_name,n,'cells',n*len(MODELS))
    with model_v1.profile():
        net,gr=setup('ref',cases*len(MODELS),DT,duration)
        log('built')
        net.prepare_run(dt=DT*u.ms)
        boundary=stamp_boundary(gr,n,fit,g,teacher)
        ca=dict(gr._family_ion_nodes())[('ion_channels','ca')]
        def read():
            v=gr.V.value.to_decimal(u.mV)[:,np.array(PROBES)]
            c=ca.Ci.value.to_decimal(u.mM)[:,1:5]
            return jnp.concatenate((v,c),axis=1).reshape(len(MODELS),n,-1)
        @bs.transform.jit
        def step(times,clamp):
            def transition(carry,args):
                t,voltage=args
                gr._set_current_time(t*u.ms)
                boundary.value=voltage
                net.update()
                return carry,read()
            return bs.transform.scan(transition,(),(times,clamp))
        log('prepared')
        v=np.lib.format.open_memmap(out/f'{bank_name}.npy',mode='w+',dtype=np.float64,
                  shape=(len(traces),len(MODELS),n,len(LABELS)+4))
        v[0]=np.asarray(read())
        for t in range(0,len(teacher),400):
            grid=jnp.asarray((t+np.arange(400))*DT,dtype=jnp.float64)
            _,part=jax.block_until_ready(step(grid,jnp.asarray(teacher[t:t+400])))
            v[t+1:t+401]=np.asarray(part)
            if not t or (t+400)%1600==0:log('ms',(t+400)*DT)
        v.flush()
        diff=np.max(np.abs(v[:,0,:,:21]-traces[:,:,:21]))
        archive_events=(traces[:-1,:,:21]<-20.)&(traces[1:,:,:21]>=-20.)
        np.testing.assert_array_equal(archive_events,(v[:-1,0,:,:21]<-20.)&(v[1:,0,:,:21]>=-20.))
        info=dict(cases=cases,labels=LABELS+['ca'+str(i) for i in range(4)],dt_ms=DT,models=MODELS,
            duration_ms=duration,device=jax.devices()[0].device_kind,braincell=__import__('braincell').__version__,
            jax=jax.__version__,input_sha256=meta['input_sha256'],traces_sha256=sha(v),
            teacher_sha256=meta['raw_sha256'],fits_sha256=sha(fit_path.read_bytes()),
            runner_sha256=sha(Path(__file__).read_bytes()),max_reference_voltage_difference_mV=float(diff),
            isolation_Ra_factor=1.e12,scope='Padded coupled GrC screen only. Teacher forcing only for oracle.')
        (out/f'{bank_name}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        log('saved. max reference difference mV',diff)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--bank',choices=['dev','challenge'],default='dev')
    p.add_argument('--results',type=Path,default=Path(__file__).parent/'results')
    a=p.parse_args()
    bs.environ.set(precision=64)
    assert jax.default_backend()=='gpu'
    sparse_kinetics.install(extended=True)
    low_memory.install()
    intrinsic_v1.install()
    painted_hh.step_dense=painted_hh.cell_module.ind_exp_euler_step
    painted_hh.cell_module.ind_exp_euler_step=painted_hh.step
    cable.register()
    run(a.bank,a.raw,a.results,a.work)
