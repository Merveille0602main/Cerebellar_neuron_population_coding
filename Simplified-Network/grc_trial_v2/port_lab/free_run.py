"""Free-running diagnostic of history models, exactly remove both stamps.
No retained CV after the last detector. Unused cable columns are padding
for a single simultaneous JIT, not used for any speed estimate.
"""
from pathlib import Path
import argparse
import json
from dataclasses import replace
import time
import validate_gpu as gpu
from validate_gpu import (np,jnp,jax,bs,u,st,model_v1,bank,setup,PROBES,LABELS,sha,
                          sparse_kinetics,low_memory,intrinsic_v1,painted_hh,cable)

CLOCK=time.perf_counter()


def log(*xs):
    print(round(time.perf_counter()-CLOCK,2),*xs,flush=True)


def configure():
    bs.environ.set(precision=64)
    assert jax.default_backend()=='gpu'
    sparse_kinetics.install(extended=True)
    low_memory.install()
    intrinsic_v1.install()
    painted_hh.step_dense=painted_hh.cell_module.ind_exp_euler_step
    painted_hh.cell_module.ind_exp_euler_step=painted_hh.step
    cable.register()


def sever(src,num,port,valid):
    n=len(port)
    ix=np.arange(n)
    row=src.dynamic_rows_np[port]
    parent=np.full(src.n_point,-1,dtype=int)
    a,b=src.edges_np.T
    parent[a]=b
    node=parent[src.dynamic_rows_np[port+1]]
    assert (node>=0).all() and not np.isin(node,src.dynamic_rows_np).any()
    np.testing.assert_array_equal(parent[node],row)
    assert np.all(np.bincount(b,minlength=src.n_point)[node]==1)
    diag=u.get_mantissa(num.diags)
    lo=jnp.broadcast_to(u.get_mantissa(num.lowers),diag.shape)
    up=jnp.broadcast_to(u.get_mantissa(num.uppers),diag.shape)
    a=jnp.where(valid,lo[ix,node],0.)
    b=jnp.where(valid,up[ix,node],0.)
    diag=diag.at[ix,node].add(a).at[ix,row].add(b)
    return replace(num,diags=diag,lowers=lo.at[ix,node].add(-a),uppers=up.at[ix,node].add(-b))


def install(gr,fit,variants,ncase):
    gpu.active_support(gr)
    dt=fit['dt']
    n=len(variants)*ncase
    assert gr.V.value.dtype==jnp.float64 and gr.pop_size[0]==n
    ix=np.arange(n)
    lag=np.array(fit['lag'])
    decay=jnp.exp(-dt/jnp.asarray(fit['tau']))
    ks=np.repeat([v['keep'] for v in variants],ncase)
    port=np.where(ks!=50,ks+13,13)
    powers=sorted({tuple(p) for m in variants[1:] for p in m['powers']})
    mapping={p:i for i,p in enumerate(powers)}
    params=np.zeros((len(variants),len(powers)))
    for j,m in enumerate(variants[1:],1):
        for t,w in zip(m['powers'],m['coef'],strict=True):
            params[j,mapping[tuple(t)]]=w
    weights=jnp.asarray(np.repeat(params,ncase,axis=0))
    direct=jnp.asarray(np.repeat([m.get('direct',0.) for m in variants],ncase))
    bias=jnp.asarray(np.repeat([m.get('bias',0.) for m in variants],ncase))
    a,b,c=np.array(powers).T
    memory=bs.ShortTermState(jnp.zeros((n,len(decay)),dtype=jnp.float64))
    delay=bs.ShortTermState(jnp.zeros((n,lag.max()),dtype=jnp.float64))
    def solve(src,num,shape,*,rhs=None):
        if rhs is not None:raise ValueError('Unexpected extra RHS')
        num=sever(src,num,port,ks!=50)
        row=src.dynamic_rows_np[port]
        capacitance=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=dt/jnp.broadcast_to(capacitance,shape).reshape(n,src.n_point)[ix,row]
        old=gr.V.value.to_decimal(u.mV)[ix,port]
        z=(old+65.)/100.
        h=decay*memory.value+(1.-decay)*z[:,None]
        memory.value=h
        x=jnp.concatenate((z[:,None],h,delay.value[:,lag-1],jnp.ones((n,1))),axis=1)
        delay.value=jnp.concatenate((z[:,None],delay.value[:,:-1]),axis=1)
        f=bias+jnp.sum(weights*(x[:,a]*x[:,b]*x[:,c]),axis=1)
        diag=num.diags.at[ix,row].add(scale*direct)
        rhs=num.solves.to_decimal(u.mV).at[ix,row].add(scale*(direct*old-f))
        return cable.cable(src,replace(num,diags=diag,solves=u.Quantity(rhs,u.mV)),shape)
    st._solve_dhs_voltage_system=solve
    return memory


def run(args):
    fit=json.loads(args.laws.read_text())
    dt=fit['dt']
    cases,duration=bank('dev')
    assert sha(json.dumps(cases,sort_keys=True).encode())==fit['input_sha256']
    variants=[dict(name='ref',kind='ref',keep=50)]+fit['variants']
    ncase=len(cases)
    total=len(variants)*ncase
    log('start',dt,total)
    with model_v1.profile():
        net,gr=setup('ref',cases*len(variants),dt,duration)
        log('built')
        net.prepare_run(dt=dt*u.ms)
        h=install(gr,fit,variants,ncase)
        ca=dict(gr._family_ion_nodes())[('ion_channels','ca')]
        def read():
            v=gr.V.value.to_decimal(u.mV)[:,np.array(PROBES)]
            c=ca.Ci.value.to_decimal(u.mM)[:,1:5]
            return jnp.concatenate((v,c),axis=1).reshape(len(variants),ncase,-1)
        @bs.transform.jit
        def step(times):
            def tick(flag,t):
                gr._set_current_time(t*u.ms)
                net.update()
                bad=~(jnp.isfinite(gr.V.value.to_decimal(u.mV)).all(axis=1)&
                      jnp.isfinite(ca.Ci.value.to_decimal(u.mM)).all(axis=1)&
                      jnp.isfinite(h.value).all(axis=1))
                return flag|bad,read()
            return bs.transform.scan(tick,jnp.zeros(total,dtype=bool),times)
        log('prepared')
        args.work.mkdir(parents=True,exist_ok=True)
        stem=f'port_dev_{dt}'
        invalid=np.zeros(total,bool)
        size=round(duration/dt)+1
        path=args.work/(stem+'.npy')
        out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(size,len(variants),ncase,25))
        out[0]=np.asarray(read())
        block=400
        for t in range(0,size-1,block):
            times=jnp.asarray((np.arange(block)+t)*dt,dtype=jnp.float64)
            bad,samples=jax.block_until_ready(step(times))
            invalid |= np.asarray(bad)
            out[t+1:t+block+1]=np.asarray(samples)
            if t==0 or (t+block)%(block*4)==0:log('through ms',(t+block)*dt,int(invalid.sum()))
        out.flush()
        models=[{k:m[k] for k in ('name','keep','kind')} for m in variants]
        info=dict(bank='dev',mode='free',cases=cases,labels=LABELS+['ca'+str(i) for i in range(4)],
            dt_ms=dt,models=models,duration_ms=duration,device=jax.devices()[0].device_kind,
            braincell=__import__('braincell').__version__,jax=jax.__version__,input_sha256=fit['input_sha256'],
            traces_sha256=sha(out),fits_sha256=sha(args.laws.read_bytes()),
            nonfinite_rows=np.flatnonzero(invalid).tolist(),runner_sha256=sha(Path(__file__).read_bytes()),
            exact_disconnection=True)
        (args.work/(stem+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        assert abs(float(gr.current_time.to_decimal(u.ms))-duration)<1.e-5


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--laws',type=Path,required=True)
    configure()
    run(p.parse_args())
