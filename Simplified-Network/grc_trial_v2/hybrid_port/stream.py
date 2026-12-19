"""Bounded-residency validation of many cuts. One process and one prepared net per call.

Raw trajectories are stored privately by cut on the Linux filesystem. Only
one cut and one reference need be resident during strict scoring.
"""
from contextlib import ExitStack
import argparse,os,json,time,ctypes,gc
from pathlib import Path
import numpy as np
from score_lean import digest,grade,discard,sha
from test_run import configure,st,thin,model_v1,signal,PROBE,ALL,setup,jax,jnp,u,bs,fit_laws,attach
HERE=Path(__file__).resolve().parent

def score(a,manifest):
    label=manifest['bank']
    dt=manifest['dt']
    cuts=manifest['cuts']
    stem=f'{a.name}_{label}_{dt}'
    ref=a.ref if label in ('dev','challenge','archive') else a.independent
    raw=a.work/stem
    zshape=tuple(manifest['shape'])
    assert np.prod(zshape)>0
    paths=[raw/(str(k)+'.f64') for k in cuts]
    for path in paths:
        assert path.stat().st_size==np.prod(zshape)*8
    def get(i):
        if i:discard(paths[i-1])
        return np.memmap(paths[i],mode='r',dtype=np.float64,shape=zshape)
    grade(stem,dt,label,ref,cuts,get,manifest,a.out)
    discard(paths[-1])

def rawscan(a):
    dt=a.dt
    cfg=json.loads(a.frozen.read_text())
    fit,lawsha=fit_laws(a.laws,dt)
    assert digest(HERE/'hybrid.py')==cfg['solver_sha256']
    assert digest(HERE/'independent.py')==cfg['independent_sha256']
    policy=next(iter(cfg['policies'].values()))
    if a.ablate is not None:policy=policy[:5]+[a.ablate]
    cuts=a.keep
    assert len(cuts)==len(set(cuts)) and all(k in range(14) for k in cuts)
    batches={bank:signal(a,dt,bank) for bank in a.banks}
    cs=[]
    banks={}
    for bank,(cases,ms) in batches.items():
        end=round(ms/dt)
        sl=slice(len(cs),len(cs)+len(cases))
        stem=f'{a.name}_{bank}_{dt}'
        folder=a.work/stem
        folder.mkdir(exist_ok=True,parents=True)
        banks[bank]=dict(end=end,sl=sl,stem=stem,folder=folder)
        cs.extend(cases)
    length=max(m['end'] for m in banks.values())
    n=len(cs)*len(cuts)
    keep=np.repeat(np.asarray(cuts,np.int32),len(cs))
    pol=np.tile(policy,(n,1))
    block=round((6. if a.fast else 5.)/dt)
    assert all(m['end']%block==0 for m in banks.values())
    print('begin',a.name,list(banks),dt,n,policy,cuts,flush=True)
    start=time.monotonic()
    with model_v1.profile(),ExitStack() as stack:
        net,gr=setup('ref',cs*len(cuts),dt,length*dt)
        print('built',round(time.monotonic()-start,3),flush=True)
        kernel,port=attach(a.root,a.bin,fit,gr,keep,pol)
        net.prepare_run(dt=dt*u.ms)
        fields=kernel.reset(gr)
        if a.fast:
            from optimized import reuse_oldest,scan as run_steps
            fields.update(reuse_oldest(kernel))
        else:
            run_steps=bs.transform.scan
        ca=kernel.ca
        def readout():
            return jnp.concatenate([gr.V.value.to_decimal(u.mV)[:,PROBE],ca.value.to_decimal(u.mM)[:,1:5]],axis=-1)
        def write(snapshot,at,flush):
            for label,m in banks.items():
                if at>m['end']:continue
                split=snapshot.reshape(len(snapshot),len(cuts),len(cs),len(ALL))
                for j,f in enumerate(m['files']):
                    part=np.ascontiguousarray(split[:,j,m['sl']])
                    if f.write(memoryview(part).cast('B'))!=part.nbytes:raise IOError('short block')
                    if flush or at==m['end']:
                        os.fdatasync(f.fileno())
                        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        for label,m in banks.items():
            m['files']=[stack.enter_context(open(m['folder']/(str(k)+'.f64'),'wb',buffering=0)) for k in cuts]
        write(np.asarray(readout())[None],0,False)
        @bs.transform.jit
        def scan(ts):
            def advance(c,t):
                bad,err,extrema=c
                gr._set_current_time(t*u.ms)
                net.update()
                v=gr.V.value.to_decimal(u.mV)
                x=kernel.x.value
                tail=x[410:].reshape(30,-1)
                pf_bad=~jnp.isfinite(tail).all(axis=0)
                invalid=(~jnp.isfinite(x[:410]).all(axis=0))|(~jnp.isfinite(v).all(axis=1))
                invalid|=jnp.any(pf_bad[kernel.rev].reshape(50,n),axis=0)|(~jnp.isfinite(port.history.value).all(axis=1))
                # Independent Nav states exclude algebraic I6. The absolute complement
                # reports |I6|, not a probability-conservation error.
                values=jnp.stack([-jnp.min(tail[:14]),-jnp.min(tail[14:]),jnp.max(tail[14:]),
                    jnp.max(jnp.abs(jnp.sum(tail[18:30],axis=0)-1.)),-jnp.min(tail[12])])
                return (bad|invalid,jnp.maximum(err,jnp.abs(port.axial.value)),jnp.maximum(values,extrema)),readout()
            initial=(jnp.zeros(n,bool),jnp.zeros(n,jnp.float64),jnp.full((5,),-jnp.inf,jnp.float64))
            c,v=run_steps(advance,initial,ts)
            return c,v,port.usage.value
        print('ready',round(time.monotonic()-start,3),flush=True)
        bad=np.zeros(n,bool)
        err=np.zeros(n)
        peaks=np.full(5,-np.inf)
        elapsed=[]
        for t in range(0,length,block):
            grid=jnp.asarray((np.arange(block)+t)*dt,jnp.float64)
            t0=time.monotonic()
            (b,e,state),v,uses=jax.block_until_ready(scan(grid))
            elapsed.append(time.monotonic()-t0)
            end=t+block
            bad|=np.asarray(b)
            err=np.maximum(err,np.asarray(e))
            peaks=np.maximum(peaks,np.asarray(state))
            write(np.asarray(v),end,True)
            if t==0 or end%round(50/dt)==0 or end==length:
                print('through',end*dt,'seconds',round(elapsed[-1],3),'bad',int(bad.sum()),
                      'axial',float(err.max()),'skip',np.asarray(uses).mean()/end,'bounds',peaks.tolist(),flush=True)
            for label,m in banks.items():
                if end!=m['end']:continue
                for f in m['files']:f.close()
                def group(x):return np.asarray(x).reshape(len(cuts),len(cs))[:,m['sl']]
                invalid=group(bad)|~np.isfinite(group(err))|(group(err)>1e-6)
                print('bank complete',label,invalid.sum(),flush=True)
                d=dict(bank=label,dt=dt,cuts=cuts,policy=policy,mode=a.ablate,
                     shape=[end+1,m['sl'].stop-m['sl'].start,len(ALL)],inputs=sha(json.dumps(cs[m['sl']],sort_keys=True).encode()),
                     batch_size=n,combined=list(banks),steps=end,device=jax.devices()[0].device_kind,
                     frozen=digest(a.frozen),criteria=digest(HERE/'stream.py'),fits=lawsha,kernel=fields,
                     invalid={str(k):values.tolist() for k,values in zip(cuts,invalid)},
                     max_boundary_pA=float(np.nanmax(group(err))),mean_skip=float(group(uses).mean()/end),
                     skip_count=group(uses).tolist(),elapsed=elapsed.copy(),
                     global_batch_max_negative_concentration=float(peaks[0]),global_batch_max_negative_gate=float(peaks[1]),
                     global_batch_max_gate=float(peaks[2]),global_batch_max_abs_derived_I6=float(peaks[3]),
                     global_batch_min_calcium=float(-peaks[4]))
                (m['folder']/'scan.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
        assert abs(float(gr.current_time.to_decimal(u.ms))-length*dt)<1e-6
        return [m['folder']/'scan.json' for m in banks.values()]

def main(a):
    a.out.mkdir(exist_ok=True,parents=True)
    if a.score_only:
        manifests=[a.work/f'{a.name}_{b}_{a.dt}/scan.json' for b in a.banks]
    else:
        configure()
        st._solve_dhs_voltage_system=thin
        manifests=rawscan(a)
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
    for f in manifests:
        score(a,json.loads(f.read_text()))
        print('done',f,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','bin','laws','ref','independent','frozen','work','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--dt',type=float,required=True)
    p.add_argument('--name',default='stress')
    p.add_argument('--banks',nargs='+',required=True)
    p.add_argument('--keep',type=int,nargs='+',default=list(range(14)))
    p.add_argument('--score-only',action='store_true')
    p.add_argument('--fast',action='store_true')
    p.add_argument('--transient',action='store_true',help='Save only scores, events, state checks and trajectory digests')
    p.add_argument('--ablate',type=int,choices=[0,2,3])
    args=p.parse_args()
    if args.fast and args.name=='stress':p.error('Select a unique --name for the fast comparison.')
    if args.transient:
        import tempfile
        if args.score_only:p.error('Transient scans must generate their own data')
        args.work.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=args.work,prefix='check-') as temp:
            args.work=Path(temp)
            main(args)
    else:main(args)
