"""One full-v2 condition on one isolated RTX 5090, with shared stimulus seeds."""
from __future__ import annotations
import argparse, json, os, time
from hashlib import sha256
from pathlib import Path

import numpy as np
from protocol import (ARMS, SPEC, SIM, GRC,GOC,MF,GL,DT,STEPS,WARM,BG,STIM,END,
                      SENSORY_END,SEEDS,SEED,ids_for,probe_members,plan,REST_INIT,REST_END)
from network import make,load_input,ROOT
import brainstate as bs
import brainunit as u
import braincell
import jax
import jax.numpy as jnp
from run_forward import _input_digest,_runtime_digest
import record
import sparse_kinetics
import snapshot


def save_json(file,data):
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(file)


def save_array(file,data):
    temp=file.with_suffix('.partial')
    with temp.open('wb') as z:
        np.savez_compressed(z,**data)
    temp.replace(file)


def version():
    files=[*Path(__file__).resolve().parent.glob('*.py'), SIM/'junction.py',SIM/'run_forward.py',
           ROOT/'Cerebellar_Temporal_Binding/binned_source.py',
           *(ROOT/'src/cerebellar_reproduction').glob('*.py'),
           *(SIM/'assets/braincell').rglob('*.py'), *(SIM/'assets/braincell').rglob('*.asc'),
           *(SIM/'assets/braincell').rglob('*.txt')]
    return {'runtime':_runtime_digest(ROOT/'vendor/braincell'),
            'spec':_input_digest(SPEC,SIM/'data/morphologies.hdf5'),
            'source':sha256(b''.join(sha256(f.read_bytes()).digest() for f in sorted(files))).hexdigest()}


def make_tables(out,net,ids,seed,stimulated):
    p,d,info=load_input(net,ids,seed,stimulated,archived_rest=not stimulated)
    info.update(mf_ticks={str(i):a.tolist() for i,a in p.items()},
                direct_ticks={str(i):a.tolist() for i,a in d.items()})
    save_json(out/'input.json',info)
    return info['mf_hash']


def fields(data,pop,spikes,offset):
    tick,idx=np.nonzero(spikes)
    prefix='gr' if pop==GRC else 'go'
    # An event becomes visible after the transition ending at tick+1.
    data[prefix+'_at'].append((tick+1+offset).astype(np.int32))
    data[prefix+'_ix'].append(idx.astype(np.int32))
    data[prefix+'_mask'].append(spikes[tick,idx])
    return int(np.count_nonzero(spikes[tick,idx]&2))


def run(args):
    wall=time.perf_counter()
    bs.environ.set(precision=args.bits)
    devices=jax.devices()
    if len(devices)!=1 or devices[0].platform!='gpu' or not devices[0].device_kind.endswith('RTX 5090'):
        raise RuntimeError(f'Need one desktop 5090, got {devices}')
    dev=devices[0]
    if args.solver in ('sparse','extended'):
        sparse_kinetics.install(extended=args.solver=='extended')
        if args.solver=='extended':
            import low_memory
            low_memory.install()
    if 100%args.chunk or 500%args.chunk:
        raise ValueError('chunk length in ms must divide 100')
    for s in SEEDS:
        plan(s,True)
    plan(SEED,False,archived_rest=True)
    job=args.out
    job.mkdir(parents=True,exist_ok=args.resume)
    prev=json.loads((job/'summary.json').read_text()) if args.resume else None
    if prev and prev['phase']=='complete':raise ValueError('Already complete')
    probes=probe_members()
    rep={'arm':args.arm,'seed_list':list(SEEDS),'dt_ms':DT,'bits':args.bits,'chunk_ms':args.chunk,
         'solver':args.solver,'jax':jax.__version__,'braincell':braincell.__version__,
         'device':dev.device_kind,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
         'job':os.environ.get('SLURM_JOB_ID'),'hashes':version(),'phase':'building',
         'sessions':{},'event_bits_mV':{'1':0,'2':-20,'4':-10,'8':10,'16':'mismatch_0'},
         'time_convention':'right edge, in 0.025 ms ticks',
         'prelude':'transient MF and one dendritic GoC AMPA_PF at 200 ms (rest) or 5200 ms (burst)',
         'background_ms':{'rest':[4000,8000],'burst':[5500,6500]}}
    rep['prior_jobs']=[]
    previous_elapsed=0.
    previous_peak=0.
    ident=snapshot.signature(rep)
    if prev:
        if snapshot.signature(prev)!=ident:raise RuntimeError('Run identity changed')
        rep['prior_jobs']=prev.get('prior_jobs',[])+[prev['job']]
        previous_elapsed=prev['elapsed_s']
        previous_peak=prev['allocator_peak_GiB']
        rep['sessions']=prev['sessions']
    def log():
        rep['elapsed_s']=time.perf_counter()-wall+previous_elapsed
        rep['allocator_peak_GiB']=max(previous_peak,(dev.memory_stats() or {}).get('peak_bytes_in_use',0)/2**30)
        save_json(job/'summary.json',rep)
    log()
    net,ids,meta=make(args.arm)
    if prev and 'model' in prev and prev['model']!=json.loads(json.dumps(meta)):
        raise RuntimeError('Different network from previous stage')
    rep['model']=meta
    rep['build_s']=time.perf_counter()-wall
    save_array(job/'members.npz',dict(**ids,probes=probes))
    print('Built',args.arm,meta['neurons'],meta['n_cv'],meta['receptor_rows'],flush=True)
    rep['phase']='preparing'
    log()
    n=args.chunk*STEPS
    scan=record.recording(net,DT,n,probes)
    rep['prepare_s']=time.perf_counter()-wall-rep['build_s']
    rep['phase']='compiling'
    log()

    stages=[0]
    handles={}
    def state_handles():
        if not handles:
            handles.update(snapshot.labeled(net,scan,0))
        return handles
    if prev:
        # Recreate the traced state layout. The entire transition is discarded
        # by a checkpoint load. For a failure before the first checkpoint,
        # start again in a new job directory.
        if not any((job/f).is_file() for f in ('quiet.zip','warm.zip','recent.zip')):
            raise ValueError('No checkpoint to resume. Use a fresh output directory.')
        jax.block_until_ready(scan(0))
        state_handles()
    until=int(os.environ.get('SLURM_JOB_END_TIME','0'))
    def integrate(label,start,stop,seed=None,stim=False):
        root=job/label
        root.mkdir(exist_ok=args.resume)
        if rep['sessions'].get(label,{}).get('complete'):
            if label in ('quiet','warm'):
                data=snapshot.restore(job/(label+'.zip'),state_handles(),ident)
                if data['label']!=label or data['part']['done_ms']!=stop:raise ValueError('Wrong branch state')
            return
        part={'from':start,'to':stop,'done_ms':start,'seed':seed,'stimulated':stim,
              'spikes_m20':[0,0],'mismatch_0':[0,0],'times_s':[]}
        rep['phase']=label
        cc=np.zeros((len(ids[GRC]),4),float)
        totals=0
        recent=job/'recent.zip'
        warm_file=job/(label+'.zip')
        if prev and label in ('quiet','warm') and warm_file.is_file():
            # Covers a service interruption after the atomic rename and
            # before the completion bit reached summary.json.
            recent=warm_file
        if prev and recent.is_file() and snapshot.peek(recent)['label']==label:
            data=snapshot.restore(recent,state_handles(),ident,cc)
            part=data['part']
            totals=data['totals']
            if part['from']!=start or part['to']!=stop or seed!=part['seed'] or stim!=part['stimulated']:
                raise ValueError('Unexpected protocol on resume')
            print('resumed',label,part['done_ms'],flush=True)
        rep['sessions'][label]=part
        if seed is not None:
            part['mf_hash']=make_tables(root,net,ids,seed,stim)
        log()
        for a in range(part['done_ms'],stop,100):
            b=min(a+100,stop)
            data={f'{key}_{k}':[] for key in ('gr','go') for k in ('at','ix','mask','mV')}
            at=time.perf_counter()
            trace_every=STEPS if label in ('quiet','warm') else 1
            for t in range(a,b,args.chunk):
                now=time.perf_counter()
                ca,records=scan(jnp.int32(t*STEPS))
                ca=np.asarray(ca)
                if not np.isfinite(ca).all():
                    raise FloatingPointError(f'Invalid calcium {label} {t}')
                if stim and t>=STIM:
                    cc+=ca
                    totals+=n
                for ix,(pop,key) in enumerate(((GRC,'gr'),(GOC,'go'))):
                    mask,v,bad=map(np.asarray,records[ix])
                    if np.any(bad) or not np.isfinite(v).all():
                        raise FloatingPointError(f'Invalid voltage {pop} {label} {t}')
                    if mask.shape!=(n,len(ids[pop])):
                        raise ValueError('Missing somatic readout')
                    part['mismatch_0'][ix]+=int(np.count_nonzero(mask&16))
                    part['spikes_m20'][ix]+=fields(data,pop,mask,t*STEPS)
                    data[key+'_mV'].append(v[trace_every-1::trace_every].astype(np.float32))
                for pop in (GRC,GOC):
                    ms=float(net.populations[pop].cell.current_time.to_decimal(u.ms))
                    if abs(ms-(t+args.chunk))>1.e-5:
                        raise RuntimeError(f'Drift of simulation time {ms} vs {t+args.chunk}')
                if a==start and t-start<3*args.chunk:
                    sec=time.perf_counter()-now
                    part.setdefault('first_chunks_s',[]).append(sec)
                    log()
                    print(f'{label} {t+args.chunk}ms chunk {sec:.3f}s, peak {rep["allocator_peak_GiB"]:.2f} GiB',flush=True)
            out={k:np.concatenate(v) for k,v in data.items()}
            out.update(a=a,b=b,every=trace_every)
            save_array(root/f'block_{a:05d}.npz',out)
            part['done_ms']=b
            part['times_s'].append(time.perf_counter()-at)
            log()
            print(label,b,'ms',round(part['times_s'][-1],2),'s',part['spikes_m20'],flush=True)
            stages[0]+=b-a
            pause=(args.stage_ms and stages[0]>=args.stage_ms) or (
                until>0 and until-time.time()<max(180,1.6*part['times_s'][-1]+90))
            # Preserve the initialization separately for the ten paired trials.
            # An interrupted rolling snapshot never overwrites that baseline.
            finished_warm=(label in ('quiet','warm') and b==stop)
            if args.snapshots and (pause or finished_warm or (b<stop and (b-start)%1000==0)):
                file=warm_file if finished_warm else recent
                info={'label':label,'part':part,'totals':totals}
                try:
                    size=snapshot.dump(file,state_handles(),ident,info,cc)
                except Exception as error:
                    if prev or pause:raise
                    rep['snapshot_error']=repr(error)
                    print('snapshot inactive',repr(error),flush=True)
                    args.snapshots=False
                else:
                    print('checkpoint',label,b,size,flush=True)
                    if pause:
                        rep['phase']='paused'
                        log()
                        raise SystemExit(0)
        if stim:
            if totals!=(stop-STIM)*STEPS:
                raise RuntimeError('Incorrect calcium interval')
            save_array(root/'calcium.npz',dict(mean_uM=cc*(1000./totals),steps=totals))
        part['complete']=True
        log()

    # The published oscillations and sensory archives use different
    # preconditioning. Split at 200 ms before either schedule can fire.
    integrate('quiet',0,REST_INIT)
    if args.arm in ('control','no_gap'):
        restart,rep['quiet_states']=record.checkpoint(net,scan,REST_INIT*STEPS)
        integrate('rest',REST_INIT,REST_END,SEED)
        restart()
        del restart
    integrate('warm',REST_INIT,WARM)
    restore,rep['checkpoint_states']=record.checkpoint(net,scan,WARM*STEPS)
    log()
    for seed in SEEDS[:args.trials]:
        restore()
        integrate('burst_'+str(seed),WARM,SENSORY_END,seed,True)
    rep['phase']='complete'
    log()
    print('Complete',rep['elapsed_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--arm',choices=list(ARMS),required=True)
    p.add_argument('--bits',choices=[32,64],type=int,default=64)
    p.add_argument('--solver',choices=['sparse','extended','native'],default='extended')
    p.add_argument('--chunk',type=int,default=10)
    p.add_argument('--trials',type=int,default=10,choices=range(11))
    p.add_argument('--snapshots',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stage-ms',type=int,default=0,help='Pause after N simulated ms at the next block')
    run(p.parse_args())
