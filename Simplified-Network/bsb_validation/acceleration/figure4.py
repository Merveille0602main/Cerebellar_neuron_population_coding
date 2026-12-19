"""Supplementary paired 2 s synchrony windows using the full-v2 solver.

Use only after a matched parent has passed the short numerical prelude.
Run the enhanced condition from time zero. For the standard and disabled
conditions require their own verified and fully initialized 5200 ms state.
Do not alter or overwrite a primary run's files or checkpoint headers.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import launch
from launch import simulate,network
from network import u
from protocol import SEED,MF,GOC,GRC,STEPS,DT,WARM,ids_for,probe_members
import fig4_protocol as experiment
import junction,record,snapshot,low_memory,sparse_kinetics
import brainstate as bs
import braincell,jax,jax.numpy as jnp


def bind(net,ids):
    target=experiment.schedule()
    previous=network.plan
    def paired(seed,stimulated,members,*,archived_rest):
        if seed!=SEED or archived_rest or not stimulated:raise ValueError('Changed protocol')
        np.testing.assert_array_equal(members,ids_for(MF))
        return target
    try:
        network.plan=paired
        mf,initial,info=network.load_input(net,ids,SEED,True)
    finally:
        network.plan=previous
    return dict(**info,mf_ticks={str(k):v.tolist() for k,v in mf.items()},
                direct_ticks={str(k):v.tolist() for k,v in initial.items()})


def run(args):
    start=time.monotonic()
    bs.environ.set(precision=64)
    dev,=jax.devices()
    if dev.platform!='gpu' or not dev.device_kind.endswith('RTX 5090'):raise ValueError('One 5090 required')
    sparse_kinetics.install(extended=True)
    low_memory.install()
    out=args.out
    out.mkdir(exist_ok=args.resume,parents=True)
    variant=args.condition
    arm,g=experiment.ARMS4[variant]
    assert arm==args.arm and variant==out.name
    root=args.parent
    test=json.loads((root/'control/prelude_check.json').read_text())
    if not test['short_prelude_check']:raise ValueError('Unvalidated parent')
    version=simulate.version()
    if test['candidate_version']!=version:raise ValueError('Unmatched integrator')
    src=hashlib.sha256(Path(__file__).read_bytes()+Path(experiment.__file__).read_bytes()).hexdigest()
    ident=experiment.identity(variant,version,src)
    key=dict(arm=arm,dt_ms=DT,bits=64,chunk_ms=10,solver='extended',hashes=version,
             jax=jax.__version__,braincell=braincell.__version__,device=dev.device_kind)
    if g:junction.CONDUCTANCE_NS=g
    net,ids,model=simulate.make(arm)
    model=json.loads(json.dumps(model))
    if (model['gap'] or {}).get('conductance_nS_per_contact',0.)!=g:raise RuntimeError('Gap current')
    program=record.recording(net,DT,400,probe_members())
    simulate.save_array(out/'members.npz',ids)
    inputs=bind(net,ids)
    if inputs['mf_hash']!=ident['input_digest'] or inputs['init_hash']!=ident['direct_digest']:
        raise ValueError('Input mismatch')
    simulate.save_json(out/'input.json',inputs)
    report=dict(phase='integrating',identity=ident,model=model,done_ms=0,digests={},jobs=[],
                times_s={},loaded_warm=False,device=dev.device_kind)
    saved=out/'recent.zip'
    handles={}
    def states():
        if not handles:handles.update(snapshot.labeled(net,program,0))
        return handles
    if args.resume or variant!='increased':
        jax.block_until_ready(program(0))
        states()
        if args.resume:
            report=snapshot.restore(saved,states(),ident)
            if report['identity']!=ident or report['model']!=model:raise ValueError('Invalid restart')
            for k,h in report['digests'].items():
                if digest(out/f'block_{int(k):05d}.npz')!=h:raise ValueError('Stored recording changed')
        else:
            base=root/arm
            parent=json.loads((base/'summary.json').read_text())
            if parent['model']!=model or snapshot.signature(parent)!=key:raise ValueError('Different parent')
            if not parent['sessions']['warm']['complete']:raise ValueError('No verified warm state')
            before=snapshot.restore(base/'warm.zip',states(),key)
            if before['label']!='warm' or before['part']['done_ms']!=WARM:raise ValueError('Wrong state time')
            report.update(done_ms=WARM,loaded_warm=True,source_warm_condition=arm)
        # State restoration may restore the old event device buffers.
        if bind(net,ids)!=inputs:raise RuntimeError('Changed input after restore')
    prev=report.get('elapsed_s',0.)
    report['jobs'].append(os.environ['SLURM_JOB_ID'])
    report['phase']='integrating'
    def log():
        report['elapsed_s']=prev+time.monotonic()-start
        report['peak_GiB']=max(report.get('peak_GiB',0.),(dev.memory_stats() or {}).get('peak_bytes_in_use',0)/2**30)
        simulate.save_json(out/'summary.json',report)
    end=int(os.environ.get('SLURM_JOB_END_TIME','0'))
    log()
    for a in range(report['done_ms'],experiment.STOP,100):
        now=time.monotonic()
        block={k:[] for k in ['go_at','go_ix','go_mask','go_mV']}
        for t in range(a,a+100,10):
            ca,recs=program(jnp.int32(t*STEPS))
            for pop,values in zip((GRC,GOC),recs,strict=True):
                bad=np.asarray(values[2])
                if np.any(bad):raise ValueError('Nonfinite voltages')
                if pop==GOC and a>=WARM:
                    flags,v=map(np.asarray,values[:2])
                    simulate.fields(block,pop,flags,t*STEPS)
                    block['go_mV'].append(v.astype(np.float32))
                reached=float(net.populations[pop].cell.current_time.to_decimal(u.ms))
                if abs(reached-t-10.)>1.e-5:raise RuntimeError('Clock mismatch')
        if a>=WARM:
            path=out/f'block_{a:05d}.npz'
            simulate.save_array(path,dict(a=a,b=a+100,**{k:np.concatenate(v) for k,v in block.items()}))
            report['digests'][str(a)]=digest(path)
        seconds=time.monotonic()-now
        report['done_ms']=a+100
        report['times_s'][str(a)]=seconds
        log()
        print(variant,a+100,round(seconds,2),flush=True)
        if a+100<experiment.STOP:
            pause=end and end-time.time()<max(180.,1.6*seconds+90.)
            if pause or (a+100)%1000==0:snapshot.dump(saved,states(),ident,report)
            if pause:
                report['phase']='paused'
                log()
                return
    if len(report['digests'])!=28:raise ValueError('Incomplete trace')
    report['phase']='complete'
    log()


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--condition',choices=list(experiment.ARMS4),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--gates',action='store_true')
    a=p.parse_args()
    a.arm=experiment.ARMS4[a.condition][0]
    a.kinetics='compact'
    a.profile='baseline'
    a.reference=None
    simulate.run=run
    if a.gates:
        import launch_hh
        launch_hh.run(a)
    else:launch.run(a)
