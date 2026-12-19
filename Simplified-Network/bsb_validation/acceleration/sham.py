"""Run one prespecified paired counterfactual after the original trial.

Read the matched model's own 5200 ms state. Replay to the pre-stimulus
boundary and demand identical event masks, times, indices and probe samples.
Only save the no-burst block when this comparability check succeeds.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import launch
from launch import simulate,network
from network import u
from protocol import SEED,GRC,GOC,STEPS,DT,STIM,WARM,probe_members,token
import counterfactual
import braincell,brainstate as bs
import record,snapshot,sparse_kinetics,low_memory
import jax,jax.numpy as jnp


def run(args):
    start=time.monotonic()
    bs.environ.set(precision=64)
    dev,=jax.devices()
    if dev.platform!='gpu' or not dev.device_kind.endswith('RTX 5090'):raise RuntimeError('Need a 5090')
    parent=args.parent/args.arm
    trial=parent/f'burst_{SEED}'
    base=json.loads((parent/'summary.json').read_text())
    if not base['sessions'][trial.name]['complete']:raise RuntimeError('No primary reference trial')
    if not json.loads((parent/'prelude_check.json').read_text())['short_prelude_check']:
        raise RuntimeError('Missing numerical gate')
    identity=dict(arm=args.arm,dt_ms=DT,bits=64,chunk_ms=10,solver='extended',hashes=simulate.version(),
            jax=jax.__version__,braincell=braincell.__version__,device=dev.device_kind)
    if snapshot.signature(base)!=identity:raise ValueError('Must use exact same integrator')
    sparse_kinetics.install(extended=True)
    low_memory.install()
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    net,ids,meta=simulate.make(args.arm)
    if json.loads(json.dumps(meta))!=base['model']:raise ValueError('Changed network')
    scan=record.recording(net,DT,400,probe_members())
    jax.block_until_ready(scan(0))
    states=snapshot.labeled(net,scan,0)
    before=snapshot.restore(parent/'warm.zip',states,identity)
    if before['label']!='warm' or before['part']['done_ms']!=WARM:raise ValueError('Wrong time origin')
    original,other=counterfactual.schedules(SEED)
    previous=network.plan
    def schedule(seed,stim,members,*,archived_rest):
        if seed!=SEED or archived_rest or not stim:raise ValueError('Unexpected schedule')
        if set(members)!=set(other):raise ValueError('MF labels')
        return other
    try:
        network.plan=schedule
        p,d,input_info=network.load_input(net,ids,SEED,True)
    finally:
        network.plan=previous
    positive=json.loads((trial/'input.json').read_text())
    if positive['mf_ticks']!={str(k):t.tolist() for k,t in original.items()}:raise ValueError('Original input')
    if positive['direct_ticks']!={str(k):t.tolist() for k,t in d.items()}:raise ValueError('Initial stimulus')
    report=dict(arm=args.arm,hashes=identity['hashes'],seed=SEED,phase='integrating',
                job=os.environ['SLURM_JOB_ID'],device=dev.device_kind,
                source=hashlib.sha256(Path(__file__).read_bytes()+Path(counterfactual.__file__).read_bytes()).hexdigest(),
                stim_digest=token(original),sham_digest=token(p),init_digest=input_info['init_hash'],
                changed_mf_events=counterfactual.assert_inputs(original,p),verified_blocks=[])
    for left in range(WARM,STIM+100,100):
        fields={f'{tag}_{k}':[] for tag in ('gr','go') for k in ('at','ix','mask','mV')}
        for t in range(left,left+100,10):
            ca,recs=scan(jnp.int32(t*STEPS))
            if not np.isfinite(np.asarray(ca)).all():raise FloatingPointError('Calcium')
            for pop,tag,values in zip((GRC,GOC),('gr','go'),recs,strict=True):
                masks,v,bad=map(np.asarray,values)
                if bad.any() or not np.isfinite(v).all():raise FloatingPointError(pop)
                simulate.fields(fields,pop,masks,t*STEPS)
                fields[tag+'_mV'].append(v.astype(np.float32))
                if abs(float(net.populations[pop].cell.current_time.to_decimal(u.ms))-t-10.)>1.e-5:
                    raise ValueError('Clock mismatch')
        block={k:np.concatenate(v) for k,v in fields.items()}
        filename=f'block_{left:05d}.npz'
        if left<STIM:
            with np.load(trial/filename) as record0:
                for k,v in block.items():np.testing.assert_array_equal(record0[k],v,err_msg=f'{filename}/{k}')
            report['verified_blocks'].append(left)
        else:
            if report['verified_blocks']!=list(range(WARM,STIM,100)):raise ValueError('Incomplete prelude')
            report['all_prefix_identical']=True
            simulate.save_array(out/filename,dict(**block,a=left,b=left+100,every=1))
            report['sham_sha256']=hashlib.sha256((out/filename).read_bytes()).hexdigest()
            report['phase']='complete'
        report['elapsed_s']=time.monotonic()-start
        simulate.save_json(out/'summary.json',report)
        print('paired no-burst',left+100,report['elapsed_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=['control','no_grc_gaba'],required=True)
    a=p.parse_args()
    a.profile='baseline'
    a.kinetics='compact'
    a.reference=None
    simulate.run=run
    import launch_hh
    launch_hh.run(a)
