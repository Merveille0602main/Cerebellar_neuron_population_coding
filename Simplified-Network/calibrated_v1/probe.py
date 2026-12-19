"""Closed-loop preflight. Use the same GoC current/communication code as the paired jobs."""
from pathlib import Path
import argparse,time,json
import network,brainstate as bs
import numpy as np
import jax
import record, sparse_kinetics, low_memory, equal_inputs, snapshot
from protocol import DT, GRC,GOC,STEPS
import model_v1, intrinsic_v1
from go_trace import compare


def probe(args):
    bs.environ.set(precision=64)
    intrinsic_v1.install(sparse_pool=not args.dense)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    if args.cuda:
        import cable
        cable.install()
    if not args.dense:equal_inputs.instrument()
    started=time.monotonic()
    with model_v1.profile(lag=not args.simultaneous,goc_gaba=args.gaba,
                          goc_gaba_readout_steps=args.offset) as (make,load):
        if args.mini:
            import live_motif
            layer=network.layer
            old=layer._pilot_populations
            layer._pilot_populations=live_motif.pilot(old)
            try:net,ids,meta=make('no_gap',mini=True,init=False)
            finally:layer._pilot_populations=old
            live_motif.install(net,ids)
            if not args.simultaneous:model_v1.attach_gap(net,'live_gap')
            load(net,ids,318,True,mini=True)
            if not args.dense:
                import painted,painted_hh
                painted.instrument()
                painted_hh.instrument()
            n=len(ids[GOC])
        else:
            import brain_go
            net,meta=brain_go.make(not args.no_gap)
            n=70
            if not args.no_gap and not args.simultaneous:model_v1.attach_gap(net)
        print('Built',n,'GoCs',net.connections.n_rows,flush=True)
        scan=record.recording(net,DT,200,np.array([0]))
        vs=[np.full((1,n),-65.)]
        for t in range(0,args.ms,5):
            ca,out=jax.block_until_ready(scan(t*STEPS))
            flags,v,bad=map(np.asarray,out[1])
            if np.any(bad) or np.any(out[0][2]) or not np.isfinite(ca).all():raise ValueError('Nonfinite state')
            if not args.mini and np.any(out[0][0]):raise ValueError('Unexpected GrC event')
            if t==0:print('Checkpoint fields',len(snapshot.labeled(net,scan,0)),flush=True)
            vs.append(v)
            if not t or (t+5)%50==0:print(t+5,time.monotonic()-started,flush=True)
        v=np.concatenate(vs).T
        data=dict(config=vars(args).copy(),device=jax.devices()[0].device_kind,wall_s=time.monotonic()-started)
        data['config']={k:str(x) if isinstance(x,Path) else x for k,x in data['config'].items()}
        if not args.mini:
            with np.load(args.ref) as f:
                ref=f['no_gap' if args.no_gap else 'control'][:,:1+args.ms*STEPS]
            data.update(compare(v,ref))
        from streams import write_result
        write_result(args.out.with_suffix('.json'),data)
        np.savez_compressed(args.out.with_suffix('.npz'),v=v)
        print({k:data[k] for k in data if k not in ('first_self','first_author','windows')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ref',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ms',type=int,choices=(10,35,90,200),default=200)
    p.add_argument('--offset',type=int,choices=(0,1),default=0)
    p.add_argument('--gaba',choices=('original','mod_default','explicit'),default='mod_default')
    for flag in ('dense','mini','no-gap','simultaneous','cuda'):p.add_argument('--'+flag,action='store_true')
    probe(p.parse_args())
