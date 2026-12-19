"""Replay all ten verified input realizations with the same 15-cell setup.

The shared state is allowed only if every afferent has the identical complete
prefix at the actual integration grid and the same route and ID ordering.
The first realization is also run from zero by grc_replay.py. The branched
version must reproduce every saved sample before the other nine proceed.
"""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import grc_replay as base
from grc_replay import (REF,FILE,GRC,DT,STEPS,END,SHIFT,MODES,ids_for,anatomy,bs,jax,u,
                         read_author,write_result,verify_author_stimulus,record)
from protocol import WARM
import snapshot


def arrays(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,default=lambda y:np.asarray(y).tolist())


def load(label):
    ev,meta=read_author(REF/(label+'.npz'))
    if not meta['whole_hash_verified'] or meta['zenodo']!=7235051:
        raise ValueError('Unverified file')
    verify_author_stimulus(ev,meta)
    with np.load(REF/'waveforms'/(label+'_volt.npz')) as z:rec=dict(z)
    return ev,meta,rec


def setting(name,tonic,ids,drive,sites,table):
    return dict(name=name,tonic=tonic,device=jax.devices()[0].device_kind,bits=64,step_ms=DT,
                nominal_delay_after_goc_soma_ms=SHIFT,ids=ids,drive=drive,
                sites_by_cell=[[m,b,g,q] for m,b,g,q in sites],
                alignment='From zero. Replay all presynaptic events from the archive, including initial_mf.',
                events_by_source={k+'_'+str(i):v for (k,i),v in table.items()},conditions={})


def prefix(table):
    return {str(k):v[v<WARM*STEPS] for k,v in table.items()}


def inputs(name,ids,sites,table):
    ev,meta,rec=load(name)
    np.testing.assert_array_equal(rec[GRC+'_ids'],ids)
    rows,times=base.inputs(ev,rec,ids)
    if arrays(rows)!=arrays(sites) or list(times)!=list(table):raise ValueError('Routes changed')
    if arrays(prefix(times))!=arrays(prefix(table)):raise ValueError('Afferent history changed')
    return rec,meta,times


def cohort():
    names=[p.stem for p in sorted(REF.glob('results_sensory_burst_*.npz'))]
    if len(names)!=10 or names[0]!=FILE:raise ValueError('Need ten verified trials')
    ev,meta,rec=load(FILE)
    ids=rec[GRC+'_ids']
    sites,table=base.inputs(ev,rec,ids)
    hashes=set()
    for name in names:
        data,info,t=inputs(name,ids,sites,table)
        hashes.add(info['output_sha256'])
        print(name,sum(map(len,prefix(t).values())),sum(map(len,t.values())),flush=True)
    if len(hashes)!=10:raise ValueError('Duplicate trial')
    return names


def simulate(args):
    names=cohort()
    if args.check:return
    bs.environ.set(precision=64)
    base.sparse_kinetics.install(extended=True)
    base.low_memory.install()
    ev,meta,rec=load(FILE)
    ids=rec[GRC+'_ids']
    drive=anatomy()[1][np.searchsorted(ids_for(GRC),ids)]
    net,original,sites=base.setup(ev,rec,args.tonic)
    condition='tonic_on' if args.tonic else 'tonic_off'
    init=setting(FILE,args.tonic,ids,drive,sites,original)
    key=base.identity(init,meta,REF/'waveforms'/(FILE+'_volt.npz'))
    first=json.loads((args.original/(condition+'.json')).read_text())
    if first['run_identity']!=key:raise ValueError('Different original program')
    scan=record.recording(net,DT,STEPS*100,np.arange(len(ids)*len(MODES)))
    jax.block_until_ready(scan(0))
    states=snapshot.labeled(net,scan,0)
    folder=args.warm/('states_'+condition)
    checkpoint=folder/'recent.zip'
    manifest=snapshot.peek(checkpoint)
    if manifest['through_ms']!=WARM:raise ValueError('Expected exactly 5200 ms')
    saved={}
    for ms in (0,100,4900,5000,5100):
        path=folder/f'{ms}.npy'
        if base.digest(path)!=manifest['voltage'][str(ms)]:raise ValueError('Corrupt trace')
        saved[ms]=np.load(path,allow_pickle=False)
    early=np.concatenate([saved[ms][STEPS-1::STEPS] for ms in (0,100)])
    shared_hash=hashlib.sha256(arrays(prefix(original)).encode()).hexdigest()
    gate=False
    for ix,name in enumerate(names):
        start=time.monotonic()
        rec,info,table=inputs(name,ids,sites,original)
        current=setting(name,args.tonic,ids,drive,sites,table)
        current['run_identity']=base.identity(current,info,REF/'waveforms'/(name+'_volt.npz'))
        current['replay_branch']={'start_ms':WARM,'shared_input_sha256':shared_hash,
            'checkpoint_sha256':base.digest(checkpoint),'source_sha256':base.digest(__file__),
            'index':ix,'reference_file':name,'trial0_duplicate':ix==0}
        if ix and not gate:raise ValueError('Unverified initial state')
        dest=args.out/str(ix)
        dest.mkdir(parents=True,exist_ok=True)
        p=dest/condition
        if ix and p.with_suffix('.json').is_file():
            prev=json.loads(p.with_suffix('.json').read_text())
            if (prev['run_identity']!=current['run_identity'] or
                prev['replay_branch']!=current['replay_branch'] or
                prev['trace_sha256']!=base.digest(p.with_suffix('.npz'))):
                raise ValueError('Inconsistent existing record')
            continue
        progress=snapshot.restore(checkpoint,states,key)
        if progress!=manifest:raise ValueError('Changed checkpoint')
        device=net.populations['replay'].model
        device.set_times([v*DT*u.ms for v in table.values()])
        rows=np.asarray(device._rows.value)
        counts=np.asarray(device._counts.value)[0]
        for k,t in zip(rows,table.values(),strict=True):
            actual=np.flatnonzero(counts[k])
            np.testing.assert_array_equal(np.repeat(actual,counts[k,actual]),t)
        current['alignment']='Replay from proven identical 5200 ms state. Each input prefix verified.'
        diff=early-rec[GRC+'_quiet_mV'][:,None,:]
        for stop in (20,200):
            current[f'quiet_1_to_{stop}ms_mae_mV']=dict(zip(MODES,np.abs(diff[:stop]).mean((0,2))))
        blocks=[saved[4900][-1:],saved[5000],saved[5100]]
        for ms in range(WARM,END,100):
            ca,((code,v,bad),)=jax.block_until_ready(scan(ms*STEPS))
            if np.any(np.asarray(bad)) or not np.isfinite(np.asarray(ca)).all():raise ValueError('Nonfinite')
            if abs(float(net.populations[GRC].cell.current_time.to_decimal(u.ms))-ms-100)>1.e-5:
                raise ValueError('Timing mismatch')
            blocks.append(np.asarray(v).reshape(len(v),len(MODES),len(ids)))
        traces=np.concatenate(blocks)
        ref=rec['grc_recording_mV']
        if traces.shape!=(len(ref),4,15) or not np.isfinite(traces).all():raise ValueError('Trace')
        for j,mode in enumerate(MODES):
            current['conditions'][mode]=base.stats(traces[:,j],ref,ids,drive)
        raw=dict(grc_mV=traces.astype(np.float32),first_mV=early,ids=ids,drive=drive,modes=np.array(MODES))
        if ix==0:
            with np.load(args.original/(condition+'.npz')) as f:
                if set(f.files)!=set(raw):raise ValueError('Missing original readout')
                for k,v in raw.items():np.testing.assert_array_equal(v,f[k])
            if arrays(current['conditions'])!=arrays(first['conditions']):raise ValueError('Different scores')
            gate=True
            print('Original and restart identical',condition,flush=True)
        tmp=p.with_suffix('.npz.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,**raw)
        tmp.replace(p.with_suffix('.npz'))
        current['trace_sha256']=base.digest(p.with_suffix('.npz'))
        current['elapsed_s']=time.monotonic()-start
        write_result(p.with_suffix('.json'),current)
        print('trial',ix,condition,round(current['elapsed_s'],2),
              [r['cells_exact'] for r in current['conditions'].values()],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tonic',action='store_true')
    a.add_argument('--check',action='store_true')
    for k in ('warm','original','out'):a.add_argument('--'+k,type=Path)
    args=a.parse_args()
    if not args.check and not all([args.warm,args.original,args.out]):a.error('Need warm, original, out')
    simulate(args)
