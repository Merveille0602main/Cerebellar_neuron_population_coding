"""Open-loop, per-ID replay in the fifteen published GrCs with voltage traces.

The MF input and GoC soma spikes are external records. An extra 1 ms after a
GoC spike is an approximation of terminal timing. No fitted initial conditions
or output-dependent search. Keep the network experiments separate.
"""
from pathlib import Path
import argparse,time,json,hashlib
import network
from network import bc,u,layer,LocsetMask,BinnedEventSequence
import numpy as np
import brainstate as bs
import jax
from braincell.filter import branch_in
import sparse_kinetics,low_memory,record,dbbs_candidate
from protocol import (MF,GOC,GRC,SIM,SPEC,DT,STEPS,STIM,BURST_IDS,BURST_MS,INIT_IDS,
                      ids_for,pairs,anatomy)
from streams import read_author,write_result,summary
from sensory import verify_author_stimulus

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
FILE='results_sensory_burst_16172284097089670601430045'
MODES=('base_merged','base_split','dbbs_merged','dbbs_split')
END=6200
SHIFT=1.


def inputs(ev,rec,ids):
    maps={}
    for key in ('glomerulus_to_granule','golgi_to_granule'):
        with np.load(SPEC/'connectivity'/(key+'.npz')) as d:
            a=d['cell_pairs']
            b=d['compartment_pairs']
            maps[key]={int(i):(a[a[:,1]==i,0],b[a[:,1]==i,1]) for i in ids}
    parent={int(g):int(m) for m,g in pairs('mossy_to_glomerulus')}
    ix={p:{int(i):a for i,a in zip(ids_for(p),ev[p].tracks(),strict=True)} for p in (MF,GOC)}
    table={}
    def add(name,i,values):
        v=np.asarray(values)
        t=np.floor(np.sort(v[(v>=0)&(v<END)])*STEPS+.5).astype(int)
        if np.any(np.diff(t)<=0):raise ValueError('Event collision')
        table[(name,int(i))]=t
    sites=[]
    for i in ids:
        g,branch=maps['glomerulus_to_granule'][int(i)]
        mf=np.array([parent[int(j)] for j in g])
        if len(np.unique(mf))!=4 or len(branch)!=4:raise ValueError('Not four different MFs')
        for m in mf:
            bg=ix[MF][m]
            if m in INIT_IDS:bg=np.r_[bg,rec['initial_mf_'+str(m)]]
            add('base',m,bg)
            add('combined',m,np.r_[bg,BURST_MS] if m in BURST_IDS else bg)
            if m in BURST_IDS:add('burst',m,BURST_MS)
        go,post=maps['golgi_to_granule'][int(i)]
        for j in go:add('go',j,ix[GOC][j]+SHIFT)
        sites.append((mf,branch,go,post))
    return sites,table


def setup(ev,rec,tonic):
    ids=rec[GRC+'_ids']
    n=len(ids)
    assert n==15
    sites,table=inputs(ev,rec,ids)
    index={k:i for i,k in enumerate(table)}
    dev=BinnedEventSequence.from_times([v*DT*u.ms for v in table.values()],dt_ms=DT,duration_ms=END)
    cells,morph=layer._make_cells(SIM/'assets/braincell',{GRC:range(n*len(MODES)),GOC:[0]},32.,-65.,fold_pf=True)
    gr=cells[GRC]
    mapping=layer._folded_mapping(SIM/'data/morphologies.hdf5',morph[GRC])
    if tonic:
        mask=branch_in('name',tuple('dendrite_'+str(i) for i in range(4)))
        gr.paint(mask,bc.mech.Channel('IL',name='dendritic_tonic_GABA',
            g_max=.00019*(u.siemens/u.cm**2),E=-70.*u.mV))
    net=bc.Network()
    net.add_population('replay',dev)
    net.add_population(GRC,gr)
    pending=[]
    for k,mode in enumerate(MODES):
        split=mode.endswith('split')
        dbbs=mode.startswith('dbbs')
        types=('DBBS2GrCAMPA','DBBS2GrCNMDA') if dbbs else ('GrCAMPA2020','GrCNMDA2020')
        for kind,mechs in [('exc',types),('inh',('GrCGABA2020',))]:
            indices=[]
            locations=[]
            pre=[]
            pop=[]
            for j,(mf,b,go,p) in enumerate(sites):
                target=k*n+j
                if kind=='inh':
                    endings=p
                    events=[('go',i) for i in go]
                else:
                    endings=b
                    events=[('combined',i) for i in mf]
                    if split:
                        active=np.isin(mf,BURST_IDS)
                        endings=np.r_[b,b[active]]
                        events=[('base',i) for i in mf]+[('burst',i) for i in mf[active]]
                if not len(events):continue
                indices.append(target)
                locations.append(LocsetMask.from_columns(*layer._locations(mapping,endings)))
                pop.extend([target]*len(events))
                pre.extend([index[x] for x in events])
            for mech in mechs:
                name=mode+'_'+mech
                gr[np.asarray(indices)].place(locations,bc.mech.Synapse(mech,name=name,temperature_celsius=32.))
                pending.append((name,np.asarray(pre),pop))
    for name,pre,pop in pending:
        target=gr.synapses[name]
        np.testing.assert_array_equal(target.population_index,pop)
        link=net.connect('arrive_'+name,source=dev[pre],synapse=target,delay=0.*u.ms)
        np.testing.assert_array_equal(link.source_index,pre)
    return net,table,sites


def stats(actual,ref,ids,drive):
    def spiketime(v):
        # v starts at exactly t=5000 ms. No invented left-edge sample.
        t,i=np.nonzero((v[:-1]<-20.)&(v[1:]>=-20.))
        t=5000.+(t+1)*DT
        response=(t>STIM)&(t<STIM+40.)
        count=np.bincount(i[response],minlength=len(ids))
        first=np.full(len(ids),np.inf)
        np.minimum.at(first,i[response],t[response]-STIM)
        base=np.bincount(i[(t>5500.)&(t<STIM)],minlength=len(ids))
        return count,first,base
    a,ta,ba=spiketime(actual)
    b,tb,bb=spiketime(ref)
    both=np.isfinite(ta)&np.isfinite(tb)
    diff=actual-ref
    pre=diff[500*STEPS:1000*STEPS]
    stim=diff[1000*STEPS:1040*STEPS]
    return dict(counts=a,archived_counts=b,cells_exact=int(np.sum(a==b)),
                mae_spikes_40ms=float(np.mean(abs(a-b))),mean_signed_spikes=float(np.mean(a-b)),
                active=int((a>0).sum()),active_archive=int((b>0).sum()),
                latency_abs_error_ms=summary(abs(ta[both]-tb[both])),
                latency_difference_ms=summary(ta[both]-tb[both]),
                prestim_spikes=ba,prestim_archive=bb,
                prestim_voltage_mae_mV=float(np.mean(abs(pre))),prestim_voltage_bias_mV=float(np.mean(pre)),
                response_voltage_mae_mV=float(np.mean(abs(stim))),
                mean_count_by_drive={str(d):summary(a[drive==d]) for d in range(1,5)})


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def identity(report,meta,voltage):
    modules=['grc_replay','dbbs_candidate','record','network','snapshot','sparse_kinetics',
             'low_memory','protocol']
    sources={k:digest(HERE/(k+'.py')) for k in modules}
    for key in ('paper_synapses','granular_layer'):
        sources[key]=digest(SIM.parent/'src/cerebellar_reproduction'/(key+'.py'))
    sources['binned_source']=digest(SIM.parent/'Cerebellar_Temporal_Binding/binned_source.py')
    plain=json.dumps(report,default=lambda v:np.asarray(v).tolist(),sort_keys=True,allow_nan=False)
    return dict(plan_sha256=hashlib.sha256(plain.encode()).hexdigest(),events=meta['output_sha256'],
                raw_voltage=digest(voltage),sources=sources,braincell=bc.__version__,jax=jax.__version__)


def run(name,tonic,folder,checkpoint=False,stop=END):
    wall=time.perf_counter()
    folder.mkdir(exist_ok=True,parents=True)
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    ev,meta=read_author(REF/(name+'.npz'))
    if not meta['whole_hash_verified']:raise ValueError('Need verified recording')
    verify_author_stimulus(ev,meta)
    rec=dict(np.load(REF/'waveforms'/(name+'_volt.npz')))
    ids=rec[GRC+'_ids']
    drive=anatomy()[1][np.searchsorted(ids_for(GRC),ids)]
    net,table,sites=setup(ev,rec,tonic)
    arm='tonic_on' if tonic else 'tonic_off'
    p=folder/arm
    report=dict(name=name,tonic=tonic,device=jax.devices()[0].device_kind,bits=64,step_ms=DT,
                nominal_delay_after_goc_soma_ms=SHIFT,ids=ids,drive=drive,
                sites_by_cell=[[m,b,g,q] for m,b,g,q in sites],
                alignment='From zero. Replay all presynaptic events from the archive, including initial_mf.',
                events_by_source={k+'_'+str(i):v for (k,i),v in table.items()},conditions={})
    print('ready',arm,report['device'],len(table),time.perf_counter()-wall,flush=True)
    scan=record.recording(net,DT,STEPS*100,np.arange(len(ids)*len(MODES)))
    print('prepared',time.perf_counter()-wall,flush=True)
    traces=[]
    early=[]
    if stop not in range(100,END+1,100) or (stop!=END and not checkpoint):
        raise ValueError('Partial run requires checkpoints at whole blocks')
    first=0
    previous=0.
    def collect(ms,v):
        if ms<200:
            early.append(v[STEPS-1::STEPS])
            if ms==100:
                ref=rec[GRC+'_quiet_mV']
                diff=np.concatenate(early)-ref[:,None,:]
                report['quiet_1_to_20ms_mae_mV']=dict(zip(MODES,np.abs(diff[:20]).mean((0,2))))
                report['quiet_1_to_200ms_mae_mV']=dict(zip(MODES,np.abs(diff).mean((0,2))))
                write_result(folder/(arm+'_first.json'),report)
        if ms==4900:traces.append(v[-1:])
        if ms>=5000:traces.append(v)
    if checkpoint:
        import snapshot
        trial=folder/('states_'+arm)
        trial.mkdir(exist_ok=True)
        last=trial/'recent.zip'
        ident=identity(report,meta,REF/'waveforms'/(name+'_volt.npz'))
        states=None
        payload={}
        if last.is_file():
            jax.block_until_ready(scan(0))
            states=snapshot.labeled(net,scan,0)
            log=snapshot.restore(last,states,ident)
            first=log['through_ms']
            previous=log['elapsed_s']
            payload=log['voltage']
            if first>stop or first%100:raise ValueError('Invalid time')
            for ms in range(0,first,100):
                if 200<=ms<4900:continue
                f=trial/f'{ms}.npy'
                if digest(f)!=payload[str(ms)]:raise ValueError('Changed somatic trace')
                collect(ms,np.load(f,allow_pickle=False))
            print('restored',arm,first,'ms',flush=True)
        report['run_identity']=ident
    for ms in range(first,stop,100):
        ca,((code,v,bad),)=jax.block_until_ready(scan(ms*STEPS))
        if np.any(np.asarray(bad)) or not np.isfinite(np.asarray(ca)).all():raise ValueError('Nonfinite')
        v=np.asarray(v).reshape(len(v),len(MODES),len(ids))
        collect(ms,v)
        if checkpoint:
            if ms<200 or ms>=4900:
                f=trial/f'{ms}.npy'
                tmp=trial/f'{ms}.partial'
                with tmp.open('wb') as handle:np.save(handle,v,allow_pickle=False)
                tmp.replace(f)
                payload[str(ms)]=digest(f)
            if states is None:states=snapshot.labeled(net,scan,0)
            now=float(net.populations[GRC].cell.current_time.to_decimal(u.ms))
            if abs(now-ms-100)>1.e-5:raise RuntimeError('Time mismatch')
            progress=dict(through_ms=ms+100,elapsed_s=previous+time.perf_counter()-wall,voltage=payload)
            snapshot.dump(last,states,ident,progress)
        print(arm,ms+100,round(previous+time.perf_counter()-wall,2),flush=True)
    if stop<END:return
    traces=np.concatenate(traces)
    ref=rec['grc_recording_mV']
    assert traces.shape==(len(ref),len(MODES),len(ids))
    for j,mode in enumerate(MODES):
        report['conditions'][mode]=stats(traces[:,j],ref,ids,drive)
    report['elapsed_s']=previous+time.perf_counter()-wall
    np.savez_compressed(p.with_suffix('.npz'),grc_mV=traces.astype(np.float32),
        first_mV=np.concatenate(early),ids=ids,drive=drive,modes=np.array(MODES))
    write_result(p.with_suffix('.json'),report)
    print('done',arm,report['elapsed_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tonic',action='store_true')
    p.add_argument('--file',default=FILE)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',action='store_true')
    p.add_argument('--stop-ms',type=int,default=END)
    a=p.parse_args()
    run(a.file,a.tonic,a.out,a.checkpoint,a.stop_ms)
