"""Replay paper analyses against original archives and full-v2, never pooled."""
from pathlib import Path
import argparse,json
import numpy as np
from streams import read_author,read_model,write_result,summary,rates
from protocol import MF,GRC,GOC,SEEDS,ARMS,BG,STIM,SIM,STEPS,REST_BG,REST_END
from rhythm import rest_suite,synchrony,uniform_control,coincidence,graph
from sensory import sensory_suite,verify_author_stimulus
HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
REPORT=HERE/'results'


def save(folder,name,values,series):
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/(name+'.npz'),**series)
    write_result(folder/(name+'.json'),values)
    print(name,'saved',list(values),flush=True)


def reference_sync(folder,records):
    for file,tag in [('results_gapx2.5_go','increased'),('results_gap_knockout_go','disabled')]:
        events,meta=read_author(records/(file+'.npz'))
        e=events[GOC]
        t=e.tracks()
        crop=[a[((a>5500)&(a<6000))|(a>6500)] for a in t]
        if max((max(x,default=0) for x in crop))>8000.01:
            raise ValueError('Incorrect assumed duration')
        results={'source':meta['file'],'spikes_in_record':len(e.ms),
                 'spikes_used':sum(map(len,crop)),'verified_whole_file':meta['whole_hash_verified']}
        cfg=next(iter(meta['config']['simulations'].values()))
        results['sensory_MF_ids']=cfg['devices']['mossy_fiber_sensory_burst']['targets']
        data={}
        for title,tracks in [('observed',crop),('uniform',uniform_control(crop,2000,706))]:
            results[title],x=synchrony(tracks)
            data.update({title+'_'+k:v for k,v in x.items()})
        # The public script enumerates HDF5 values rather than indexing by
        # cell_id in this panel. Both archived groups have order flag 0 and
        # names 0, 1, 10, ... . This sensitivity case deliberately reproduces
        # that mismatch. Never use the reordering in anatomical conclusions.
        lex=sorted(range(len(crop)),key=str)
        permuted=[crop[i] for i in lex]
        _,near,_,_,_=graph()
        results['lexical_order_sensitivity'],extra=coincidence(permuted,near)
        data['lex_coincidence']=extra['coincidence']
        results['unfiltered_spatial_sensitivity'],_=coincidence(crop,~np.eye(len(crop),dtype=bool))
        print(tag,results['observed']['coincidence5'],flush=True)
        save(folder,'fig4_'+tag,results,data)


def reference_rest(folder,records):
    for suffix,tag in [('', 'control'),('_noGap','no_gap')]:
        ev,meta=read_author(records/f'oscillations_4Hz{suffix}.npz')
        cfg=next(iter(meta['config']['simulations'].values()))
        dev=cfg['devices']
        bg=dev['background']['parameters']
        if (not meta['whole_hash_verified'] or bg['interval']!=250 or bg['start']!=4000 or
            ('gap_goc' in cfg['connection_models'])!=(tag=='control') or
            dev['initial']['parameters']['start']!=200 or
            cfg['duration']!=8000 or cfg['resolution']!=.025 or dev['mossy_fiber_sensory_burst']['targets']):
            raise ValueError('Archive protocol mismatch')
        v,x=rest_suite(ev,4000)
        v.update(source=meta['file'],verified_whole_file=meta['whole_hash_verified'])
        print(tag,v['rate'],v['oscillations'][GOC]['author_smooth_max_3_30'],flush=True)
        save(folder,'rest_'+tag,v,x)


def reference_burst(folder,records,mi=True):
    files=sorted(records.glob('results_sensory_burst_*.npz'))
    if len(files)!=10:
        raise ValueError('Need all ten archived realizations')
    trials=[]
    filenames=[]
    for file in files:
        ev,meta=read_author(file)
        if not meta['whole_hash_verified'] or meta['zenodo']!=7235051:
            raise ValueError('Unverified sensory data')
        trials.append(verify_author_stimulus(ev,meta))
        filenames.append(meta['file'])
    if len(set(filenames))!=10: raise ValueError('Repeated files')
    v,x=sensory_suite(trials,compute_mi=mi)
    v.update(source_files=filenames,verified_whole_files=True)
    print('BSB 10',v['activated_grc_40ms'],v.get('NMI'),flush=True)
    save(folder,'burst_control',v,x)


def model_rest(root,folder,arms=('control','no_gap')):
    hashes=[]
    for arm in arms:
        r=json.loads((root/arm/'summary.json').read_text())
        part=r['sessions'].get('rest',{})
        if r['arm']!=arm or not part.get('complete') or part.get('seed')!=SEEDS[0]:
            raise ValueError('Wrong or incomplete rest session '+arm)
        hashes.append((part['mf_hash'],r['hashes']))
    if any(k!=hashes[0] for k in hashes):raise ValueError('Non-matched trials')
    for arm in arms:
        armroot=root/arm
        r=json.loads((armroot/'summary.json').read_text())
        ev=read_model(armroot/'rest',verify_trace=True)
        v,x=rest_suite(ev,REST_BG)
        v.update(arm=arm,threshold_mV=-20,job=r['job'],hashes=r['hashes'])
        v['threshold_sensitivity']={str(t):rates(read_model(armroot/'rest',t),REST_BG,REST_END)
                                    for t in (-10,0,10)}
        print(arm,v['rate'],v['oscillations'][GOC]['author_smooth_max_3_30'],flush=True)
        save(folder,'rest_'+arm,v,x)


def model_burst(root,folder,mi=True,limit=len(SEEDS),single=None):
    if not 1<=limit<=len(SEEDS):raise ValueError('Invalid trial count')
    if single is not None and single not in ARMS:raise ValueError('Unknown arm')
    arms=(single,) if single else tuple(ARMS)
    seeds=SEEDS[:limit]
    paired=[]
    for arm in arms:
        r=json.loads((root/arm/'summary.json').read_text())
        if r['arm']!=arm or tuple(r['seed_list'])!=SEEDS:raise ValueError('Incorrect assignment')
        if limit==len(SEEDS) and r['phase']!='complete':raise RuntimeError('One or more sessions incomplete')
        schedule=[]
        for s in seeds:
            part=r['sessions'].get(f'burst_{s}',{})
            if not part.get('complete') or part.get('seed')!=s:raise ValueError(f'Incomplete {arm} seed {s}')
            schedule.append(part['mf_hash'])
        paired.append((r['hashes'],schedule))
    if any(p!=paired[0] for p in paired):
        raise ValueError('Input or source mismatch across arms')
    for arm in arms:
        armroot=root/arm
        r=json.loads((armroot/'summary.json').read_text())
        trials=[]
        calcium=[]
        for seed in seeds:
            path=armroot/f'burst_{seed}'
            ev=read_model(path,verify_trace=True)
            trials.append(ev)
            with np.load(path/'calcium.npz') as ca:
                if int(ca['steps'])!=500*STEPS:raise ValueError('Wrong Ca interval')
                calcium.append(ca['mean_uM'])
        v,x=sensory_suite(trials,np.stack(calcium),compute_mi=mi)
        v.update(arm=arm,threshold_mV=-20,job=r['job'],hashes=r['hashes'])
        v.update(seeds=list(seeds),interim=limit!=len(SEEDS) or single is not None,
                 paired_comparison=single is None)
        if arm in ('control','no_gap'):
            background=read_model(armroot/'rest')
            # The quiet periods intentionally differ, so only MF timestamps,
            # not neural states, are expected to repeat across protocols.
            a=trials[0][MF].window(BG,STIM)
            b=background[MF].window(REST_BG,REST_BG+500)
            np.testing.assert_array_equal(a.ix,b.ix)
            np.testing.assert_allclose(a.ms-BG,b.ms-REST_BG,rtol=0,atol=1.e-9)
            v['paired_mf_prestimulus_events']=len(a.ix)
        print(arm,v['activated_grc_40ms'],v.get('NMI'),flush=True)
        save(folder,'burst_'+arm,v,x)
    if single is None:
        from paired import paired_report
        paired_report(folder,seeds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['paper_sync','paper_rest','paper_burst','model_rest','model_burst'])
    p.add_argument('--records',type=Path,default=REF)
    p.add_argument('--job-root',type=Path)
    p.add_argument('--report',type=Path,default=REPORT)
    p.add_argument('--skip-mi',action='store_true')
    p.add_argument('--prefix',type=int,choices=range(1,len(SEEDS)+1),default=len(SEEDS))
    p.add_argument('--rest-arm',choices=['control','no_gap'])
    p.add_argument('--burst-arm',choices=list(ARMS),help='Separate interim readout, no cross-arm statistics')
    a=p.parse_args()
    if a.step!='model_burst' and a.prefix!=len(SEEDS):p.error('--prefix applies to model_burst only')
    if a.step!='model_rest' and a.rest_arm:p.error('--rest-arm applies to model_rest only')
    if a.step!='model_burst' and a.burst_arm:p.error('--burst-arm applies to model_burst only')
    if a.step.startswith('model_') and not a.job_root:p.error('Need --job-root')
    if a.step=='paper_sync':
        reference_sync(a.report/'archive',a.records)
    elif a.step=='paper_rest':
        reference_rest(a.report/'archive',a.records)
    elif a.step=='paper_burst':
        reference_burst(a.report/'archive',a.records,not a.skip_mi)
    elif a.step=='model_rest':
        if a.rest_arm:model_rest(a.job_root,a.report/'interim'/'rest',(a.rest_arm,))
        else:model_rest(a.job_root,a.report/'full-v2')
    elif a.step=='model_burst':
        folder=a.report/'full-v2' if a.prefix==len(SEEDS) else a.report/'interim'/f'prefix-{a.prefix}'
        if a.burst_arm:
            folder=a.report/'interim'/f'{a.burst_arm}-{a.prefix}'
        model_burst(a.job_root,folder,not a.skip_mi,limit=a.prefix,single=a.burst_arm)
