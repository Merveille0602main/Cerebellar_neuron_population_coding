"""Independent readout of paired full-v2 simulations and the BSB archive.

Use the WSL environment and path in RUN.md. Stage flags allow unambiguous
partial reads. The final pass requires all members and recomputes everything.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from protocol import (ARMS, DT, GOC, GRC, MF, REST_BG, REST_END, SEED, SEEDS, SIM,
                      STEPS, STIM, anatomy)
from streams import read_author, write_result, N
from paired_report import events, validate, meta
from paired_study import bootstrap
from rhythm import graph, rest_suite
from excess_sync import measures
from sensory import sensory_suite, verify_author_stimulus, goc_summary
from baseline_windows import group
from rest_supplement import compare_quiet

HERE = Path(__file__).resolve().parent
DATA = SIM/'runs/paired-verification-1218'
OUT = HERE/'results/paired'
AUTH = SIM/'evidence/bsb_reference/events'
ROOT = {'baseline':DATA/'bsb-2006764','calibrated':DATA/'calibrated-v1-1218a'}
SUPP = DATA/'rest-v1-1218a'
VERSIONS = ('bsb', *ROOT)
LONG = ('control','no_gap')
SENSORY_FILES = {'no_grc_gaba':'sensory_burst_gabazine',
                 'no_goc_inhibition':'sensory_burst_gabazine_nogap'}
CODES = {GRC:'gr',GOC:'go',MF:'mf'}
CONTRAST = {'electrical':('control','no_gap'),
            'goc_to_grc':('control','no_grc_gaba'),
            'mutual_given_no_gap':('no_gap','no_goc_inhibition'),
            'both':('control','no_goc_inhibition')}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def csvout(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def schedule_hash(e, start, end):
    e=e.window(start,end)
    # A common clock permits direct checks for shared input realizations.
    x=np.column_stack([e.ix,np.rint((e.ms-start)*STEPS)]).astype('<i8')
    return hashlib.sha256(x[np.lexsort((x[:,0],x[:,1]))].tobytes()).hexdigest()


def split_rates(e):
    v=e.window(REST_BG,REST_END)
    t=v.ms-REST_BG
    m=np.bincount(v.ix+v.n*(t>=2000),minlength=2*v.n).reshape(2,-1)/2
    return dict(stability_r=float(np.corrcoef(m)[0,1]) if np.all(m.std(1)>0) else None,
                both_active=int(np.all(m>0,axis=0).sum()),rate_first=m[0].mean(),rate_last=m[1].mean())


def rest_paths(arm):
    return {v:(root if arm in LONG else SUPP/v)/arm for v,root in ROOT.items()}


def rest_pair(arm):
    paths=rest_paths(arm)
    validate(*paths.values())
    for v,path in paths.items():
        m=meta(path)
        if m['arm']!=arm or not m['sessions']['rest']['complete']:
            raise ValueError('No complete continuous rest '+str(path))
        if (path/'rest/input.json').read_bytes()!=(ROOT['baseline']/'control/rest/input.json').read_bytes():
            raise ValueError('Different resting stimulus')
        if arm not in LONG:
            ctrl=ROOT[v]/arm
            if (m['phase']!='complete' or set(m['sessions'])!={'quiet','rest'} or
                m['hashes']!=meta(ctrl)['hashes'] or m['model']!=meta(ctrl)['model'] or
                m['supplement']['driver']!=sha(HERE/'rest_supplement.py') or
                m['supplement']['seed']!=SEED or m['supplement']['version']!=v):
                raise ValueError('Invalid supplement')
            compare_quiet(ctrl,path)
            if v=='baseline':
                fork=json.loads((path/'fork_origin.json').read_text())
                if (fork['arm']!=arm or not fork['events_exact'] or fork['num_states']!=1189 or
                    fork['source_quiet_job']!=m['prior_jobs'][0] or fork['source_sha256']==fork['replay_sha256']):
                    raise ValueError('Unverified 200 ms fork')
    return paths


def rest_arm(arm,author=False):
    if author:
        paths={'bsb':AUTH/('oscillations_4Hz'+('' if arm=='control' else '_noGap')+'.npz')}
    else:
        paths=rest_pair(arm)
    for v,path in paths.items():
        ev=archive(path) if author else events(path,'rest')
        r,arrays=rest_suite(ev, REST_BG)
        sync,extra=measures(ev[GOC].window(REST_BG,REST_END).tracks(),[(REST_BG,REST_END)])
        for k in (GRC,GOC,MF):
            r['rate'][k].update(split_rates(ev[k]))
        r.update(coincidence=sync,source=path.name if author else v+'/'+arm,
                 mf_ticks=schedule_hash(ev[MF],REST_BG,REST_END),
                 origin='archive' if author else 'main' if arm in LONG else 'supplement')
        if not author:
            m=meta(path)
            r.update(jobs=m['prior_jobs']+[m['job']],source_hashes=m['hashes'],
                     input_sha256=sha(path/'rest/input.json'))
            if (path/'fork_origin.json').is_file():
                r['checkpoint_origin']=json.loads((path/'fork_origin.json').read_text())
        write_result(OUT/f'rest_{v}_{arm}.json',r)
        np.savez_compressed(OUT/f'rest_{v}_{arm}.npz',**arrays,**extra)
        row=rest_row(r,v,arm)
        print('Rest',v,arm,*[round(row[k],5) if row[k] is not None else '-' for k in
            ('gr_Hz','go_Hz','gr_theta_peak','go_theta_peak','gr_theta_ratio','go_theta_ratio',
             'coh_10Hz','near_raw','near_excess')],flush=True)


def rest_row(r,v,arm):
    row=dict(version=v,arm=arm,origin=r['origin'],mf_ticks=r['mf_ticks'])
    for k in (GRC,GOC,MF):
        code=CODES[k]
        a=r['rate'][k]
        o=r['oscillations'][k]
        def peak(key):
            return (o[key] or {}).get('Hz')
        for field,val in dict(Hz=a['mean'],sd=a['SD'],silent=a['silent'],total=a['total'],
                stability=a['stability_r'],theta_peak=peak('author_smooth_theta_local'),
                all_peak=peak('author_smooth_max_3_30'),fixed_peak=peak('fixed_peak_3_30'),
                fixed_theta=peak('fixed_peak_5_10'),theta_ratio=o['fixed_ratio_5_10_over_3_30'],
                shift_p=o['p_theta_max']).items():
            row[code+'_'+field]=val
    c=r['GrC_GoC_coherence']
    row.update(coh_10Hz=c['at_10_Hz'],coh_theta=c['theta_mean'],
               coh_peak=c['theta_max_Hz'],phase_peak_rad=c['phase_at_max_rad'])
    obs=r['observed']
    row.update(weighted_hits=obs['coincidence5']['weighted_numerator'],
               opportunities=obs['coincidence5']['weighted_denominator'],
               unweighted=obs['coincidence5']['mean_fraction'],
               active_pairs=obs['coincidence5']['ordered_pairs'],
               distance_rho=obs['spearman_electrotonic_vs_central_peak'])
    w={int(a):b for a,b in r['coincidence']['width_ms'].items()}
    for label in ('near','direct','indirect'):
        for field,key in [('raw','observed'),('expected','expected'),('excess','excess')]:
            row[label+'_'+field]=w[50][label][key]
        for width in (25,100):
            row[f'{label}_excess_{width}']=w[width][label]['excess']
        z=obs['all_near' if label=='near' else label]
        row[label+'_zero_z']=z['zero_z']
        for side in ('negative','positive'):
            row[label+'_'+side+'_ms'],row[label+'_'+side+'_z']=z[side+'_ms_z'] or (None,None)
    return row


def read_results(pattern):
    return json.loads((OUT/pattern).read_text())


def multitaper(rows):
    # Post-hoc sensitivity only. All 4 s blocks are preserved intact.
    from scipy.signal.windows import dpss
    weights=dpss(1600,2.5,Kmax=4,sym=False,norm=2)
    f=np.fft.rfftfreq(1600,.0025)
    band=(f>=5)&(f<=10)
    total=(f>=3)&(f<=30)
    output=[]
    for row in rows:
        v,a=row['version'],row['arm']
        with np.load(OUT/f'rest_{v}_{a}.npz') as data:
            for p in (MF,GRC,GOC):
                key=CODES[p]
                y=data[p+'_count'].astype(float)
                spectrum=np.mean(abs(np.fft.rfft((y-y.mean())*weights))**2,axis=0)
                output.append(dict(version=v,arm=a,pop=key,author_local_Hz=row[key+'_theta_peak'],
                    blackman_max_Hz=row[key+'_fixed_theta'],dpss_max_Hz=f[band][np.argmax(spectrum[band])],
                    ratio_blackman=row[key+'_theta_ratio'],ratio_dpss=spectrum[band].sum()/spectrum[total].sum()))
    csvout(OUT/'spectrum_sensitivity.csv',output)


def rest_table(arms):
    rows=[]
    for v in VERSIONS:
        for a in (LONG if v=='bsb' else arms):
            rows.append(rest_row(read_results(f'rest_{v}_{a}.json'),v,a))
    if len({r['mf_ticks'] for r in rows if r['version']!='bsb'})!=1:
        raise ValueError('Different background')
    csvout(OUT/'rest.csv',rows)
    multitaper(rows)
    contrasts=[]
    for v in VERSIONS:
        for name,(a,b) in CONTRAST.items():
            use={r['arm']:r for r in rows if r['version']==v}
            if a not in use or b not in use:
                continue
            row=dict(version=v,contrast=name,active=a,removed=b)
            for k in ('gr_Hz','go_Hz','gr_theta_ratio','go_theta_ratio','coh_10Hz',
                      'near_raw','near_expected','near_excess','near_excess_25','near_excess_100',
                      'direct_excess','indirect_excess','distance_rho'):
                row[k]=use[b][k]-use[a][k]
            with np.load(OUT/f'rest_{v}_{a}.npz') as p,np.load(OUT/f'rest_{v}_{b}.npz') as q:
                dx=q['source_contrast_50']-p['source_contrast_50']
                row['matched_source_count']=int(np.isfinite(dx).sum())
                row['matched_source_direct_minus_indirect']=np.nanmean(dx)
            contrasts.append(row)
    csvout(OUT/'rest_contrasts.csv',contrasts)


def archive(path, sensory=False):
    e,m=read_author(path)
    if not m['whole_hash_verified']:
        raise ValueError('No matching HDF5 identity '+str(path))
    return verify_author_stimulus(e,m) if sensory else e


def sensory_inputs(v,a):
    if v=='bsb':
        if a=='no_gap':
            raise ValueError('No matched 10-trial granule archive for gap knockout')
        files=sorted(AUTH.glob('results_sensory_burst_*.npz')) if a=='control' else [AUTH/(SENSORY_FILES[a]+'.npz')]
        trials=[archive(f,True) for f in files]
        if a=='control':
            assert len(trials)==10
            first=archive(AUTH/'sensory_burst_control.npz',True)
            for k in (GRC,GOC,MF):
                for prop in ('ix','ms'):
                    np.testing.assert_array_equal(getattr(first[k],prop),getattr(trials[0][k],prop))
        return trials,None,[f.stem for f in files]
    path=ROOT[v]/a
    m=meta(path)
    if m['phase']!='complete' or m['arm']!=a or m['seed_list']!=list(SEEDS):
        raise ValueError('Incomplete arm '+str(path))
    trials=[]
    ca=[]
    for seed in SEEDS:
        name='burst_'+str(seed)
        if (path/name/'input.json').read_bytes()!=(ROOT['calibrated']/'control'/name/'input.json').read_bytes():
            raise ValueError('Mismatched schedule for '+a)
        trials.append(events(path,name))
        with np.load(path/name/'calcium.npz') as z:
            if int(z['steps'])!=500*STEPS:
                raise ValueError('Missing calcium samples')
            ca.append(z['mean_uM'])
    return trials,np.stack(ca),list(SEEDS)


def response_synchrony(trials,radius=5.):
    """For each source event, ask if the target neuron spikes within the same window.

    Hold neuron IDs, onset and anatomical pairs fixed. The shift predictor
    averages *other* trials as targets. No cross-trial surrogate for singletons.
    """
    _,near,_,_,_=graph()
    ii,jj=np.where(near)
    n=len(trials)
    trains=[t[GOC].window(STIM,STIM+40).tracks() for t in trials]
    size=max(len(x) for row in trains for x in row)
    table=np.full((n,N[GOC],size),np.nan)
    for i,row in enumerate(trains):
        for j,x in enumerate(row):
            table[i,j,:len(x)]=x
    if not size:
        raise ValueError('No spikes for response synchrony')
    pair_matrix=np.zeros((n,n))
    for i in range(n):
        x=table[i,ii,:,None]
        total=np.isfinite(x).sum()
        if not total:
            raise ValueError('Empty source opportunities')
        for j in range(n):
            y=table[j,jj,None,:]
            pair_matrix[i,j]=(abs(x-y)<=radius).any(-1).sum()/total
    return pair_matrix


def trial_metrics(trials,data,bs,version,arm,ids):
    rows=[]
    _,drive,inner=anatomy()
    shift=response_synchrony(trials)
    for i,ev in enumerate(trials):
        pre=ev[GOC].window(STIM-500,STIM).tracks()
        sync,_=measures(pre,[(STIM-500,STIM)])
        w=sync['width_ms'][50]
        row=dict(version=version,arm=arm,trial=ids[i],mf_ticks=schedule_hash(ev[MF],5500,6500),
                 pre_near=w['near']['observed'],pre_expected=w['near']['expected'],
                 pre_excess=w['near']['excess'],pre_direct=w['direct']['excess'],
                 pre_indirect=w['indirect']['excess'],post_near=shift[i,i])
        if len(trials)>1:
            row['post_shift']=np.delete(shift[i],i).mean()
            row['post_excess']=row['post_near']-row['post_shift']
        for k,c in CODES.items():
            e=ev[k]
            for lo,hi,label in [(-500,0,'pre'),(0,20,'early'),(0,40,'burst'),
                    (40,100,'recovery'),(100,200,'mid'),(200,500,'late')]:
                row[c+'_'+label+'_Hz']=len(e.window(STIM+lo,STIM+hi,False).ix)*1000/(e.n*(hi-lo))
            if k==MF:
                continue
            e40=e.window(STIM,STIM+40)
            row[c+'_active']=int((e40.counts()>0).sum())
            row[c+'_spikes']=len(e40.ms)
            row[c+'_recovery_delta_Hz']=row[c+'_recovery_Hz']-row[c+'_pre_Hz']
        for k in ('all','driven','undriven'):
            row['gr_'+k+'_excess']=bs[k]['excess_by_trial'][i]
        row['gr_background']=bs['all']['baseline_by_trial'][i]
        row['gr_last_excess']=row['gr_active']-bs['all']['control_windows_by_trial'][i,-1]
        for d in range(5):
            mask=inner&(drive==d)
            y=data['grc_spikes'][i,mask]
            x=data['grc_latency_20'][i,mask]
            row[f'd{d}_spikes']=y.mean()
            row[f'd{d}_prob40']=np.mean(y>0)
            row[f'd{d}_prob20']=np.isfinite(x).mean()
            row[f'd{d}_lat20_ms']=x[np.isfinite(x)].mean() if np.isfinite(x).any() else None
        z=data['goc_peak_Hz'][i]
        row['go_eligible']=int(np.isfinite(z).sum())
        row['go_peak_mean_Hz']=np.nanmean(z) if row['go_eligible'] else None
        row['go_peak_max_Hz']=np.nanmax(z) if row['go_eligible'] else None
        pause=data['goc_postburst_interval_ms'][i]
        row['go_pause_n']=int(np.isfinite(pause).sum())
        row['go_pause_median_ms']=np.nanmedian(pause) if row['go_pause_n'] else None
        np.testing.assert_equal(row['gr_active'],bs['all']['stimulated_by_trial'][i])
        np.testing.assert_equal(row['go_spikes'],data['goc_spikes'][i].sum())
        rows.append(row)
    return rows,shift


def sensory_arm(v,a):
    trials,calcium,ids=sensory_inputs(v,a)
    report,data=sensory_suite(trials,calcium=calcium,compute_mi=len(trials)==len(SEEDS))
    bg=group([e[GRC] for e in trials])
    rows,shift=trial_metrics(trials,data,bg,v,a,ids)
    report.update(arm=a,version=v,trials=rows,background=bg,post_shift_matrix=shift)
    write_result(OUT/f'burst_{v}_{a}.json',report)
    np.savez_compressed(OUT/f'burst_{v}_{a}.npz',**data)
    print('Sensory',v,a,len(rows),report['activated_grc_40ms']['mean'],
          round(bg['all']['mean_excess']['mean'],2),report.get('NMI'),flush=True)
    return report


def goc_only():
    # Figure 4 has no matched full GrC output for the isolated no-gap example.
    result={}
    for name,stem in [('control','golgi_spike_example_go'),('no_gap','results_gap_knockout_go')]:
        g=archive(AUTH/(stem+'.npz'))[GOC]
        peak,pause,count=goc_summary(g)
        pre=g.window(5500,6000).tracks()
        sy,_=measures(pre,[(5500,6000)])
        intervals=[(5500,6000),(6500,8000)]
        crop=[x[((x>5500)&(x<6000))|((x>6500)&(x<=8000))] for x in g.tracks()]
        fig4,_=measures(crop,intervals)
        result[name]=dict(source=stem,pre_near=sy['width_ms'][50]['near'],
            fig4=fig4['width_ms'][50],go_active=int((count>0).sum()),
            go_spikes=int(count.sum()),go_peak_mean_Hz=np.nanmean(peak),
            go_peak_max_Hz=np.nanmax(peak),go_eligible=int(np.isfinite(peak).sum()),
            go_pause_median_ms=np.nanmedian(pause),go_pause_n=int(np.isfinite(pause).sum()),
            **{key:len(g.window(lo,hi,False).ix)*1000/((hi-lo)*g.n)
               for key,lo,hi in [('go_pre_Hz',5500,6000),('go_burst_Hz',6000,6040),
                                 ('go_recovery_Hz',6040,6100),('go_late_Hz',6200,6500)]})
    write_result(OUT/'fig4_examples.json',result)


def raw_burst_summary(r):
    rows=r['trials']
    out=dict(version=r['version'],arm=r['arm'],repeats=len(rows))
    for k in rows[0]:
        if k in ('version','arm','trial','mf_ticks'):
            continue
        z=[x[k] for x in rows if x[k] is not None]
        out[k]=np.mean(z) if z else None
        if k in ('gr_active','gr_all_excess','go_peak_max_Hz','go_peak_mean_Hz'):
            out[k+'_sd']=np.std(z) if len(z)>1 else None
    out.update({'nmi_'+k:v for k,v in r.get('NMI',{}).items()})
    out.update(go_peak_pooled_Hz=r['goc']['peak_Hz_all_eligible']['mean'],
               go_peak_count=r['goc']['eligible_cell_trials'],
               go_interval_pooled_ms=r['goc']['median_interval_after_burst_ms'],
               go_interval_count=r['goc']['interval_samples'],
               go_spike_max=r['goc']['max_count'],
               gr_four_all_pulses=r['four_claws_five_causal_windows']['success'],
               gr_four_trials=r['four_claws_five_causal_windows']['n'],
               gr_four_under2ms=r['four_claws_first_under2ms'])
    return out


def contrast_row(kind,arm,measure,x,y):
    """Resample entire matched input realizations, preserving all cell correlations."""
    x,y=np.asarray(x,float),np.asarray(y,float)
    diff=y-x
    score=bootstrap(diff)
    lo,hi=score['input_bootstrap_95']
    return dict(comparison=kind,arm_or_contrast=arm,measure=measure,n_inputs=len(x),
                first=x.mean(),second=y.mean(),delta=score['mean_delta'],sd_delta=score['sd_delta'],
                lo95=lo,hi95=hi,positive=int((diff>0).sum()),zero=int((diff==0).sum()),
                negative=int((diff<0).sum()),**{f'd_{s}':d for s,d in zip(SEEDS,diff,strict=True)})


def contrasts(reports):
    # Do not bootstrap the cross-trial shift predictor as if independent.
    skip={'version','trial','arm','mf_ticks','post_shift','post_excess'}
    keys=set(reports['calibrated','control']['trials'][0])-skip
    out=[]
    for k in sorted(keys):
        values={(v,a):np.array([t[k] for t in r['trials']],float)
                for (v,a),r in reports.items() if v!='bsb'}
        if not all(np.isfinite(x).all() for x in values.values()):
            raise ValueError('Undefined trial measure '+k)
        for arm in ARMS:
            out.append(contrast_row('version',arm,k,*[values[v,arm] for v in ROOT]))
        for name,(a,b) in CONTRAST.items():
            for v in ROOT:
                out.append(contrast_row(v,name,k,values[v,a],values[v,b]))
            out.append(contrast_row('interaction',name,k,*[values[v,b]-values[v,a] for v in ROOT]))
    return out


def arm_checks(a,raw,validated):
    if not validated['complete'] or validated['seeds']!=list(SEEDS) or validated['arm']!=a:
        raise ValueError('Incomplete cloud report '+a)
    details={}
    for v in ROOT:
        path=ROOT[v]/a
        m=meta(path)
        if m['hashes']!=validated[v+'_hashes'] or m['phase']!='complete':
            raise ValueError('Changed arm identity '+v+'/'+a)
        for name,h in validated['input_sha256'].items():
            if sha(path/name/'input.json')!=h:
                raise ValueError('Mismatched schedule digest '+name)
        assert len(validated['input_sha256'])==len(SEEDS)+int(a in LONG)
        obs=raw[v,a]
        np.testing.assert_array_equal(obs['activated_grc_40ms']['per_trial'],
            validated[v+'_suite']['sensory']['activated_grc_40ms']['per_trial'])
        for seed,t in zip(SEEDS,obs['trials'],strict=True):
            assert seed==t['trial']
            for pop in (GRC,GOC):
                for stat in ('active','spikes'):
                    assert t[CODES[pop]+'_'+stat]==validated['trials']['burst_'+str(seed)][v][pop][stat]
        if a in LONG:
            local=read_results(f'rest_{v}_{a}.json')
            cloud=validated[v+'_suite']
            for pop in (GRC,GOC):
                np.testing.assert_allclose(local['rate'][pop]['mean'],cloud['rest']['rate'][pop]['mean'],atol=1.e-9)
                np.testing.assert_allclose(local['oscillations'][pop]['fixed_ratio_5_10_over_3_30'],
                    cloud['rest']['oscillations'][pop]['fixed_ratio_5_10_over_3_30'],atol=1.e-9)
            np.testing.assert_allclose(local['coincidence']['width_ms']['50']['near']['excess'],
                cloud['coincidence']['width_ms']['50']['near']['excess'],atol=1.e-9)
        details[v]=dict(jobs=m['prior_jobs']+[m['job']],elapsed_s=m['elapsed_s'],
            input_sha256=validated['input_sha256'],hashes=m['hashes'],
            early=validated['early'][v],warm=validated['warm_200_2300'][int(v=='calibrated')])
        if 'autonomy' in validated:
            details[v]['autonomy']=validated['autonomy'][int(v=='calibrated')]
    return details


def external_control(stats):
    """BSB draws are independent. Only the two current versions share seed indices."""
    rng=np.random.default_rng(12181975)
    idx=rng.integers(0,10,(10000,10))
    other=rng.integers(0,10,(10000,10))
    results=[]
    for measure in ('gr_active','gr_all_excess','gr_pre_Hz','go_pre_Hz','gr_burst_Hz',
                    'go_burst_Hz','go_recovery_Hz','go_peak_max_Hz','d1_prob40','d1_lat20_ms',
                    'pre_excess','gr_recovery_Hz','go_pause_median_ms','gr_spikes','go_spikes'):
        values={v:np.array([x[measure] for x in stats[v,'control']['trials']],float) for v in VERSIONS}
        assert all(x.shape==(10,) and np.isfinite(x).all() for x in values.values())
        ref=values['bsb']
        shared=ref[other].mean(axis=1)
        for v in ROOT:
            sample=values[v]
            delta=sample[idx].mean(axis=1)-shared
            lo,hi=np.percentile(delta,[2.5,97.5])
            results.append(dict(measure=measure,version=v,bsb=ref.mean(),bsb_sd=ref.std(),
                    model=sample.mean(),model_sd=sample.std(),delta=sample.mean()-ref.mean(),lo95=lo,hi95=hi))
    csvout(OUT/'control_vs_bsb.csv',results)


def finalize():
    aggregate=ROOT['calibrated']/'paired_study.json'
    cloud=json.loads(aggregate.read_text())
    assert cloud['paired_complete'] and cloud['seeds']==list(SEEDS)
    provenance=dict(cloud_sha256=sha(aggregate),paired=cloud['per_arm_sha256'],arms={},
                    identity='single connectome, matched inputs in the model only')
    stats={}
    for v in VERSIONS:
        for a in ARMS:
            if v=='bsb' and a=='no_gap':
                continue
            r=read_results(f'burst_{v}_{a}.json')
            if r['arm']!=a or r['version']!=v:
                raise ValueError('Phase/arm mismatch')
            stats[v,a]=r
    pairs=contrasts(stats)
    matched=[]
    for a in ARMS:
        validate(*(r/a for r in ROOT.values()))
        f=ROOT['calibrated']/a/'validated.json'
        if sha(f)!=cloud['per_arm_sha256'][a]:
            raise ValueError('Stale validation file')
        d=json.loads(f.read_text())
        provenance['arms'][a]=arm_checks(a,stats,d)
        for k in (GRC,GOC):
            for stat in ('active','spikes'):
                local,=[r for r in pairs if r['comparison']=='version' and
                        r['arm_or_contrast']==a and r['measure']==CODES[k]+'_'+stat]
                remote=cloud['effects'][a][k]['delta_'+stat]
                np.testing.assert_array_equal([local['d_'+str(s)] for s in SEEDS],remote['by_seed'])
                np.testing.assert_allclose([local['lo95'],local['hi95']],remote['input_bootstrap_95'])
            for s in SEEDS:
                t=d['trials']['burst_'+str(s)]
                both=t[k]['active_both']
                union=t['baseline'][k]['active']+t['calibrated'][k]['active']-both
                matched.append(dict(arm=a,pop=CODES[k],seed=s,both=both,
                    baseline_only=t['baseline'][k]['active']-both,
                    calibrated_only=t['calibrated'][k]['active']-both,
                    jaccard=both/union,mean_latency_delta_ms=t[k]['mean_paired_latency_delta_ms']))
    for (v,a),r in stats.items():
        if v=='bsb':
            continue
        for j,t in enumerate(r['trials']):
            assert t['mf_ticks']==stats['baseline','control']['trials'][j]['mf_ticks']
    common=[t['mf_ticks'] for t in stats['baseline','control']['trials']]
    if len(set(common))!=len(SEEDS):
        raise ValueError('Repeated input')
    provenance['bsb_common_mf_windows']={a:len(set(common)&{t['mf_ticks'] for t in r['trials']})
                                        for (v,a),r in stats.items() if v=='bsb'}
    provenance['archive_extract_sha256']={p.name:sha(p) for p in sorted(AUTH.glob('*.npz'))
        if p.stem.startswith(('oscillations_4Hz','results_sensory_burst')) or p.stem in
        ('sensory_burst_control','golgi_spike_example_go','results_gap_knockout_go',*SENSORY_FILES.values())}
    provenance['supplement_driver_sha256']=sha(HERE/'rest_supplement.py')
    for a in ARMS:
        for v in ROOT:
            r=read_results(f'rest_{v}_{a}.json')
            assert r['source_hashes']==provenance['arms'][a][v]['hashes']
            provenance['arms'][a][v]['rest_jobs']=r['jobs']
            if 'checkpoint_origin' in r:
                provenance['arms'][a][v]['rest_fork']=r['checkpoint_origin']
    cells=[]
    window=[]
    regressions=[]
    for (v,a),r in stats.items():
        for k,z in r['grc_by_active_dendrites'].items():
            cells.append(dict(version=v,arm=a,claws=k,cells=z['cells'],cell_trials=z['cell_trials'],
                spikes=z['spikes']['mean'],sd_spikes=z['spikes']['SD'],p40=z['active_fraction']['mean'],
                responders20=z['latency_ms_20']['n'],p20=z['latency_ms_20']['n']/z['cell_trials'],
                latency20_ms=z['latency_ms_20']['mean'],latency40_ms=z['latency_ms_40']['mean'],
                mean_ca_uM=z.get('mean_ca_uM',{}).get('mean')))
        for pop,epochs in r['window_Hz'].items():
            for time,z in epochs.items():
                window.append(dict(version=v,arm=a,pop=CODES[pop],epoch_ms=time,**z))
        for k,fit in r['regression'].items():
            regressions.append(dict(version=v,arm=a,pop=k,R2=fit['R2'],cells=fit['n'],
                       intercept=fit['intercept'],**fit['coefficients']))
    csvout(OUT/'effects.csv',pairs)
    external_control(stats)
    csvout(OUT/'paired_cells.csv',matched)
    csvout(OUT/'sensory.csv',[raw_burst_summary(r) for r in stats.values()])
    csvout(OUT/'trials.csv',[t for r in stats.values() for t in r['trials']])
    csvout(OUT/'dendrites.csv',cells)
    csvout(OUT/'windows.csv',window)
    csvout(OUT/'regression.csv',regressions)
    write_result(OUT/'validation.json',provenance)
    write_result(OUT/'paired_study.json',cloud)
    print('Verified 40 sensory pairs, four resting pairs and archive metrics.',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rest',choices=ARMS,nargs='+')
    parser.add_argument('--burst',choices=ARMS,nargs='+')
    parser.add_argument('--archive',action='store_true')
    parser.add_argument('--complete',action='store_true',help='Recompute and validate all inputs from scratch')
    args=parser.parse_args()
    if args.complete or args.archive:
        goc_only()
        for a in LONG:
            rest_arm(a,True)
        for a in ('control',*SENSORY_FILES):
            sensory_arm('bsb',a)
    for a in (ARMS if args.complete else args.rest or []):
        rest_arm(a)
    for a in (ARMS if args.complete else args.burst or []):
        for v in ROOT:
            sensory_arm(v,a)
    if args.complete:
        rest_table(ARMS)
        finalize()


if __name__=='__main__':
    main()
