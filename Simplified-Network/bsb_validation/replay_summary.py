"""Independent readout of matched, fixed-input 15-GrC factorial replays."""
from pathlib import Path
import argparse,csv,json
from hashlib import sha256
import numpy as np
from protocol import GRC,DT,STEPS,STIM,SIM
from streams import summary,write_result
from quiet_extension import train_ticks,nearby

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
MODES=('base_merged','base_split','dbbs_merged','dbbs_split')
LABELS=('tonic_off','tonic_on')


def window_events(v,start,end):
    if v.shape!=(48001,15) or not np.isfinite(v).all():raise ValueError('Invalid voltage shape')
    lo,hi=(start-5000)*STEPS,(end-5000)*STEPS
    return [t[(t>lo)&(t<hi)]-lo for t in train_ticks(v.T)]


def read(folder):
    values={k:json.loads((folder/(k+'.json')).read_text()) for k in LABELS}
    a,b=values.values()
    for k in ['step_ms','bits','name','device','ids','drive','sites_by_cell',
              'nominal_delay_after_goc_soma_ms','events_by_source']:
        if a[k]!=b[k]:raise ValueError('Different '+k)
    for k in ('raw_voltage','events','sources','braincell','jax'):
        if a['run_identity'][k]!=b['run_identity'][k]:raise ValueError('Implementation or input mismatch')
    if a['tonic'] or not b['tonic'] or a['step_ms']!=DT or a['bits']!=64:raise ValueError('Protocol')
    if len(set(a['ids']))!=15 or sorted(a['drive'])!=[1]*3+[2]*3+[3]*3+[4]*6:raise ValueError('Group')
    raw=REF/'waveforms'/(a['name']+'_volt.npz')
    if sha256(raw.read_bytes()).hexdigest()!=a['run_identity']['raw_voltage']:raise ValueError('Reference')
    if sha256((REF/(a['name']+'.npz')).read_bytes()).hexdigest()!=a['run_identity']['events']:
        raise ValueError('Original events changed')
    with np.load(raw) as z:
        np.testing.assert_array_equal(z[GRC+'_ids'],a['ids'])
        reference=z['grc_recording_mV']
        quiet=z[GRC+'_quiet_mV']
    return values,reference,quiet


def score(folder):
    meta,ref,quiet=read(folder)
    true=window_events(ref,STIM,STIM+40)
    base=window_events(ref,5500,STIM)
    truth=np.array(list(map(len,true)))
    ids=meta[LABELS[0]]['ids']
    rows=[]
    contrasts={}
    scores={}
    curves={}
    for condition,v in meta.items():
        with np.load(folder/(condition+'.npz')) as data:
            np.testing.assert_array_equal(data['ids'],ids)
            np.testing.assert_array_equal(data['drive'],v['drive'])
            np.testing.assert_array_equal(data['modes'],MODES)
            for j,mode in enumerate(MODES):
                detail=v['conditions'][mode]
                signal=data['grc_mV'][:,j].astype(float)
                initial=data['first_mV'][:,j].astype(float)
                trains=window_events(signal,STIM,STIM+40)
                prior=window_events(signal,5500,STIM)
                counts=np.array(list(map(len,trains)))
                pre=np.array(list(map(len,prior)))
                np.testing.assert_array_equal(truth,detail['archived_counts'])
                np.testing.assert_array_equal(counts,detail['counts'])
                np.testing.assert_array_equal(pre,detail['prestim_spikes'])
                np.testing.assert_array_equal(list(map(len,base)),detail['prestim_archive'])
                mae=np.mean(abs(initial-quiet))
                np.testing.assert_allclose(mae,v['quiet_1_to_200ms_mae_mV'][mode],atol=1.e-8)
                key=condition+'_'+mode
                ok=np.array([bool(len(x) and len(y)) for x,y in zip(trains,true)])
                lags=[(x[0]-y[0])*DT if len(x) and len(y) else None for x,y in zip(trains,true)]
                lags=summary([abs(x) for x in lags if x is not None])
                matches={str(t):sum(nearby(x,y,round(t*STEPS)) for x,y in zip(trains,true,strict=True))
                         for t in [0,.25,1,2,5]}
                scores[key]=dict(exact_cell_counts=int((truth==counts).sum()),model_spikes=int(counts.sum()),
                    author_spikes=int(truth.sum()),coactive=int(ok.sum()),only_model=int(((counts>0)&(truth==0)).sum()),
                    only_author=int(((counts==0)&(truth>0)).sum()),matched=matches,quiet_MAE_mV=mae,
                    pre_MAE_mV=detail['prestim_voltage_mae_mV'],pre_bias_mV=detail['prestim_voltage_bias_mV'],
                    pre_spikes=int(pre.sum()),pre_author_spikes=int(sum(map(len,base))),
                    latency_MAE_ms=lags,count_MAE=float(np.mean(abs(truth-counts))),
                    response_MAE_mV=detail['response_voltage_mae_mV'])
                curves[key]=signal[(STIM-5000-5)*STEPS:(STIM-5000+40)*STEPS+1].astype(np.float32)
                for k,cell in enumerate(ids):
                    x,y=trains[k],true[k]
                    rows.append(dict(tonic=v['tonic'],mode=mode,cell=cell,active_dendrites=v['drive'][k],
                         pre_model=len(prior[k]),pre_author=len(base[k]),response_model=len(x),response_author=len(y),
                         model_first_ms=x[0]*DT if len(x) else None,author_first_ms=y[0]*DT if len(y) else None,
                         matched_1ms=nearby(x,y,STEPS),
                         model_times_ms=' '.join(f'{t*DT:.3f}' for t in x),
                         author_times_ms=' '.join(f'{t*DT:.3f}' for t in y)))
    # Factors are equal-weighted across their other two levels. This is one
    # fixed 15-cell sample. No p value or independent animal count is assigned.
    for factor in ['tonic_on','dbbs','split']:
        contrasts[factor]={}
        for measure in ['quiet_MAE_mV','pre_MAE_mV','pre_bias_mV','pre_spikes','count_MAE','model_spikes',
                        'response_MAE_mV','exact_cell_counts']:
            a,b=([v[measure] for k,v in scores.items() if (factor in k)==flag] for flag in [True,False])
            if len(a)!=4 or len(b)!=4:raise ValueError('Missing factorial cell')
            contrasts[factor][measure]=float(np.mean(a)-np.mean(b))
    info=meta[LABELS[0]]
    report=dict(source=info['name'],ids=ids,active_dendrites=info['drive'],
        condition_scores=scores,descriptive_contrasts=contrasts,
        shifts_after_somatic_spike_ms=info['nominal_delay_after_goc_soma_ms'],
        mean_absolute_error_over_15_cells=True,shared_event_hash=info['run_identity']['events'],
        trace_sha256={k:sha256((folder/(k+'.npz')).read_bytes()).hexdigest() for k in LABELS})
    curves.update(reference=ref[995*STEPS:1040*STEPS+1],ids=ids,drive=info['drive'])
    return report,rows,curves


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=SIM/'runs/bsb_checks/grc')
    p.add_argument('--out',type=Path,default=HERE/'results/mechanism/grc_replay')
    a=p.parse_args()
    out,rows,curves=score(a.folder)
    write_result(a.out.with_suffix('.json'),out)
    np.savez_compressed(a.out.with_suffix('.npz'),**curves)
    with a.out.with_suffix('.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k,r in out['condition_scores'].items():
        print(k,r['pre_spikes'],r['model_spikes'],r['author_spikes'],r['exact_cell_counts'],
              r['matched']['1'],r['latency_MAE_ms']['mean'],r['pre_MAE_mV'])
