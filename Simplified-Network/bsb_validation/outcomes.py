"""Cross-model differences for matched endpoints, with explicit provenance.

No pooling across network realizations, source archives, durations or arms.
A missing theta peak or an undefined conditional statistic stays missing.
"""
from pathlib import Path
import argparse,csv,json,math
from protocol import MF,GRC,GOC,SEEDS
from streams import write_result

HERE=Path(__file__).resolve().parent
PAIRS={MF:'MF',GRC:'GrC',GOC:'GoC'}
PRINTED={MF:(4.2,2.6),GRC:(.81,1.3),GOC:(19.,15.)}


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def add(rows,source,arm,period,pop,metric,unit,bsb,model):
    for x in (bsb,model):
        if x is not None and not math.isfinite(x):raise ValueError('Nonfinite endpoint')
    delta=model-bsb if model is not None and bsb is not None else None
    rows.append(dict(reference=source,condition=arm,window=period,population=pop,metric=metric,unit=unit,
                    bsb=bsb,full_v2=model,difference=delta))


def rates(rows,source,arm,period,a,b):
    for k,name in PAIRS.items():
        if a[k]['n']!=b[k]['n']:raise ValueError('Unequal populations')
        for measure,unit in [('mean','Hz'),('SD','Hz'),('silent','cells'),('total','events')]:
            add(rows,source,arm,period,name,measure,unit,a[k][measure],b[k][measure])


def rest(rows,arm,a,b):
    if b['duration_ms']!=4000 or a['duration_ms']!=4000 or b['start']!=a['start']:
        raise ValueError('Need matched complete rest windows')
    src='Zenodo 7231187'
    rates(rows,src,arm,'4000-8000 ms',a['rate'],b['rate'])
    rates(rows,src,arm,'4000-4500 ms',a['initial500'],b['initial500'])
    def stat(name,measure,unit,x,y):
        add(rows,src,arm,'4000-8000 ms',name,measure,unit,x,y)
    for p,name in PAIRS.items():
        x,y=a['oscillations'][p],b['oscillations'][p]
        for key in ['author_smooth_theta_local','author_smooth_max_3_30','fixed_peak_3_30','fixed_peak_5_10']:
            stat(name,key,'Hz',(x[key] or {}).get('Hz'),(y[key] or {}).get('Hz'))
        for key in ['fixed_ratio_5_10_over_3_30','p_theta_max']:
            stat(name,key,'fraction',x[key],y[key])
    stat('GrC_GoC','coherence_10_Hz','fraction',a['GrC_GoC_coherence']['at_10_Hz'],b['GrC_GoC_coherence']['at_10_Hz'])
    for setting in ['observed','uniform']:
        x,y=a[setting],b[setting]
        for metric in ['mean_fraction','weighted_fraction']:
            stat('GoC',setting+'_coincidence5_'+metric,'fraction',x['coincidence5'][metric],y['coincidence5'][metric])
        for group in ['direct','indirect','all_near']:
            for flank in ['negative_ms_z','positive_ms_z']:
                for i,(key,unit) in enumerate([('lag','ms'),('height','z')]):
                    def get(z):
                        arr=z[group].get(flank)
                        return arr[i] if arr else None
                    stat('GoC',setting+'_'+group+'_'+flank+'_'+key,unit,get(x),get(y))


def burst(rows,a,b):
    n=len(b['baseline'])
    if not 1<=n<=10 or tuple(b['seeds'])!=SEEDS[:n] or len(a['baseline'])!=10:
        raise ValueError('Invalid baseline cohorts')
    source='Zenodo 7235051'
    rates(rows,source,'control','first 5500-6000 ms',a['baseline'][0],b['baseline'][0])
    for p,name in PAIRS.items():
        for i,measure in enumerate(['mean','SD']):
            add(rows,'published rounded','control','first 5500-6000 ms',name,measure,'Hz',
                PRINTED[p][i],b['baseline'][0][p][measure])
            if n==10:
                for field in ['mean','SD']:
                    add(rows,source,'control','10 trials 5500-6000 ms',name,
                        'across_trials_'+field+'_of_per_cell_'+measure,'Hz',
                        a['baseline_replicates'][p][measure][field],b['baseline_replicates'][p][measure][field])
    period='10 reference trials and '+str(n)+' model trials'
    def stat(name,what,unit,x,y):
        add(rows,source,'control',period,name,what,unit,x,y)
    for k in ['mean','SD']:
        stat('GrC','active_40ms_'+k,'cells',a['activated_grc_40ms'][k],b['activated_grc_40ms'][k] if n>1 or k=='mean' else None)
        for key,unit in [('counts_per_cell','events'),('cell_mean_peak_Hz','Hz'),('peak_Hz_all_eligible','Hz')]:
            stat('GoC',key+'_'+k,unit,a['goc'][key][k],b['goc'][key][k])
    stat('GoC','median_postburst_interval','ms',a['goc']['median_interval_after_burst_ms'],b['goc']['median_interval_after_burst_ms'])
    for d in range(5):
        x,y=[r['grc_by_active_dendrites'][str(d)] for r in (a,b)]
        if x['cells']!=y['cells']:raise ValueError('Different claw groups')
        for k,u in [('spikes','events'),('latency_ms_20','ms'),('latency_ms_40','ms'),('active_fraction','fraction')]:
            stat('GrC',f'claws_{d}_'+k,u,x[k]['mean'],y[k]['mean'])
    for key in ['spikes','latency']:
        stat('GrC','nmi_'+key,'normalized',a.get('NMI',{}).get(key),b.get('NMI',{}).get(key))


def run(ref,folder,out):
    records=[]
    sources=[]
    for arm in ('control','no_gap'):
        p=folder/('rest_'+arm+'.json')
        if not p.is_file():continue
        trial=read(p)
        if trial['arm']!=arm or trial['threshold_mV']!=-20:raise ValueError('Wrong model condition')
        reference=read(ref/p.name)
        if not reference['verified_whole_file']:raise ValueError('Missing MD5')
        rest(records,arm,reference,trial)
        sources.append(trial['hashes'])
    p=folder/'burst_control.json'
    if p.exists():
        a,b=read(ref/p.name),read(p)
        if b['arm']!='control' or not a['verified_whole_files']:raise ValueError('Wrong sensory records')
        examples=read(ref/'baseline_check.json')
        if examples['rows'][0]['file']!=a['source_files'][0] or not examples['rows'][0]['all_six_agree_after_rounding']:
            raise ValueError('Cannot verify file used for the paper comparison')
        burst(records,a,b)
        sources.append(b['hashes'])
    if not records or any(h!=sources[0] for h in sources):raise ValueError('Missing data or mixed versions')
    write_result(out.with_suffix('.json'),dict(hashes=sources[0],metrics=records))
    with out.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    print('Compared',len(records),'metrics')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=HERE/'results/archive')
    p.add_argument('--model',type=Path,default=HERE/'results/full-v2')
    p.add_argument('--out',type=Path,default=HERE/'results/differences')
    a=p.parse_args()
    run(a.reference,a.model,a.out)
