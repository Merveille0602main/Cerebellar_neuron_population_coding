"""Reconcile maximum instantaneous GoC frequency with the authors' minimum ISI.

Report reciprocal-of-mean and mean-of-reciprocals separately. Distinguish a
whole-record extremum from one observed in the response interval.
"""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from streams import read_author,read_model,write_result,summary
from protocol import GOC,SIM,SEEDS,ids_for,STIM,ARMS

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'


def shortest(trains,lo,hi,ids):
    candidates=[]
    for ident,t in zip(ids,trains,strict=True):
        spikes=t[(t>lo)&(t<hi)]
        if len(spikes)<2:continue
        diff=np.diff(spikes)
        if not np.all(diff>0):raise ValueError('Invalid ISI')
        for ix in np.flatnonzero(abs(diff-diff.min())<1.e-7):
            candidates.append((diff[ix],int(ident),spikes[ix],spikes[ix+1]))
    if not candidates:return None
    x=min(item[0] for item in candidates)
    ties=[dict(cell=k,onset_ms=t-STIM,next_ms=u-STIM) for d,k,t,u in candidates if abs(d-x)<1.e-7]
    return dict(ms=x,max_Hz=1000./x,hits=ties,
                in_response=any(v['onset_ms']>0 and v['next_ms']<40 for v in ties))


def describe(samples):
    valid=[x for x in samples if x is not None]
    s=summary([x['ms'] for x in valid])
    return dict(minimum_ms=s,per_trial=samples,reciprocal_Hz=summary([x['max_Hz'] for x in valid]),
        reciprocal_mean_interval_Hz=1000./s['mean'] if valid else None,
        interval_sd_delta_method_Hz=1000.*s['SD']/s['mean']**2 if valid else None,
        extrema_inside_40ms=sum(x['in_response'] for x in valid))


def run(folders,model=False):
    ids=ids_for(GOC)
    spans={'post_40ms':(6000,6040),'matched_window':(5200,6500)}
    if not model:spans['whole_file']=(0,8000)
    data={k:[] for k in spans}
    for path in folders:
        if model:
            v=read_model(path)[GOC]
        else:
            d,m=read_author(path)
            cfg=next(iter(m['config']['simulations'].values()))
            if not m['whole_hash_verified'] or cfg['duration']!=8000:raise ValueError('Wrong reference')
            v=d[GOC]
        t=v.tracks()
        for name,lim in spans.items():data[name].append(shortest(t,*lim,ids))
    return {k:describe(a) for k,a in data.items()}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path)
    p.add_argument('--n',type=int,default=len(SEEDS),choices=range(1,len(SEEDS)+1))
    a=p.parse_args()
    if a.model:
        folder=HERE/'results'/('full-v2' if a.n==len(SEEDS) else 'interim/prefix-'+str(a.n))
        result={arm:run([a.model/arm/f'burst_{s}' for s in SEEDS[:a.n]],True) for arm in ARMS}
    else:
        files=sorted(REF.glob('results_sensory_burst_*.npz'))
        if len(files)!=10:raise ValueError('Need ten verified trials')
        result={'control':run(files)}
        folder=HERE/'results/archive'
    write_result(folder/'goc_peak_windows.json',result)
    for arm,windows in result.items():
        for k,d in windows.items():
            print(arm,k,d['minimum_ms'],d['reciprocal_Hz'],d['extrema_inside_40ms'])
