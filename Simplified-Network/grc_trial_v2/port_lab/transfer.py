"""Apply fixed selection using only development cases, then evaluate new inputs.

The 40 extra trials use previously unsimulated paired MF/GABA schedules. They
are not spontaneous population activity or an independent in-vivo validation.
"""
from pathlib import Path
from unittest.mock import patch
import argparse,json
import numpy as np
import rates,local_port
from packed import digest
from free_run import configure
from rate_score import read,spikes,write_csv,summarize
from itertools import groupby

SEED=3187906
DT=.025
N=20


def fresh():
    rng=np.random.default_rng(SEED)
    rows=[]
    def train(hz):
        x=np.cumsum(rng.exponential(1000./hz,size=80))
        assert x[-1]>300.
        return np.unique(np.round(x[x<299.5]/DT)*DT).tolist()
    for i in range(N):
        exc=[train(4.) for j in range(4)]
        inh=[train(12.) for j in range(4)]
        on=rng.permutation(4)[:1+i%4]
        burst=[[] for j in range(4)]
        for j in on:
            burst[j]=(np.round((np.array([105.,109.,113.,119.,125.])+rng.uniform(-1.,1.,5))/DT)*DT).tolist()
        for g in (0,1):
            rows.append(dict(name=f'inputFresh{i:02d}_{g}',kind='paired',clamp=[],exc=exc,
                             burst=burst,inh=inh if g else []))
    return rows,300.


def select(folder):
    source=folder/'local_0.025_fit.json'
    review=folder/'localdev_report.json'
    study=json.loads(source.read_text())
    scores=json.loads(review.read_text())['runs']['0.025']
    assert scores['fit_sha256']==digest(source) and scores['control_mismatch_count']==0
    def criterion(law):
        data=scores['grades'][law['name']+'/dev']
        assert data['n']==25
        t=data['matched_output_timing']
        return (-data['both_same'],t['p95_ms'],t['max_ms'],law['name'])
    chosen=[]
    for k,rows in groupby(study['variants'],key=lambda m:m['keep']):
        best=min(rows,key=criterion)
        assert criterion(best)[0]==-25
        chosen.append(best)
    study['variants']=chosen
    assert [v['keep'] for v in chosen]==[0,3,6,9,13]
    return study,dict(chosen=[v['name'] for v in chosen],seed=SEED,fit=digest(source),review=digest(review),
         selector='Per cut: maximize the number of dev cases with equal counts, then minimize the 95th percentile '
                  'of absolute shifts in matched AA/PF output ticks, then the maximum, then lexical name.',
         challenge_seen_earlier=True,fresh_cases=2*N,fresh_pairs=N,dt_ms=DT,stimulus_hash=digest(__file__))


def run(a):
    fit,selection=select(a.out)
    fp=a.out/'selected.json'
    fp.write_text(json.dumps(selection,indent=2)+'\n')
    print(selection,flush=True)
    configure()
    a.law='localtest'
    a.endpoints=[v['keep'] for v in fit['variants']]
    a.banks=['challenge','archive','fresh']
    base=rates.bank
    def bank(k):return fresh() if k=='fresh' else base(k)
    with (patch.object(rates,'bank',bank),patch.object(rates,'HistoryPort',local_port.LocalPort),
          patch.object(rates,'Forward',local_port.Solver),
          patch.object(rates,'get_laws',lambda *args:(fit,selection['fit']))):
        rates.run(a,DT)
    m=a.out/'localtest_0.025.json'
    data=json.loads(m.read_text())
    data.update(selection=selection,coefficients='Pre-step endpoint current, slope and voltage. Dev-only fits. '
       'Fresh pairs are synthetic 4-Hz excitation plus bursts with and without 12-Hz inhibition.',
       fresh_control='Simultaneous full-order port. No archived independent comparison on these new inputs.')
    data['scripts'].update({k:digest(Path(__file__).with_name(k)) for k in
                           ('compact.py','compact.cu','local_port.py','learn_local.py','profile_check.py','transfer.py')})
    m.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','out'):p.add_argument('--'+k,required=True,type=Path)
    run(p.parse_args())
