"""Analyze the 15 tracked granule cells conditional on recorded GoC inputs.

The first archived trial was inspected during development. Keep its scores
separate from the later nine records as well as reporting all ten trials.
"""
import argparse,csv,json
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
from replay_summary import score,LABELS
from streams import summary,write_result
from protocol import SIM

HERE=Path(__file__).resolve().parent
FOLDER=HERE/'results/mechanism'
FIRST='tonic_off_base_merged'
CANDIDATE='tonic_on_dbbs_split'


def aggregate(data):
    names=('count_MAE','exact_cell_counts','quiet_MAE_mV','pre_MAE_mV','response_MAE_mV',
           'pre_spikes','model_spikes','author_spikes','matched_1ms','matched_025ms','coactive',
           'latency_ms')
    grouped=defaultdict(list)
    for trial in data:
        for name,d in trial['condition_scores'].items():
            grouped[name].append(dict(**d,matched_1ms=d['matched']['1'],matched_025ms=d['matched']['0.25'],
                                      latency_ms=d['latency_MAE_ms']['mean']))
    if len(grouped)!=8:raise ValueError('Need eight variants')
    results={}
    for k,rows in grouped.items():
        r={metric:summary([v[metric] for v in rows if v[metric] is not None]) for metric in names}
        r['count_matches']=sum(v['exact_cell_counts'] for v in rows)
        r['cell_trials']=len(rows)*15
        r['match_1ms_f1']=2*sum(v['matched_1ms'] for v in rows)/sum(v['model_spikes']+v['author_spikes'] for v in rows)
        r['matched_summed_spikes']=sum(v['matched_1ms'] for v in rows)
        r['truth_spikes']=sum(v['author_spikes'] for v in rows)
        r['predicted_spikes']=sum(v['model_spikes'] for v in rows)
        r['improved_vs_baseline']={}
        for key in ('count_MAE','pre_MAE_mV','response_MAE_mV'):
            diffs=[v[key]-u[key] for v,u in zip(rows,grouped[FIRST],strict=True)]
            r['improved_vs_baseline'][key]=dict(delta=summary(diffs),trial_deltas=diffs,
                decreased=sum(d<-1.e-10 for d in diffs),increased=sum(d>1.e-10 for d in diffs))
        results[k]=r
    return results


def run(panel,out):
    names=sorted(p.stem for p in (SIM/'runs/bsb_reference/events').glob('results_sensory_burst_*.npz'))
    if len(names)!=10:raise ValueError('Need ten inputs')
    rows=[]
    studies=[]
    prefix=set()
    stamps={k:set() for k in LABELS}
    for i,name in enumerate(names):
        folder=panel/str(i)
        for k in LABELS:
            mark=json.loads((folder/(k+'.json')).read_text())
            if mark['trace_sha256']!=sha256((folder/(k+'.npz')).read_bytes()).hexdigest():
                raise ValueError('Replay trace changed')
            info=mark['replay_branch']
            if info['index']!=i or mark['name']!=name or info['trial0_duplicate']!=(i==0):
                raise ValueError('Wrong replay trajectory')
            prefix.add(info['shared_input_sha256'])
            stamps[k].add((info['checkpoint_sha256'],info['source_sha256']))
        record,detail,_=score(folder)
        if studies and (record['ids']!=studies[0]['ids'] or record['active_dendrites']!=studies[0]['active_dendrites']):
            raise ValueError('Population mismatch')
        rows.extend([dict(trial=i,file=name,**s) for s in detail])
        studies.append(record)
    if len(set(x['shared_event_hash'] for x in studies))!=10 or len(prefix)!=1:
        raise ValueError('Unexpected source identity')
    if any(len(s)!=1 for s in stamps.values()):raise ValueError('Restart identity changed')
    early=json.loads((out/'grc_replay.json').read_text())
    if early['condition_scores']!=studies[0]['condition_scores']:raise ValueError('Trial 0 self-check')
    result=dict(shared_prefix_sha256=next(iter(prefix)),trials=studies,
                checkpoints={k:list(next(iter(v))) for k,v in stamps.items()},
                followup_nine=aggregate(studies[1:]),all_ten=aggregate(studies))
    write_result(out/'replay_cohort.json',result)
    with (out/'replay_cohort.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for arm,r in result['followup_nine'].items():
        print(arm,r['count_matches'],r['matched_summed_spikes'],r['predicted_spikes'],r['truth_spikes'],
              round(r['count_MAE']['mean'],4),round(r['pre_MAE_mV']['mean'],4),
              round(r['latency_ms']['mean'],4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=Path,default=SIM/'runs/bsb_checks/panel')
    p.add_argument('--out',type=Path,default=FOLDER)
    a=p.parse_args()
    run(a.panel,a.out)
