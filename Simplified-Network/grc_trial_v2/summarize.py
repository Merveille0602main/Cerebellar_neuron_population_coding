"""Validate persisted event trains, aggregate gates, and project real outputs.

All comparisons remain open loop. A shifted source tick is also a shifted
nominal delivery tick at the same fixed 1 ms delay. No GoC current is inferred.
"""
import argparse
from pathlib import Path
import csv
import json
import hashlib
from collections import defaultdict, Counter
import numpy as np

HERE=Path(__file__).resolve().parent
CONN=HERE.parent/'data/full-v2/spec/connectivity'
MODELS=('taper27x12R5490','taper35x9R5177','taper37x9R6169','taper41x6R5691','taper45x4R7500')


def load(f):
    return json.loads(f.read_text(encoding='utf8'))


def events(f,m):
    with np.load(f,allow_pickle=False) as a:
        indices=a['index']
        t=a['arrival_ms']
        k=a['ticks']
        off=a['offsets']
    assert len(indices)==9870 and len(off)==9871 and off[-1]==len(k)==len(t)
    assert off[0]==0 and np.all(np.diff(off)>=0)
    result={}
    for (bank,case,site),start,stop in zip(indices,off[:-1],off[1:],strict=True):
        key,step,model=bank.split('_')
        assert m==model
        dt=float(step)
        ticks,times=k[start:stop],t[start:stop]
        assert np.all(np.diff(ticks)>0) and np.isfinite(times).all()
        assert np.all((ticks-1)*dt-1.e-9<=times) and np.all(times<=ticks*dt+1.e-9)
        result[(key,dt,case,site)]=(ticks,times)
    assert len(result)==len(indices)
    return result


def weights(wiring):
    route=wiring['routes']['parallel_fiber_to_golgi']
    z=dict(zip(route['source_segment_ids'],route['anatomical_z_um'],strict=True))
    table=defaultdict(Counter)
    for r in ('parallel_fiber_to_golgi','ascending_axon_to_golgi'):
        path=CONN/(r+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==wiring['routes'][r]['table_sha256']
        with np.load(path,allow_pickle=False) as d:
            a=d['cell_pairs']
            src=d['compartment_pairs'][:,0]
        for (i,j),sg in zip(a,src,strict=True):
            tag='pf'+str(int(abs(z[int(sg)]))) if r.startswith('parallel') else 'aa63'
            table[int(i)][tag]+=1
    return table


def matched_trains(ref,test,dt,table):
    report=Counter()
    worst=0.
    ids=set()
    for key,(p,x) in ref.items():
        if key[0]!='archive' or key[1]!=dt:continue
        i=int(key[2].split('_')[1])
        ids.add(i)
        w=table[i][key[3]]
        if not w:continue
        q,y=test[key]
        report['reference_events']+=len(p)*w
        report['candidate_events']+=len(q)*w
        if len(p)!=len(q):
            report['contact_trials_with_count_difference']+=w
            report['absolute_count_difference']+=w*abs(len(p)-len(q))
        elif len(p):
            report['paired_events']+=len(p)*w
            report['exact_tick']+=int(np.sum(p==q))*w
            report['shifted_tick']+=int(np.sum(p!=q))*w
            report['shift_over_005ms']+=int(np.sum(abs(p-q)*dt>.05+1.e-9))*w
            worst=max(worst,float(np.max(abs(x-y))))
    assert len(ids)==15
    report['n_GrC_with_outputs']=sum(bool(table[i]) for i in ids)
    report['n_contacts']=sum(sum(table[i].values()) for i in ids)
    result=dict(report)
    for field in ('absolute_count_difference','contact_trials_with_count_difference',
                  'shift_over_005ms','shifted_tick'):
        result.setdefault(field,0)
    result['max_time_error_ms_when_counts_match']=worst
    return result


def aggregate(root,models):
    ref=events(root/'events_ref.npz','ref')
    bench={}
    for file in (root/'benchmark.json',root/'benchmark_second.json'):
        if not file.exists():continue
        b=load(file)
        for m,d in b['timings'].items():
            if m=='ref':continue
            u=np.array(b['timings']['ref']['block_s'])
            v=np.array(d['block_s'])
            orders=np.array(b['orders'])
            positions=[np.where(orders==k)[1] for k in (m,'ref')]
            np.testing.assert_array_equal(np.bincount(positions[0]),np.bincount(positions[1]))
            assert len(u)==len(v)==len(orders)
            bench[m]=dict(file=file.name,device=b['device'],n=b['n'],repeats=len(v),
                reference_ms_per_step=b['timings']['ref']['median_ms_per_step'],
                trial_ms_per_step=d['median_ms_per_step'],speed_ratio=float(np.median(u/v)),
                median_paired_time_saving_pct=float(100.*np.median(1.-v/u)),
                paired_p10_p90_ratio=np.percentile(u/v,[10,90]).tolist())
    summary={}
    rows=[]
    for m in models:
        folder=root/m
        d=load(folder/'confirmation.json')
        wiring=load(root/f'wiring_{m}.json')
        assert wiring['mini_no_gap']['exact'] and wiring['full_v2_GrC_contacts']==297330
        trial=events(folder/f'events_{m}.npz',m)
        assert set(ref)==set(trial)
        table=weights(wiring)
        groups=list(d['pairs'].values())
        assert len(groups)==6 and sum(g['n'] for g in groups)==470
        for name,g in d['pairs'].items():
            assert g['source_versions_agree'] and g['model']==m
            assert g['gates_sha256']==hashlib.sha256((HERE/'gates.json').read_bytes()).hexdigest()
            bank,step,_=name.split('_')
            delta=[]
            count_mismatch=set()
            for key,(ticks,t) in ref.items():
                if (bank,float(step))!=key[:2]:continue
                q,y=trial[key]
                if len(q)!=len(t):
                    count_mismatch.add(key[2])
                elif key[-1]=='aa63' or key[-1].startswith('pf'):
                    delta.extend(abs(q-ticks).tolist())
            z=g['detector_ticks_when_counts_match']
            assert z==dict(total=len(delta),same=delta.count(0),worst=max(delta,default=None))
            assert count_mismatch.issubset(g['failures'])
            rows.append(dict(model=m,bank=bank,dt_ms=step,passed=g['n_passed'],total=g['n'],
                count_difference_cases=len(count_mismatch),detector_events=len(delta),
                shifted_ticks=len(delta)-delta.count(0),worst_tick=max(delta,default=None),**g['maxima']))
        n=wiring['trial_cv']
        summary[m]=dict(cv=n,passed=d['passed'],n_passed=sum(g['n_passed'] for g in groups),total=470,
            count_mismatches=sum(r['count_difference_cases'] for r in rows if r['model']==m),
            limits_observed={k:max(g['maxima'][k] for g in groups) for k in groups[0]['maxima']},
            contrast={k:v['max_abs_difference_spikes_by_site'] for k,v in d['contrast'].items()},
            detector_tick_changes=sum(r['shifted_ticks'] for r in rows if r['model']==m),
            full_network_cv=n*28615+317*70,projected_cv_reduction_pct=100*(64-n)*28615/1853550,
            recorded_GrC_outputs={str(t):matched_trains(ref,trial,t,table) for t in (.025,.0125)},
            bench=bench.get(m))
        print(m,summary[m]['n_passed'],summary[m]['count_mismatches'],summary[m]['detector_tick_changes'])
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=HERE/'results')
    cli.add_argument('--models',nargs='+',default=MODELS)
    args=cli.parse_args()
    aggregate(args.root,args.models)
