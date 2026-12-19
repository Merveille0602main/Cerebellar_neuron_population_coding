"""Paired firing-rate audit. Whole-trial rates, stimulus windows and inhibition.
No waveform gate. Grid timing is diagnostic. Invalid rows are never counted as agreement.
No dynamic rates are pooled across distinct cell types or integration grids.
"""
from pathlib import Path
from hashlib import sha256
import csv
import json
import argparse
from collections import defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
LABELS=['soma','aa63']+[f'pf{i*20+10}' for i in range(13)]


def write_csv(f,rows):
    with f.open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def spikes(f):
    with np.load(f,allow_pickle=False) as z:
        header=z['index']
        ticks=z['ticks']
        offsets=z['offsets']
    assert len(header)+1==len(offsets) and offsets[0]==0 and offsets[-1]==len(ticks)
    return {(key,name,site):ticks[offsets[i]:offsets[i+1]]
            for i,(key,name,site) in enumerate(header) if site in LABELS}


def count(v,a,b,dt):
    # Time is the post-step crossing tick. Half-open interval [a,b).
    v=np.asarray(v)
    return int(np.sum((v>=round(a/dt))&(v<round(b/dt))))


def summarize(records):
    valid=[x for x in records if x['valid']]
    out=dict(n=len(records),invalid=len(records)-len(valid),
        soma_same=sum(x['soma_equal'] for x in valid),
        output_same=sum(x['output_equal'] for x in valid),
        both_same=sum(x['soma_equal'] and x['output_equal'] for x in valid),
        all_equal=all(x['valid'] and x['soma_equal'] and x['output_equal'] for x in records))
    if not valid:return out
    ref=np.array([x['ref'] for x in valid])
    test=np.array([x['trial'] for x in valid])
    error=np.array([x['difference_Hz'] for x in valid])
    out.update(ref_spikes=int(ref.sum()),trial_spikes=int(test.sum()),
        absolute_count_error=int(np.sum(abs(ref-test))),missed=int(np.maximum(ref-test,0).sum()),
        extra=int(np.maximum(test-ref,0).sum()),activation_changes=int(np.count_nonzero((ref>0)!=(test>0))),
        mean_signed_Hz=float(error.mean()),mean_abs_Hz=float(abs(error).mean()),worst_abs_Hz=float(abs(error).max()),
        identical_window=sum(x['window_diff']==0 for x in valid if x['window_diff'] is not None),
        window_n=sum(x['window_diff'] is not None for x in valid),
        failures=[x['case'] for x in records if not x['valid'] or not x['soma_equal'] or not x['output_equal']])
    return out


def effects(records):
    grouped=defaultdict(dict)
    for row in records:
        if row['kind']=='paired' and row['case'].startswith('input'):
            name,condition=row['case'].rsplit('_',1)
            grouped[name][condition]=row
    out={}
    for label,ref,test in [('total','ref','trial'),('evoked','window_ref','window_trial')]:
        d=[]
        for key,pair in grouped.items():
            assert set(pair)=={'0','1'}
            a,b=pair['0'],pair['1']
            if a['valid'] and b['valid']:d.append((b[ref]-a[ref],b[test]-a[test]))
        if not d:continue
        x,y=np.array(d).T
        out[label]=dict(all_pairs=len(grouped),valid=len(d),same=int(np.sum(x==y)),
            changed_sign_or_zero=int(np.sum(np.sign(x)!=np.sign(y))),
            reversed=int(np.sum(x*y<0)),mean_ref_spikes=float(x.mean()),mean_trial_spikes=float(y.mean()),
            mean_abs_change_spikes=float(abs(x-y).mean()),max_abs_change_spikes=int(abs(x-y).max()))
    return out


def timing(shifts):
    if not shifts:return {}
    q=np.asarray(shifts)
    return dict(n=len(q),same=int(np.sum(q==0)),median_ms=float(np.median(q)),
        p95_ms=float(np.quantile(q,.95)),p99_ms=float(np.quantile(q,.99)),max_ms=float(q.max()),
        over_1ms=int(np.sum(q>1.)),over_2ms=int(np.sum(q>2.)))


def stats(m,y,bad,duration,dt,labels,bank,start,stop):
    records=[]
    shifts=[]
    first=[]
    for j in range(start,stop):
        case=m['cases'][j]
        name=case['name']
        valid=not bad[j]
        t=float(duration[j]*dt)
        r=dict(case=name,kind=case['kind'],duration_ms=t,valid=valid)
        mask=[]
        peak=[]
        window=None
        if bank=='archive':window=(200.,230.)
        if bank in ('challenge','fresh') and case['kind']=='paired':window=(105.,135.)
        for site,label in enumerate(labels):
            ref,test=y[0,j,site],y[1,j,site]
            x=len(ref)
            z=len(test)
            mask.append(x==z)
            if site==0:
                a=count(ref,*window,dt) if window else None
                b=count(test,*window,dt) if window and valid else None
                r.update(ref=x,trial=z if valid else None,soma_equal=x==z and valid,ref_Hz=1000.*x/t,
                         trial_Hz=1000.*z/t if valid else None,difference_Hz=1000.*(z-x)/t if valid else None,
                         window_ref=a,window_trial=b,window_diff=b-a if a is not None and b is not None else None)
            elif valid:
                if x==z and x:
                    err=np.abs(np.asarray(test)-np.asarray(ref))*dt
                    shifts.extend(err.tolist())
                    peak.append(float(max(err)))
                if x and z:first.append(abs(test[0]-ref[0])*dt)
        r.update(output_equal=valid and all(mask[1:]),output_unequal_sites=mask[1:].count(False) if valid else None,
                 worst_matched_output_shift_ms=max(peak,default=None))
        records.append(r)
    return records,dict(**summarize(records),matched_output_timing=timing(shifts),first_output_timing=timing(first),
                        inhibition=effects(records))


def read(path,ref):
    m=json.loads(path.read_text())
    fp=path.with_suffix('.npz')
    assert sha256(fp.read_bytes()).hexdigest()==m['sha256'] and m['labels']==LABELS
    with np.load(fp,allow_pickle=False) as x:
        ev,bad,duration,keep=x['events'],x['invalid'],x['stop'],x['keep']
    dt=m['dt_ms']
    events=defaultdict(list)
    for i,j,s,t in ev.tolist():
        assert 1<=t<=duration[j] and s<=keep[i]+1
        events[i,j,s].append(t)
    assert not bad[0].any()
    summaries={}
    allrows=[]
    start=0
    # The control shares the experiment's solver/backend but must match archived ticks.
    mismatch=[]
    checked=0
    for bank,size in m['bank_sizes'].items():
        stop=start+size
        cs=m['cases'][start:stop]
        assert sha256(json.dumps(cs,sort_keys=True).encode()).hexdigest()==m['banks'][bank]
        if bank=='fresh':
            if size!=40 or 'fresh_control' not in m or m['selection']['fresh_pairs']!=20:
                raise ValueError('Unknown extra bank')
        for j in range(start,stop):
            name=m['cases'][j]['name']
            if bank=='fresh':continue
            for s,site in enumerate(m['labels']):
                entry=f'{bank}_{dt}_ref',name,site
                checked+=1
                if not np.array_equal(ref[entry],events[0,j,s]):mismatch.append(entry)
        for i,label in enumerate(m['names'][1:],1):
            labels=m['labels'][:keep[i]+2]
            data={(side,j,s):events[model,j,s] for side,model in enumerate((0,i))
                  for j in range(start,stop) for s in range(len(labels))}
            rows,result=stats(m,data,bad[i],duration,dt,labels,bank,start,stop)
            summaries[f'{label}/{bank}']=result
            allrows.extend(dict(dt_ms=dt,bank=bank,model=label,**r) for r in rows)
            print(dt,bank,label,result['soma_same'],result['both_same'],size,
                'sum',result.get('ref_spikes'),result.get('trial_spikes'),'invalid',result['invalid'],flush=True)
        start=stop
    assert len(m['cases'])==start
    return allrows,dict(control_max_error_pA=m['control_law_max_error_pA'],
          control_site_trains=checked,control_mismatch_count=len(mismatch),control_examples=mismatch[:4],
          grades=summaries,sha256=m['sha256'],fit_sha256=m['fit_sha256'])


def main(a):
    ref=spikes(a.events)
    full=[]
    report=dict(scope='Retained AA/PF counts and soma counts compared independently for every identical input and grid. '
                'One condition at two grid sizes is not two independent samples. Timing uses matched site counts only. '
                'On/off effects are GABA-on minus GABA-off with the same external excitation, not a live circuit ablation.',
                windows_ms=dict(challenge_paired=[105,135],fresh_paired=[105,135],archive=[200,230]),
                reference=sha256(a.events.read_bytes()).hexdigest(),runs={},pooled_checks={})
    for dt in a.dt:
        path=a.out/f'{a.law}_{dt}.json'
        rows,record=read(path,ref)
        full.extend(rows)
        report['runs'][str(dt)]=record
    for label in sorted({r['model'] for r in full}):
        items=[r for r in full if r['model']==label]
        report['pooled_checks'][label]=summarize(items)
    write_csv(a.out/f'{a.law}_cases.csv',full)
    (a.out/f'{a.law}_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--events',type=Path,default=HERE.parent/'results/events_ref.npz')
    p.add_argument('--out',type=Path,default=HERE/'results/rates')
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    p.add_argument('--law',default='quad')
    main(p.parse_args())
