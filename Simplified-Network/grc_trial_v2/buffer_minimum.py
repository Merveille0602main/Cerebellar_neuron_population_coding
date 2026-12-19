"""Audit first passing lengths without assuming monotonicity in K.

One screening failure at a required site suffices to reject a shorter model.
A pass requires the complete dev, challenge and archive panels on both grids.
The final physical short-mesh check is a separate flag. No rounding up of
failed or unevaluated lengths and no pooling counts between protocols.
"""
import csv
import hashlib
import json
from pathlib import Path
import argparse
from collections import defaultdict
from buffer_plan import plan

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/buffer'
PROTOCOL=HERE/'results/taper41x6R5691'
STEPS=(.025,.0125)
SIZES={'dev':25,'challenge':60,'archive':150}
ALL={(name,dt) for name in SIZES for dt in STEPS}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(root):
    raw=defaultdict(list)
    inputs={}
    for path in sorted(root.glob('*/summary.json')):
        report=json.loads(path.read_text(encoding='utf8'))
        if 'runs' not in report:continue
        if report['gates_sha256']!=digest(HERE/'gates.json'):raise ValueError('Changed acceptance criteria')
        for stem,r in report['runs'].items():
            key,dt=r['bank'],r['dt_ms']
            if (key,dt) not in ALL:raise ValueError(stem)
            ref=json.loads((PROTOCOL/f'protocol_{key}_{dt}_ref.json').read_text())
            if r['fits_sha256']!=digest(root/f'fits_{dt}.json'):raise ValueError(f'Fit mismatch {path}')
            stage=stem.split('_')[0]
            if stage not in ('screen','panel','short'):raise ValueError(stage)
            if stage=='screen' and key=='challenge':
                cases=[c for c in ref['cases'] if c['name'] in
                    ('unstimulated','long8','long9','long10','long11','long12')]
                expected=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest()
                count=len(cases)
            else:
                expected=ref['input_sha256']
                count=SIZES[key]
            if r['input_sha256']!=expected:raise ValueError(f'Unpaired {stem}')
            for index in r.get('nonfinite_rows',[]):
                j=index//count
                if j==0 or list(r['models'].values())[j-1]['max_pass_last']>=0:
                    raise ValueError('Nonfinite row not rejected')
            for name,m in r['models'].items():
                assert m['n']==count and name=='k'+str(m['keep'])
                assert m['kind']=='quadratic' and -1<=m['max_pass_last']<=min(13,m['keep'])
                raw[m['keep']].append((stage,(key,dt),m,path.parent.name))
            inputs[path.parent.name]=digest(path)
    return raw,inputs


def classify(raw,k,n):
    if k<n:return 'missing_site'
    if k==50:return 'reference'
    rows=raw[k]
    if any(m['max_pass_last']<n for _,_,m,_ in rows):return 'rejected'
    complete={stage:{pair for s,pair,_,_ in rows if stage==s}==ALL for stage in ('panel','short')}
    if complete['short'] and complete['panel']:return 'confirmed'
    if complete['panel']:return 'panel_pass'
    return 'pending'


def summarize(root):
    raw,inputs=evidence(root)
    group=plan(50)['by_n']
    results=[]
    rejected=[]
    all_k=[]
    for k in range(50):
        rec=dict(keep=k,cv=14+k)
        for stage in ('screen','panel','short'):
            for bank,dt in sorted(ALL):
                if stage=='screen' and bank=='archive': continue
                tag=f'{stage}_{bank}_{dt}'
                matches=[m for s,key,m,_ in raw[k] if s==stage and key==(bank,dt)]
                rec[tag]=min((m['max_pass_last'] for m in matches),default=None)
        rec['first_rejection_AA']=next((f"{src} {key[0]} {key[1]}" for _,key,m,src in raw[k]
                                        if m['max_pass_last']<0),'')
        rec.update((f'n{n}',classify(raw,k,n)) for n in range(14))
        all_k.append(rec)
    for n,row in enumerate(group):
        states={k:classify(raw,k,n) for k in range(n,51)}
        candidates=[k for k,state in states.items() if state in ('panel_pass','confirmed')]
        best=min(candidates,default=50)
        uncertain=[k for k in range(n,best) if states[k]!='rejected']
        best_verified=not uncertain and states[best]=='confirmed'
        results.append(dict(last=n,grc=row['cells'],keep=best,buffer=best-n,cv=14+best,
            status=states[best],shorter_unresolved=uncertain,shorter_rejected=best-n-len(uncertain),
            minimum_confirmed=best_verified))
        for k in range(n,best):
            failures=[(s,key,m,src) for s,key,m,src in raw[k] if m['max_pass_last']<n]
            if not failures:continue
            s,(bank,dt),m,src=failures[0]
            rejected.append(dict(last=n,keep=k,folder=src,bank=bank,dt_ms=dt,
                   max_pass_last=m['max_pass_last'],failed_cases=m['n']-m['n_passed_by_last'][n]))
    def export(name,rows):
        if not rows:return
        with (root/name).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    export('lengths.csv',all_k)
    export('by_last.csv',results)
    export('shorter_failures.csv',rejected)
    confirmed=all(r['minimum_confirmed'] for r in results)
    report=dict(scope='Calibrated folded GrC. Six-state quadratic load fitted separately per dt, K. '
                'Minimum among integer lengths for this frozen method and test suite only. '
                'PF prefixes from 1 through last are required, including silent locations. '
                'A shorter rejection may be established on the exactly disconnected batched mesh.',
                source_sha256=inputs,confirmed=confirmed,by_last=results)
    if confirmed:
        report['budget']=plan([r['keep'] for r in results])
    (root/'minimum.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Verified minimum?',confirmed,'(last, K, pending smaller, status)')
    for r in results:print(r['last'],r['keep'],r['shorter_unresolved'],r['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=OUT)
    summarize(p.parse_args().root)
