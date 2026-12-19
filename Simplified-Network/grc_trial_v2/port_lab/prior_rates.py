"""Re-score archived electrical trials without editing their original acceptance files."""
import json,csv
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
from rate_score import spikes,write_csv,LABELS
import numpy as np

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/'results'
OUT=HERE/'results'


def csv_rows(f):
    with f.open(encoding='utf8') as h:return list(csv.DictReader(h))


def original():
    table=csv_rows(OUT/'free/cases.csv')
    groups=defaultdict(list)
    for r in table:groups[r['model']].append(r)
    items={}
    for key,group in groups.items():
        valid=[v for v in group if v['count_mismatch'] in ('False','True') and v['trial_soma']!='']
        ok=[x for x in valid if x['ref_soma']==x['trial_soma']]
        items[key]=dict(n=len(group),valid=len(valid),soma_equal=len(ok),
             all_recorded_sites_equal=sum(k['count_mismatch']=='False' for k in valid),
             strict=sum(k['passed']=='True' for k in group),
             n_ref_soma=sum(int(k['ref_soma']) for k in valid),
             n_trial_soma=sum(int(k['trial_soma']) for k in valid),
             max_matched_detector_ms=max((float(k['max_detector_tick_time_error_ms'] or 0.) for k in valid),default=None))
    return items


def old_runs():
    base=spikes(ARCHIVE/'events_ref.npz')
    timing={}
    for f in ARCHIVE.glob('benchmark*.json'):
        info=json.loads(f.read_text())
        for m,t in info['timings'].items():
            if m=='ref':continue
            timing[m]=dict(n=info['n'],device=info['device'],timing_source=f.name,cv=t['n_cv'],
                 ref_ms_per_step=info['timings']['ref']['median_ms_per_step'],
                 ms_per_step=t['median_ms_per_step'],relative=t['median_paired_speed_ratio'])
    out={}
    for folder in sorted(ARCHIVE.glob('taper*')):
        tag=folder.name
        fn=folder/f'events_{tag}.npz'
        if not fn.is_file():continue
        seen=spikes(fn)
        cases=defaultdict(dict)
        for (key,name,site),x in base.items():
            bank,dt,_=key.split('_')
            y=seen[bank+'_'+dt+'_'+tag,name,site]
            cases[bank,dt,name][site]=(len(x),len(y),float(np.max(abs(x-y))*float(dt)) if len(x)==len(y) and len(x) else 0.)
        assert len(cases)==470 and all(set(r)==set(LABELS) for r in cases.values())
        row=csv_rows(ARCHIVE/'summary.csv')
        strict=sum(int(r['passed']) for r in row if r['model']==tag)
        missed=[k for k,v in cases.items() if v['soma'][0]!=v['soma'][1]]
        output=[k for k,v in cases.items() if any(a!=b for label,(a,b,_) in v.items() if label!='soma')]
        out[tag]=dict(n=len(cases),strict=strict,soma_unequal=missed,output_unequal=output,
            both_same=len(cases)-len(set(missed+output)),worst_matched_detector_ms=max(z
               for v in cases.values() for label,(_,_,z) in v.items() if label!='soma'),
            timing=timing.get(tag))
    return out


def example():
    raw=csv_rows(ARCHIVE/'boundary_test/detectors.csv')
    return [dict(model=r['model'],site=r['site'],ms=list(map(float,r['interpolated_ms'].split())),
             ticks=list(map(int,r['poststep_indices'].split()))) for r in raw if r['model'] in ('ref','quadratic_13')
             and r['case']=='step10' and r['site'] in ('soma','aa63','pf250')]


def main():
    results=dict(free=original(),existing=old_runs(),example_step10=example(),
        note='Retrospective rate-first endpoint; previous strict grades preserved. 25 dev cases per port. '
             '470 grid-condition checks per tapered model, with original benchmark hardware and scope. '
             'No new tapered or buffer runs.',
        inputs={str(f.name):sha256(f.read_bytes()).hexdigest() for f in
                [OUT/'free/cases.csv',ARCHIVE/'events_ref.npz',ARCHIVE/'boundary_test/detectors.csv',ARCHIVE/'summary.csv']})
    for key,v in results['existing'].items():print(key,v['strict'],v['both_same'],v['soma_unequal'],v['output_unequal'])
    (OUT/'prior_rates.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
