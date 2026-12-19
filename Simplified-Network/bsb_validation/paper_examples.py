"""Audit independence and the actual interventions in the Figure 5 examples."""
from pathlib import Path
import hashlib
import numpy as np
from analyze import REF,REPORT
from protocol import MF,GRC,GOC,BG,STIM
from sensory import sensory_suite,verify_author_stimulus
from streams import read_author,write_result

COND={'control':('control',(True,True,True)),
      'gabazine':('no_grc_gaba',(False,True,True)),
      'gabazine_nogap':('no_goc_inhibition',(True,False,False))}
PATHWAYS=['golgi_to_granule','golgi_to_golgi','gap_goc']


def fingerprints(ev):
    out={}
    for pop,e in ev.items():
        # Sort by ID and time. Include silent members via the population size.
        order=np.lexsort((e.ms,e.ix))
        h=hashlib.sha256(np.array([e.n],dtype='<i8').tobytes())
        h.update(e.ix[order].astype('<i8').tobytes())
        h.update(e.ms[order].astype('<f8').tobytes())
        out[pop]=h.hexdigest()
    return out


def identity(p):
    ev,m=read_author(p)
    if not m['whole_hash_verified'] or set(ev)!={MF,GRC,GOC}:raise ValueError(str(p))
    return dict(file=m['file'],zenodo=m['zenodo'],published_checksum=m['published_checksum'],
                all_events=fingerprints(ev),
                reported_mf_window=fingerprints({MF:ev[MF].window(BG,STIM+500)})[MF],
                counts={p:len(e.ms) for p,e in ev.items()})


def examples(folder=REF,report=REPORT/'archive',partial=False):
    trials=sorted(folder.glob('results_sensory_burst_*.npz'))
    if not trials or len(trials)>10 or (not partial and len(trials)!=10):
        raise ValueError('Need all ten author runs for the final summary')
    main=[identity(f) for f in trials]
    if len(set(tuple(i['all_events'][p] for p in (MF,GRC,GOC)) for i in main))!=len(trials):
        raise ValueError('Identical author event series, cannot assume distinct trials')
    rows={}
    for suffix,(arm,expected) in COND.items():
        p=folder/f'sensory_burst_{suffix}.npz'
        if not p.exists() and partial:continue
        ev,m=read_author(p)
        if m['zenodo']!=7235095:raise ValueError('Wrong cohort')
        cfg=next(iter(m['config']['simulations'].values()))
        presence=tuple(k in cfg['connection_models'] for k in PATHWAYS)
        if presence!=expected:raise ValueError('Wrong intervention assignment')
        record=identity(p)
        record['intervention']=dict(zip(PATHWAYS,presence))
        rec=verify_author_stimulus(ev,m)
        values,_=sensory_suite([rec],compute_mi=False)
        for k in ('baseline','goc','grc_by_active_dendrites','activated_grc_40ms','four_claws_five_causal_windows'):
            record[k]=values[k]
        record['same_all_events_as']=[item['file'] for item in main if item['all_events']==record['all_events']]
        record['same_mf_window_as']=[item['file'] for item in main if item['reported_mf_window']==record['reported_mf_window']]
        rows[arm]=record
        print(arm,record['activated_grc_40ms']['mean'],record['same_all_events_as'],record['same_mf_window_as'])
    if len(rows)==0:raise ValueError('No verified examples')
    result=dict(complete=len(trials)==10 and len(rows)==3,controls=main,examples=rows,
                distinct_control_backgrounds=len({m['reported_mf_window'] for m in main}),
                example_backgrounds_identical=len({m['reported_mf_window'] for m in rows.values()})==1)
    write_result(report/('example_identity.json' if not partial else 'example_identity_interim.json'),result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    examples(partial=args.partial)
