"""Audit real detector separations with saved open-loop spikes. No simulation."""
from collections import defaultdict
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from summarize import events

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
SIM=ROOT.parent
MODEL='taper41x6R5691'
AA='ascending_axon_to_golgi'
PF='parallel_fiber_to_golgi'
GABA='golgi_to_granule'
wiring=json.loads((OUT/f'wiring_{MODEL}.json').read_text())['routes']


def grouped(route,post=False):
    f=SIM/'data/full-v2/spec/connectivity'/(route+'.npz')
    assert sha256(f.read_bytes()).hexdigest()==wiring[route]['table_sha256']
    cells=defaultdict(list)
    with np.load(f,allow_pickle=False) as table:
        side=int(post)
        cp=table['compartment_pairs'][:,side]
        for (a,b),seg in zip(table['cell_pairs'],cp,strict=True):
            owner,peer=(b,a) if post else (a,b)
            cells[int(owner)].append((int(peer),int(seg)))
    return cells


def same_source_stats(groups,location):
    unique_targets=multi_target=multi_seg=multi_position=0
    for rows in groups.values():
        unique_targets+=len(set(g for g,_ in rows))
        multi_target+=len(set(g for g,_ in rows))>1
        multi_seg+=len(set(s for _,s in rows))>1
        multi_position+=len(set(location[s] for _,s in rows))>1
    return dict(unique_pairs=unique_targets,multiple_GoC_targets=multi_target,
                multiple_source_segments=multi_seg,multiple_detector_positions=multi_position)


def span(arr):
    return [float(t) for t in np.percentile(arr,[0,50,100])]


def relative(data,dt,cell,near,far):
    ticks=[]
    times=[]
    for trial in range(10):
        case=f'arc{trial:02d}_{cell}'
        (a,t),(b,v)=[data['archive',dt,case,'pf'+str(s)] for s in (near,far)]
        if len(a)!=len(b):
            raise ValueError(f'Unpaired propagation {case}')
        ticks.extend((b-a).tolist())
        times.extend((v-t).tolist())
    return np.array(ticks),np.array(times)


def main():
    det=json.loads((SIM/'validation_v2/mapping.json').read_text())['cases']['full-v2']['detectors']
    a,p,g=grouped(AA),grouped(PF),grouped(GABA,True)
    assert all(len(set(s for _,s in row))==len(row) for row in g.values())
    assert all(len(set(n for n,_ in row))==len(row) for group in (a,p) for row in group.values())
    z=dict(zip(wiring[PF]['source_segment_ids'],map(int,wiring[PF]['anatomical_z_um']),strict=True))
    assert len(set(map(abs,z.values())))==13
    assert all(wiring[r]['detector_indices_exact'] for r in (AA,PF))
    site_checks={AA:same_source_stats(a,defaultdict(lambda:63)),
                 PF:same_source_stats(p,{s:abs(t) for s,t in z.items()}),
                 GABA:dict(contacts=sum(map(len,g.values())),
                     postsynaptic_segments=wiring[GABA]['unique_segments'],cv_ids=wiring[GABA]['cv_ids'],
                     targets_with_multiple_GoC=sum(len(set(c for c,_ in r))>1 for r in g.values()),
                     duplicated_postsynaptic_claws=0)}
    ref=events(OUT/'events_ref.npz','ref')
    test=events(OUT/MODEL/f'events_{MODEL}.npz',MODEL)
    report=dict(scope="Open-loop GrC outputs. A common chemical delay cancels in differences. "
        "No presynaptic peak to release-amplitude transfer or GoC response inferred.",
        template=MODEL,site_checks=site_checks,baseline_midpoint_checks=det,
        quantiles="minimum, median, maximum",examples={})
    for dt in (.025,.0125):
        ids={int(s.split('_')[1]) for bank,h,s,site in ref if bank=='archive' and h==dt}
        assert len(ids)==15
        n=0
        rel=[]
        shifts=[]
        lost_order=0
        picked=[]
        for cell in sorted(ids):
            endpoints=sorted([(abs(z[sg]),z[sg],go,sg) for go,sg in p[cell]])
            for (u,zu,i,cf),(v,zv,j,cs) in combinations(endpoints,2):
                if u==v:continue
                base,x=relative(ref,dt,cell,u,v)
                cand,y=relative(test,dt,cell,u,v)
                assert len(base)==len(cand)
                n+=1
                rel.extend(base.tolist())
                shifts.extend((cand-base).tolist())
                lost_order+=int(np.count_nonzero((base>0)&(cand<=0)))
                if (cell,u,v) in [(3083,90,110),(24861,10,130)]:
                    assert zu*zv>0
                    picked.append(dict(GrC=cell,GoC_near=i,GoC_far=j,PF_segment_ids=[cf,cs],
                        arm_distances_um=[u,v],n_events=len(x),
                        reference_lag_ticks=span(base),reference_lag_ms=span(base*dt),
                        reference_interpolated_ms=span(x),trial_lag_ticks=span(cand),
                        trial_interpolated_ms=span(y),max_abs_lag_change_ms=float(np.max(abs(y-x))),
                        number_of_changed_discrete_lags=int(np.sum(cand!=base))))
        assert len(picked)==2
        report['examples'][dt]=dict(example_pairs=picked,all_distinct_distance_pairs=n,
            pair_event_comparisons=len(rel),nonzero_reference_lags=int(np.count_nonzero(rel)),
            changed_lags=int(np.count_nonzero(shifts)),worst_abs_change_ticks=int(max(map(abs,shifts))),
            near_first_in_reference=int((np.array(rel)>0).sum()),lost_or_reversed_order=lost_order)
    (OUT/'site_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
