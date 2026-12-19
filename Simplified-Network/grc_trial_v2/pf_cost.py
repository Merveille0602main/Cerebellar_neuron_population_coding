"""Reconstruct timing and PF state counts. No simulation or allocation.

The measured quantity is a complete reporting block, including transfers and
writes. The activity comparison is observational. Neither timing contrasts
nor state counts assign a fraction of whole-network GPU time to the PF.
"""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

HERE=Path(__file__).resolve().parent
SIM=HERE.parent
OUT=HERE/'results'
BASE=SIM/'runs/paired-verification-1218/calibrated-v1-1218a/control'
PREV=SIM/'bsb_validation/results/performance'


def load(f):
    return json.loads(f.read_text(encoding='utf8'))


def stats(values):
    q=np.percentile(values,[10,50,90])
    return dict(n=len(values),p10=float(q[0]),median=float(q[1]),p90=float(q[2]))


def events(label,start):
    with np.load(BASE/label/f'block_{start:05d}.npz',allow_pickle=False) as z:
        assert (int(z['a']),int(z['b']),int(z['every']))==(start,start+100,1)
        return [int(np.count_nonzero(z[key+'_mask']&2)) for key in ('gr','go')]


def main():
    source=BASE/'summary.json'
    run=load(source)
    assert run['phase']=='complete' and run['arm']=='control' and run['bits']==64 and run['dt_ms']==.025
    model=run['model']
    s=run['sessions']
    rest=s['rest']
    stim=[k for k in s if k.startswith('burst_')]
    assert len(stim)==10 and all(v['complete'] for v in s.values())
    blocks=[]
    for k,v in s.items():
        assert len(v['times_s'])*100==v['to']-v['from']
        blocks.extend(v['times_s'])
    assert len(blocks)==260 and list(s)[0]=='quiet'
    def read(label,start):
        g,o=events(label,start)
        return [s[label]['times_s'][(start-s[label]['from'])//100],g,o]
    allrest={t:read('rest',t) for t in range(rest['from'],rest['to'],100)}
    assert np.array_equal(np.sum(list(allrest.values()),axis=0)[1:],rest['spikes_m20'])
    t0=run['background_ms']['rest'][0]
    def group(rows):
        t,g,o=zip(*rows)
        return dict(block_seconds=stats(t),GrC_soma_events=stats(g),GoC_soma_events=stats(o))
    prior=[read(k,5900) for k in stim]
    burst=[read(k,6000) for k in stim]
    timings=dict(source=str(source.relative_to(SIM)),sha256=sha256(source.read_bytes()).hexdigest(),
        device=run['device'],ms_per_block=100,steps_per_block=4000,dt_ms=run['dt_ms'],
        whole_run_seconds=run['elapsed_s'],all_block_seconds=sum(blocks),
        block_s_after_first=stats(blocks[1:]),sensory_trial_total_s=stats([sum(s[k]['times_s']) for k in stim]),
        late_no_drive=group([v for t,v in allrest.items() if t0-1000<=t<t0]),
        rest_4Hz=group([v for t,v in allrest.items() if t>=t0]),
        before_burst=group(prior),burst=group(burst),
        paired_change_pct=stats([100*(b[0]/a[0]-1) for a,b in zip(prior,burst)]))
    support=load(OUT/'taper41x6R5691/protocol_dev_0.025_ref.json')['gate_support']
    opt=load(PREV/'gates_control_optimizer.json')['channels']
    assert [row['columns'] for row in opt]==support['markov']
    assert support['hh']==load(PREV/'gates_control_gate_support.json')
    def count(rows,field):
        total=pf=0
        for r in rows:
            width=len(r[field]) if field=='gates' else r[field]
            total+=width*len(r['columns'])
            pf+=width*sum(14<=i<64 for i in r['columns'])
        return dict(pf=pf,total=total)
    n=model['neurons']['granule_cell']
    counts=dict(GrC=n,PF_cv=50*n,all_cv=sum(model['neurons'][k]*v for k,v in model['n_cv'].items()),
        GrC_Markov_columns=count(opt,'states'),GrC_HH_gates=count(support['hh'],'gates'),
        PF_GoC_contacts=model['contacts']['parallel_fiber_to_golgi'])
    costs={}
    for name in ['benchmark','benchmark_second']:
        trial=load(OUT/(name+'.json'))
        assert trial['n']==2048 and trial['dt_ms']==run['dt_ms']
        q=trial['timings']
        ref=np.array(q['ref']['block_s'])
        for m,y in q.items():
            if m=='ref':continue
            costs[m]=dict(cv=y['n_cv'],PF_cv=y['n_cv']-14,source=name,device=trial['device'],
                  equivalent=load(OUT/m/'confirmation.json')['passed'],
                  paired_saved_pct=stats(100*(1-np.array(y['block_s'])/ref)))
    report=dict(scope="No per-kernel profile. Local GrC timing excludes all synapses and GoCs. "
                "The 5090 timing includes output, not only the GPU scan. Counts are not GPU time.",
                states=counts,calibrated_control=timings,isolated_GrC=costs,
                earlier_full_v2_5090_s_per_100ms=load(PREV/'gates_control_prelude.json')['steady_s_per_100ms'])
    (OUT/'pf_cost.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(counts,timings)


if __name__=='__main__':
    main()
