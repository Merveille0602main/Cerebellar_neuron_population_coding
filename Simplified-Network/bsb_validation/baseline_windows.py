"""Exploratory baseline correction for the paper's raw 40 ms activity counts.

For each trial retain all 28615 cells in the primary statistic. Compare the
poststimulus count with twelve nonoverlapping 40 ms windows ending at onset.
No fitted baseline, stationary-Poisson assumption or causal attribution.
"""
from pathlib import Path
import argparse,json
import numpy as np
from streams import Events,read_author,read_model,write_result,summary,N
from protocol import SIM,GRC,MF,STIM,SEEDS,ARMS,anatomy

HERE=Path(__file__).resolve().parent
ARCHIVE=SIM/'runs/bsb_reference/events'
STARTS=STIM+40.*np.arange(-12,1)
FILES={'control':'sensory_burst_control','no_grc_gaba':'sensory_burst_gabazine',
       'no_goc_inhibition':'sensory_burst_gabazine_nogap'}


def counts(cell):
    # Open both endpoints, consistently with sensory_suite's main panel.
    return np.stack([cell.window(start,start+40.).counts() for start in STARTS])


def summarize(rows,mask):
    if not np.any(mask):raise ValueError('Empty group')
    z=rows[:,:,mask]
    active=(z>0).sum(axis=2)
    spikes=z.sum(axis=2)
    n=z.shape[-1]
    pre=active[:,:-1].mean(1)
    post=active[:,-1]
    excess=post-pre
    return dict(cells=n,control_windows_by_trial=active[:,:-1],stimulated_by_trial=post,
        baseline_by_trial=pre,excess_by_trial=excess,
        mean_pre=summary(pre),mean_post=summary(post),mean_excess=summary(excess),
        excess_percentage_points=summary(100*excess/n),
        last_window_excess=summary(post-active[:,-2]),
        late_minus_early_pre=summary(active[:,6:12].mean(1)-active[:,:6].mean(1)),
        mean_excess_spike_count=summary(spikes[:,-1]-spikes[:,:-1].mean(1)),
        mean_excess_Hz=summary((spikes[:,-1]-spikes[:,:-1].mean(1))/(.04*n)),
        newly_active_no_pre_spikes=summary(((z[:,-1]>0)&(z[:,:-1].sum(axis=1)==0)).sum(axis=1)))


def group(trains):
    _,drive,inner=anatomy()
    assert all(c.n==N[GRC] for c in trains)
    windows=np.stack([counts(c) for c in trains])
    masks={'all':np.ones(len(drive),bool),'undriven':drive==0,'driven':drive>0}
    masks.update({f'interior_{d}':inner&(drive==d) for d in range(5)})
    items={k:summarize(windows,mask) for k,mask in masks.items()}
    for key in ('stimulated_by_trial','baseline_by_trial','excess_by_trial'):
        np.testing.assert_allclose(items['driven'][key]+items['undriven'][key],items['all'][key],atol=1.e-9)
    return items


def load_trial(p):
    events,meta=read_author(p)
    if not meta['whole_hash_verified']:raise ValueError('Need verified .hdf5')
    from sensory import verify_author_stimulus
    return verify_author_stimulus(events,meta)[GRC]


def reference(partial=False):
    trials=sorted(ARCHIVE.glob('results_sensory_burst_*.npz'))
    if not trials or (not partial and len(trials)!=10):raise ValueError('Need complete cohort')
    result={'control_replicates':group([load_trial(p) for p in trials])}
    labels={}
    for arm,name in FILES.items():
        p=ARCHIVE/(name+'.npz')
        if not p.exists() and partial:continue
        labels[arm]=name
        result['example_'+arm]=group([load_trial(p)])
    if not partial and len(labels)!=3:raise ValueError('Unverified illustration')
    return dict(kind='archive',interim=partial,controls=[p.stem for p in trials],examples=labels,
                pre_start_ms=STARTS[:-1],post_start_ms=STIM,period_ms=40,groups=result)


def model(root,n):
    from paired import contrast
    experiments={}
    common=[]
    for name in ARMS:
        folder=root/name
        r=json.loads((folder/'summary.json').read_text())
        if r['arm']!=name or tuple(r['seed_list'])!=SEEDS:raise ValueError('Changed arms or trials')
        if n==len(SEEDS) and r['phase']!='complete':raise ValueError('Incomplete trial set')
        selected=SEEDS[:n]
        labels=[f'burst_{s}' for s in selected]
        common.append((r['hashes'],[r['sessions'][k]['mf_hash'] for k in labels]))
        experiments[name]=group([read_model(folder/k)[GRC] for k in labels])
    if any(c!=common[0] for c in common):raise ValueError('Mismatched seed, model or schedule')
    paired={}
    for case,ref in [('no_grc_gaba','control'),('no_gap','control'),('no_goc_inhibition','no_gap')]:
        effects={}
        for k in experiments[case]:
            x=experiments[case][k]['excess_by_trial']
            y=experiments[ref][k]['excess_by_trial']
            effects[k]=contrast(x-y)
        paired[case+'_minus_'+ref]=effects
    return dict(kind='model',interim=n!=len(SEEDS),seeds=selected,pre_start_ms=STARTS[:-1],post_start_ms=STIM,
                period_ms=40,groups=experiments,paired_excess=paired,hashes=common[0][0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path)
    p.add_argument('--prefix',type=int,default=len(SEEDS),choices=range(1,len(SEEDS)+1))
    p.add_argument('--partial',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.model and a.partial:p.error('Specify --prefix for the model')
    if not a.model and a.prefix!=len(SEEDS):p.error('--prefix needs --model')
    report=model(a.model,a.prefix) if a.model else reference(a.partial)
    folder=HERE/'results'/('full-v2' if a.model else 'archive')
    path=a.out or folder/('prior_windows_interim.json' if report['interim'] else 'prior_windows.json')
    write_result(path,report)
    for k,v in report['groups'].items():
        print(k,*[round(float(v[pop][m]['mean']),2) for pop in ['all','undriven','driven']
                for m in ['mean_pre','mean_post','mean_excess']])
