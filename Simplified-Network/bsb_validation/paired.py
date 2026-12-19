"""Descriptive effects across independent input realizations on a fixed graph."""
from itertools import product
import json
import numpy as np
from streams import summary,write_result
from protocol import SEEDS,ARMS


def contrast(delta,seed=4401):
    a=np.asarray(delta,dtype=float)
    a=a[np.isfinite(a)]
    r=dict(summary(a),deltas=a.tolist())
    if len(a)>1:
        # This re-samples inputs, not cells, contacts or individual spikes.
        rng=np.random.default_rng(seed)
        means=rng.choice(a,(20000,len(a)),replace=True).mean(axis=1)
        r['bootstrap_percentiles_2p5_97p5']=np.percentile(means,[2.5,97.5]).tolist()
        # An exploratory sign-randomization diagnostic, conditional on
        # exchangeability of paired arm labels. No claims across endpoints.
        signs=np.array(list(product([-1.,1.],repeat=len(a))))
        r['two_sided_sign_permutation']=float(np.mean(np.abs(signs@a)>=abs(a.sum())-1.e-10))
    return r


def paired_report(folder,seeds=SEEDS):
    if not seeds or tuple(seeds)!=SEEDS[:len(seeds)]:raise ValueError('Need a contiguous prespecified prefix')
    values={arm:json.loads((folder/f'burst_{arm}.json').read_text()) for arm in ARMS}
    comparisons={}
    for treatment,reference in [('no_grc_gaba','control'),('no_gap','control'),
                                ('no_goc_inhibition','control'),('no_goc_inhibition','no_gap')]:
        a,b=[values[k]['activity_by_trial'] for k in (treatment,reference)]
        if len(a)!=len(seeds) or len(b)!=len(seeds):raise ValueError('Incomplete pairs')
        for name in (treatment,reference):
            if tuple(values[name]['seeds'])!=tuple(seeds):raise ValueError('Mismatched seeds')
        comp={}
        for key in a[0]:
            diff=np.array([x[key] for x in a],float)-np.array([x[key] for x in b],float)
            comp[key]=dict(contrast(diff),valid_seeds=[s for s,x in zip(seeds,diff,strict=True) if np.isfinite(x)])
        comparisons[treatment+'_minus_'+reference]=comp
    write_result(folder/'paired_effects.json',dict(unit='paired input seed, one fixed network',seeds=seeds,
          interim=len(seeds)!=len(SEEDS),
          bootstrap_seed=4401,bootstrap_draws=20000,comparisons=comparisons))
