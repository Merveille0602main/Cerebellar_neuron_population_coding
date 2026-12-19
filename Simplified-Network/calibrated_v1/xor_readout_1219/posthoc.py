"""Exploratory only, added after observing the primary results. No new forward runs."""
import json
from pathlib import Path
import numpy as np
from analyze import csv_out,weights,metrics,Y

def main():
    p=Path(__file__).resolve().parent/'results'
    with np.load(p/'features.npz') as z:
        g=z['grc'].astype(float)
        off=z['no_grc_gaba'].astype(int)
        marked=z['dual'].any(axis=1)
        np.testing.assert_array_equal(z['labels'],Y)
    assert np.all(off.sum(1)>g.sum(1))
    assert marked.sum()==889
    frozen=json.loads((p/'summary.json').read_text())['readout']
    trials=[np.repeat(np.arange(len(row)),row) for row in off]
    targets=g.sum(axis=1).astype(int)
    def score(x):
        return metrics(weights(x)@Y[:,0],Y[:,0])
    draws=256
    rng=np.random.default_rng(19122026)
    thin_rng=np.random.default_rng(19122027)
    rows=[]
    for i in range(draws):
        ix=rng.choice(g.shape[1],marked.sum(),replace=False)
        cut=g.copy()
        cut[:,ix]=0.
        thin=np.stack([np.bincount(thin_rng.choice(spikes,target,replace=False),
                                    minlength=g.shape[1]) for spikes,target in zip(trials,targets,strict=True)])
        np.testing.assert_array_equal(thin.sum(1),targets)
        assert np.all(thin<=off)
        for label,mat in [('remove_random_889',cut),('read_random_889',g[:,ix]),('off_matched_total',thin)]:
            rows.append(dict(draw=i,control=label,**score(mat)))
    out={'draws':draws,'prespecified':False,'targets':'paired intact GrC total for each trial',
         'minimum_difference_before_thinning':int((off.sum(1)-targets).min())}
    for label in sorted({r['control'] for r in rows}):
        r=[z for z in rows if z['control']==label]
        out[label]={k:np.quantile([z[k] for z in r],[.025,.5,.975]).tolist() for k in ('mse','accuracy')}
    for k in ('GrC','GrC_dual','GrC_other','no_grc_gaba'):out[k]=frozen[k]['parity']
    csv_out(p/'posthoc.csv',rows)
    (p/'posthoc.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
