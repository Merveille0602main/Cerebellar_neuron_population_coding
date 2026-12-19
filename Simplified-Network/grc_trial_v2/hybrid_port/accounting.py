"""Count actual quadratic steps and inspect state bounds, independently of GPU duration."""
import csv,json
import numpy as np
from review import RESULTS,BASE,read,writer

def accounting():
    with (BASE/'results/pf_split_cells.csv').open() as f:
        endpoint={int(r['GrC_ID']):int(r['exact_keep_PF']) for r in csv.DictReader(f)}
    k_all=np.array(list(endpoint.values()))
    hist=np.bincount(k_all[k_all>=0],minlength=14)
    assert len(hist)==14 and hist.sum()==25680
    cuts=np.arange(14)
    weights=hist/hist.sum()
    rows=[]
    bounds=[]
    for f in sorted(RESULTS.glob('stress_*_0.*.json')):
        a=read(f)
        info=a['metadata']
        assert a['cuts']==list(range(14))
        if 'skip_count' not in info:continue
        names=a['case_names']
        used=np.array(info['skip_count'])/a['nsteps']
        assert used.shape==(14,len(names)) and used.min()>=0 and used.max()<=.5
        np.testing.assert_allclose(used.mean(),info['mean_skip'],rtol=0,atol=2e-15)
        events=np.load(f.with_suffix('.npz'))['reference']
        soma=np.bincount(events[events[:,1]==0,0],minlength=len(names))
        cut_scores=np.average(used,weights=weights,axis=0)
        pf_scores=np.average((50.-cuts[:,None])/50*used,weights=weights,axis=0)
        if a['bank']=='archive':
            ids=[int(n.split('_')[-1]) for n in names]
            anatomical=[endpoint[i] for i in ids]
            cut_scores=used[anatomical,np.arange(len(names))]
            pf_scores=cut_scores*(50-np.array(anatomical))/50
        bounds.append(dict(bank=a['bank'],dt=a['dt_ms'],combined=info['combined'],n=info['batch_size'],
            min_concentration=-info['global_batch_max_negative_concentration'],
            min_gate=-info['global_batch_max_negative_gate'],max_gate=info['global_batch_max_gate'],
            max_abs_I6=info['global_batch_max_abs_derived_I6'],min_Ci=info['global_batch_min_calcium']))
        for i,name in enumerate(names):
            rows.append(dict(bank=a['bank'],dt=a['dt_ms'],case=name,soma=int(soma[i]),
                scope='anatomical' if a['bank']=='archive' else 'weighted_by_last_contact',
                fraction_predict=float(cut_scores[i]),fraction_skipped_PF_updates=float(pf_scores[i])))
    writer(RESULTS/'work.csv',rows)
    out=dict(note='Only the per-step decisions are counted. The denominator of avoided PF kinetics is all '
        '50 PF dynamic sites per folded cell per step. Readout and estimation still cost time. '
        'Protocol-bank averages use the original terminal-contact frequencies, except archives with actual cell IDs. '
        'No network speedup follows from this count. State ranges span joint batches at the given stop, not '
        'independent bank estimates. I6 is algebraic and recorded as an absolute value.',bounds=bounds,
        last_contact_counts=hist.tolist(),n_no_output=int((k_all<0).sum()))
    (RESULTS/'work.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':accounting()
