"""Check transferred raw files, order controls, main decoding via independent SVD and fold scores."""
import json, csv, hashlib
from pathlib import Path
import numpy as np
import design as d

HERE=Path(__file__).resolve().parent
R=HERE/'results'
RAW=HERE/'raw'
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def verify_manifest(root,name):
    lines=(root/name).read_text().splitlines()
    for line in lines:
        h,f=line.split('  ',1)
        local=(root/f).resolve()
        assert local.is_relative_to(root.resolve())
        assert digest(local)==h,f
    return len(lines)

def verify():
    files=verify_manifest(RAW,'raw.sha256')
    verify_manifest(HERE,'forward.sha256')
    verify_manifest(HERE,'analysis.sha256')
    q=json.loads((R/'summary.json').read_text())
    with (R/'predictions.csv').open(encoding='utf8') as f:
        pred=list(csv.DictReader(f))
    assert len(pred)==40
    y=np.tile([1.,-1.,-1.,1.],10)
    np.testing.assert_array_equal(y,[int(p['label']) for p in pred])
    checked={'raw_files':files,'max_abs_prediction_errors':{},'events':{},'first_ms_paired':True}
    arms={}
    for arm in d.ARMS:
        trials=[]
        rows=[]
        total=0
        for seed in d.SEEDS:
            for c in range(4):
                with np.load(RAW/arm/f'{seed}_{c}.npz') as z:
                    pre=[z[k][z[p+'_at']<=d.ON+40] for p in ('gr','go') for k in (p+'_ix',p+'_at',p+'_mask')]
                    if not c:ref=pre
                    else:
                        for x,b in zip(pre,ref,strict=True):np.testing.assert_array_equal(x,b)
                    gr=np.zeros(28615,dtype=int)
                    np.add.at(gr,z['gr_ix'],(z['gr_mask']//2)%2)
                    total+=int(gr.sum())
                    trials.append(gr)
                    rows.append(np.bincount(z['mf_ix'],minlength=117))
        arms[arm]=np.stack(trials)
        if arm=='control':arms['MF']=np.stack(rows)
        else:np.testing.assert_array_equal(arms['MF'],rows)
        checked['events'][arm]=total
    for arm,mat in arms.items():
        tag='GrC' if arm=='control' else arm
        scores=[]
        for i in range(10):
            take=np.arange(len(y))//4==i
            mean=mat[~take].mean(0)
            X=mat[~take]-mean
            keep=np.any(X!=0,axis=0)
            u,s,vt=np.linalg.svd(X[:,keep],full_matrices=False)
            lam=.01*(X**2).sum()/len(X)
            coef=vt.T@((s/(s*s+lam))*(u.T@y[~take]))
            scores.extend((mat[take]-mean)[:,keep]@coef)
        listed=[float(p[tag]) for p in pred]
        checked['max_abs_prediction_errors'][tag]=float(np.max(np.abs(np.array(scores)-listed)))
        np.testing.assert_allclose(scores,listed,atol=1e-8,rtol=0)
        np.testing.assert_allclose(np.mean((y-scores)**2),q['readout'][tag]['parity']['mse'],atol=1e-8,rtol=0)
    verified=json.dumps(checked,indent=2,allow_nan=False)
    # Keep the archived reference immutable.
    print(verified)
if __name__=='__main__':verify()
