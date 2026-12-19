"""Paired, held-background linear readout for the calibrated network. NumPy only."""
from pathlib import Path
import json, csv, argparse, hashlib, itertools
import numpy as np
import design as d

N, ROWS = len(d.SEEDS), 4 * len(d.SEEDS)
Y = np.tile(np.array([[1,1,1],[-1,1,-1],[-1,-1,1],[1,-1,-1]],float),(N,1))
GROUP = np.repeat(d.SEEDS,4)
CHECK = '190a9c1c02d74dcae7b490faf168a1966be53fb72e29ec8bca8c9a0a94461773'
TOL=1e-9

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def csv_out(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def sources(spec):
    ids={}
    for pop,size in [('mossy_fibers',117),('granule_cell',28615),('glomerulus',2336),('golgi_cell',70)]:
        with np.load(spec/f'populations/{pop}.npz') as z:
            ids[pop]=np.sort(z['source_ids'].astype(np.int64))
            assert len(np.unique(ids[pop]))==len(ids[pop])==size
    def pairs(name):
        with np.load(spec/f'connectivity/{name}.npz') as z:
            return z['cell_pairs'].astype(np.int64)
    gl=pairs('mossy_to_glomerulus')
    gr=pairs('glomerulus_to_granule')
    parent={g:m for m,g in gl}
    np.testing.assert_array_equal(sorted(parent),ids['glomerulus'])
    order=np.argsort(gr[:,1],kind='stable')
    np.testing.assert_array_equal(gr[order,1],np.repeat(ids['granule_cell'],4))
    names=np.array([parent[g] for g in gr[order,0]]).reshape(-1,4)
    assert np.all(np.diff(np.sort(names,axis=1),axis=1)>0)
    indices=np.searchsorted(ids['mossy_fibers'],names)
    np.testing.assert_array_equal(ids['mossy_fibers'][indices],names)
    double=np.column_stack([np.any(names==a,axis=1)&np.any(names==b,axis=1) for a,b in d.PAIRS])
    return ids,gl,indices,double

def counts(z,pref,n,start,stop):
    ix,tick,mask=[z[pref+'_'+key].astype(np.int64) for key in ('ix','at','mask')]
    assert ix.shape==tick.shape==mask.shape and ix.ndim==1 and np.all((ix>=0)&(ix<n))
    assert np.all((tick>start)&(tick<=stop)) and np.all((mask>0)&(mask<16))
    assert np.all(np.diff(tick*n+ix)>0)
    return np.bincount(ix[(mask&2)!=0],minlength=n)

def load_arm(root,arm,ids,gl):
    p=root/arm
    report=read(p/'progress.json')
    assert report['complete'] and tuple(report['done'])==d.SEEDS
    sig=report['signature']
    assert sig['arm']==arm and sig['hashes']['calibration']==CHECK
    assert sig['dt_ms']==0.025 and sig['bits']==64 and report['rows']==633149
    assert report['muted']==([] if arm=='control' else ['golgi_to_granule'])
    assert report['replay_counts']['gr']>0 and report['states']>0
    with np.load(p/'ids.npz') as a:
        for k,v in ids.items():
            np.testing.assert_array_equal(a[k],v)
    mf,gr,go,stats,records=[],[],[],[],[]
    for seed in d.SEEDS:
        log=read(p/f'{seed}.json')
        bg,burst=d.stimulus(seed,ids['mossy_fibers'])
        assert log['seed']==seed and sorted(log['order'])==list(range(4))
        assert log['background']=={str(m):a.tolist() for m,a in bg.items()}
        assert log['burst']==burst.tolist()
        records.append(log)
        with np.load(p/f'{seed}_pre.npz') as z:
            pre_gr=counts(z,'gr',28615,d.T0*40,d.ON).sum()
            pre_go=counts(z,'go',70,d.T0*40,d.ON).sum()
        for c,pair in enumerate(d.PAIRS):
            schedule={m:(np.sort(np.r_[a,burst]) if m in pair else a) for m,a in bg.items()}
            h=hashlib.sha256(json.dumps({k:v.tolist() for k,v in schedule.items()},sort_keys=True).encode()).hexdigest()
            ng=int(np.isin(gl[:,0],pair).sum())
            assert log['delivered'][str(c)]==dict(pair=list(pair),token=h,stimulated_glomeruli=ng)
            events=np.array(sorted((int(t),i) for i,a in enumerate(schedule.values()) for t in a if d.ON<=t<d.END))
            with np.load(p/f'{seed}_{c}.npz') as z:
                np.testing.assert_array_equal(np.c_[z['mf_at'],z['mf_ix']],events)
                x=np.bincount(z['mf_ix'],minlength=117)
                g=counts(z,'gr',28615,d.ON,d.END)
                o=counts(z,'go',70,d.ON,d.END)
            stats.append(dict(arm=arm,seed=seed,condition=c,first=pair[0],second=pair[1],label=int(d.LABELS[c]),
                glomeruli=ng,pre_grc=pre_gr,pre_goc=pre_go,mf=x.sum(),grc=g.sum(),goc=o.sum(),
                active_grc=np.count_nonzero(g)))
            mf.append(x)
            gr.append(g)
            go.append(o)
    x,g,o=[np.asarray(v,float) for v in (mf,gr,go)]
    assert not np.any(np.einsum('i,sij->sj',d.LABELS,x.reshape(N,4,117)))
    return report,x,g,o,stats,records

def weights(x,reg=0.01):
    """Return held-out prediction operator. All centering and scale fitting uses training rows."""
    a=np.asarray(x,float)
    if a.ndim==1:a=a[:,None]
    assert a.shape[0]==ROWS and np.isfinite(a).all()
    k=a @ a.T
    w=np.zeros((ROWS,ROWS))
    for seed in d.SEEDS:
        tr,te=np.flatnonzero(GROUP!=seed),np.flatnonzero(GROUP==seed)
        train=k[np.ix_(tr,tr)]
        test=k[np.ix_(te,tr)]
        mean=train.mean(axis=0,keepdims=True)
        def center(b):
            return b-b.mean(axis=1,keepdims=True)-mean+mean.mean()
        K,B=center(train),center(test)
        scale=np.trace(K)/len(tr)
        if scale>1e-14:
            v=np.linalg.solve(K+reg*scale*np.eye(len(tr)),B.T).T
            w[np.ix_(te,tr)]=v-v.mean(axis=1,keepdims=True)+1/len(tr)
        else:
            w[np.ix_(te,tr)]=1/len(tr)
    return w

def metrics(pred,y):
    signed=pred*y
    return dict(mse=float(np.mean((pred-y)**2)),accuracy=float(np.mean((signed>TOL)+.5*(np.abs(signed)<=TOL))))

def null_test(w):
    # Exhaustively reverse polarity by background, never shuffle individual trials.
    bank=np.array(list(itertools.product([-1.,1.],repeat=N)))
    labs=np.repeat(bank,4,axis=1)*Y[:,0]
    mse=np.mean((labs@w.T-labs)**2,axis=1)
    return dict(polarities=len(bank),as_good=int(np.sum(mse<=mse[-1]+TOL)),
                median_mse=float(np.median(mse)),actual_mse=float(mse[-1]))

def random_readout(g, pool=None, draws=256):
    rng=np.random.default_rng(88109)
    if pool is None:pool=np.arange(g.shape[1])
    chosen=np.stack([rng.choice(pool,117,replace=False) for i in range(draws)])
    scores=np.array([list(metrics(weights(g[:,ix])@Y[:,0],Y[:,0]).values()) for ix in chosen])
    return dict(n=draws,mse_q025_q50_q975=np.quantile(scores[:,0],[.025,.5,.975]).tolist(),
                mean_mse=float(scores[:,0].mean()),mean_accuracy=float(scores[:,1].mean()),
                accuracy_q025_q50_q975=np.quantile(scores[:,1],[.025,.5,.975]).tolist()),scores
def analyze(root,spec,dst):
    ids,gl,src,dual=sources(spec)
    active=dual.any(axis=1)
    assert active.sum()==889 and dual.sum(0).tolist()==[265,292,292,222]
    raw={a:load_arm(root,a,ids,gl) for a in d.ARMS}
    ctrl,off=raw.values()
    assert ctrl[-1]==off[-1] and ctrl[0]['signature']['hashes']==off[0]['signature']['hashes']
    assert ctrl[0]['checkpoint_sha256']!=off[0]['checkpoint_sha256']
    np.testing.assert_array_equal(ctrl[1],off[1])
    mf, gc, ab=ctrl[1],ctrl[2],off[2]
    assert np.all(gc.sum(1)>0) and np.all(ab.sum(1)>0)
    sel=np.searchsorted(ids['mossy_fibers'],d.CHOICES)
    contrasts=mf[:,sel[:,0]]-mf[:,sel[:,1]]
    # The explicit product is a task-aware positive control and not a linear MF model.
    views=dict(MF=mf,GrC=gc,no_grc_gaba=ab,GrC_total=gc.sum(1),GrC_normalized=gc/gc.sum(1)[:,None],
               off_total=ab.sum(1),off_normalized=ab/ab.sum(1)[:,None],MF_product=contrasts.prod(1),
               GrC_remove_global=gc-gc.mean(1)[:,None],GrC_dual=gc[:,active],GrC_other=gc[:,~active],
               anatomical_threshold=((mf[:,src]>0).sum(axis=2)>=2).astype(float))
    dst.mkdir(exist_ok=True,parents=True)
    all_stats=ctrl[4]+off[4]
    csv_out(dst/'trials.csv',all_stats)
    summary=dict(arms={a:t[0] for a,t in raw.items()},seeds=list(d.SEEDS),pairs=d.PAIRS,
                 common_targets=dual.sum(0).tolist(),any_dual=int(active.sum()),readout={},
                 controls={},subsampling={},event_counts={},sensitivity={})
    pred={}
    mse={}
    for name,x in views.items():
        w=weights(x)
        scores=w@Y
        pred[name]=scores[:,0]
        mse[name]=((pred[name]-Y[:,0])**2).reshape(N,4).mean(1)
        r={key:metrics(scores[:,i],Y[:,i]) for i,key in enumerate(('parity','first','second'))}
        summary['readout'][name]=r
        if name in ('GrC','no_grc_gaba','MF','GrC_total'):
            summary['controls'][name]=null_test(w)
            summary['sensitivity'][name]={str(a):metrics(weights(x,a)@Y[:,0],Y[:,0])
                for a in (0.0001,0.001,0.01,0.1,1.0)}
    assert np.max(abs(pred['MF']))<TOL
    pred['MF'][:]=0.
    csv_out(dst/'predictions.csv',[dict(seed=int(GROUP[i]),condition=i%4,label=int(Y[i,0]),
            **{k:float(a[i]) for k,a in pred.items()}) for i in range(ROWS)])
    folds=[]
    gain=mse['MF']-mse['GrC']
    effect=mse['no_grc_gaba']-mse['GrC']
    for i,s in enumerate(d.SEEDS):
        folds.append(dict(seed=s,gain=gain[i],intact_advantage=effect[i],**{k:v[i] for k,v in mse.items()}))
    csv_out(dst/'folds.csv',folds)
    for name,delta in [('gain',gain),('intact_advantage',effect)]:
        summary[name]=dict(mean=float(delta.mean()),minimum=float(delta.min()),maximum=float(delta.max()),
                           positive_seeds=int((delta>TOL).sum()))
    draws={}
    for arm,data in raw.items():
        g,o=data[2:4]
        summary['event_counts'][arm]=dict(mean_grc=float(g.sum(1).mean()),mean_goc=float(o.sum(1).mean()),
            mean_active_grc=float((g>0).sum(1).mean()),by_pair=g.sum(1).reshape(N,4).mean(0).tolist())
        for kind,pool in [('uniform',None),('dual',np.flatnonzero(active))]:
            key=arm+'_'+kind
            summary['subsampling'][key],draws[key]=random_readout(g,pool)
    csv_out(dst/'subsets.csv',[dict(group=k,sample=i,mse=row[0],accuracy=row[1]) for k,draw in draws.items()
                              for i,row in enumerate(draw)])
    np.savez_compressed(dst/'features.npz',mf=mf.astype(np.int16),grc=gc.astype(np.int16),
              no_grc_gaba=ab.astype(np.int16),labels=Y.astype(np.int8),seeds=GROUP,
              sources=src,dual=dual,**ids)
    (dst/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for key,row in summary['readout'].items():
        print(key,row['parity'])
    print('Gain',summary['gain'],'GABA',summary['intact_advantage'])
    return summary

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('--spec',type=Path,default=Path(__file__).resolve().parents[2]/'data/full-v2/spec')
    cli.add_argument('--dst',type=Path,default=Path('results'))
    a=cli.parse_args()
    analyze(a.root,a.spec,a.dst)
