"""Recreate De Schepper et al. Fig. 3c for the two *standard* conditions.
Reference: plots/pop_responses.py at 897eb74e942ce64a90b67090cae0da7e467978f8.
Run with Python 3.11+ and NumPy from this repository. Inputs are read-only.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
REF=ROOT/'runs/bsb_reference'
CAL=ROOT/'runs/paired-verification-1218/calibrated-v1-1218a/control'
sys.path.insert(0,str(ROOT/'bsb_validation'))
from protocol import (GRC,MF,GL,GOC,STIM,STEPS,DT,BURST_IDS,BURST_MS,SEEDS,
                      ids_for,pairs,plan,token,anatomy)
from streams import read_author,from_plan,Events
from sensory import verify_author_stimulus,fit_responses
ids={p:ids_for(p) for p in [MF,GL,GRC,GOC]}
drive=anatomy()[1]
archived={}
with (OUT.parent/'paired/regression.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['arm']=='control' and r['version'] in ('bsb','calibrated'):
            archived[r['version'],r['pop']]=r

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def bsb():
    trials=[];names=[]
    for p in sorted((REF/'events').glob('results_sensory_burst_*.npz')):
        ev,m=read_author(p)
        assert m['whole_hash_verified']
        assert m['config']['cell_types']['granule_cell']['plotting']['color']=='#E62214'
        # Only the background is stored in the author's MF recording.
        t=verify_author_stimulus(ev,m)
        assert len(t[MF].ix)-len(ev[MF].ix)==20
        names.append(dict(id=p.stem,sha256=m['output_sha256']))
        trials.append(t)
    assert len(trials)==10
    return trials,names

def calibrated():
    info=json.loads((CAL/'summary.json').read_text())
    assert info['phase']=='complete' and info['arm']=='control'
    assert info['dt_ms']==DT and info['bits']==64 and info['seed_list']==list(SEEDS)
    assert info['model']['gap'] and not info['model']['muted']
    with np.load(CAL/'members.npz') as m:
        for p,x in ids.items():np.testing.assert_array_equal(m[p],x)
    trials=[];names=[]
    for seed in SEEDS:
        tag='burst_'+str(seed)
        assert info['sessions'][tag]['complete'] and info['sessions'][tag]['stimulated']
        folder=CAL/tag
        inp=json.loads((folder/'input.json').read_text())
        stimuli={int(i):np.array(v,dtype=np.int32) for i,v in inp['mf_ticks'].items()}
        assert token(stimuli)==inp['mf_hash']==token(plan(seed,True))
        assert all(np.isin(np.rint(np.array(BURST_MS)*STEPS),stimuli[i]).all() for i in BURST_IDS)
        # Input tables in the calibrated runs already include all five device spikes.
        t={MF:from_plan(stimuli)}
        arrays={p:[] for p in (GRC,GOC)}
        digest=[]
        # The event convention is (start, end]. Load both blocks to include exactly 6000 ms.
        for a in (5900,6000):
            path=folder/f'block_{a:05d}.npz'
            digest.append(sha(path))
            with np.load(path,allow_pickle=False) as z:
                assert int(z['a'])==a and int(z['b'])==a+100 and int(z['every'])==1
                for p,k in [(GRC,'gr'),(GOC,'go')]:
                    mask=(z[k+'_mask']&2)>0
                    ticks=z[k+'_at'][mask];ix=z[k+'_ix'][mask]
                    assert np.all((ticks>a*STEPS)&(ticks<=(a+100)*STEPS))
                    arrays[p].append((ix,ticks/STEPS))
        for p,records in arrays.items():
            x,y=zip(*records)
            t[p]=Events(np.concatenate(x),np.concatenate(y),len(ids[p]))
        trials.append(t)
        names.append(dict(seed=seed,mf_hash=inp['mf_hash'],blocks_sha256=digest))
    return trials,names

def matrix(route,pre,post):
    # One increment per anatomical record; do not reduce repeated contacts to one edge.
    u,v=pairs(route).T
    i=np.searchsorted(ids[pre],u);j=np.searchsorted(ids[post],v)
    np.testing.assert_array_equal(ids[pre][i],u)
    np.testing.assert_array_equal(ids[post][j],v)
    return i,j

def incoming(arr,m,n):
    i,j=m
    return np.stack([np.bincount(j,weights=x[i],minlength=n) for x in arr])

def ols(X,y):
    co,_,rank,_=np.linalg.lstsq(X-X.mean(0),y-y.mean(),rcond=None)
    assert rank==2
    intercept=y.mean()-X.mean(0)@co
    pred=X@co+intercept
    r2=1.-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)
    return dict(n=len(y),intercept=float(intercept),glomerulus_to_granule=float(co[0]),
                golgi_to_granule=float(co[1]),R2=float(r2)),pred

def assert_previous(name,p,fit):
    for k,v in fit.items():
        key='cells' if k=='n' else k
        np.testing.assert_allclose(v,float(archived[name,p][key]),rtol=1e-10,atol=1e-10)

def points(name,trials,source):
    counts={}
    for p in (GRC,GOC,MF):
        counts[p]=np.stack([np.bincount(t[p].ix[(t[p].ms>=STIM)&(t[p].ms<=STIM+40)],
                               minlength=len(ids[p])) for t in trials])
    relay=matrix('mossy_to_glomerulus',MF,GL)
    np.testing.assert_array_equal(np.sort(relay[1]),np.arange(len(ids[GL])))
    gl=incoming(counts[MF],relay,len(ids[GL]))
    e=incoming(gl,matrix('glomerulus_to_granule',GL,GRC),len(ids[GRC]))
    i=incoming(counts[GOC],matrix('golgi_to_granule',GOC,GRC),len(ids[GRC]))
    X=np.column_stack((e.mean(0),i.mean(0)))
    y=counts[GRC].mean(0)/.040
    allfit,_=ols(X,y)
    assert_previous(name,'granule_cell',allfit)
    # The author's surface spans the input ranges BEFORE the selection.
    limits=X.max(0)
    use=X[:,0]>4
    fit,pred=ols(X[use],y[use])
    assert_previous(name,'grc_fig3c',fit)
    alt=fit_responses(trials)['grc_fig3c']
    np.testing.assert_allclose([fit['R2'],fit['intercept'],fit['glomerulus_to_granule'],fit['golgi_to_granule']],
        [alt['R2'],alt['intercept'],alt['coefficients']['glomerulus_to_granule'],alt['coefficients']['golgi_to_granule']],
        rtol=1.e-10,atol=1.e-10)
    np.testing.assert_array_equal(use,drive>0)
    np.testing.assert_array_equal(np.bincount(drive[use],minlength=5),[0,2361,892,164,6])
    # Surface is evaluated on precisely the author's 100 x 100 mesh.
    surface=np.linspace((0,0),limits,100)
    grid=np.dstack(np.meshgrid(surface[:,0],surface[:,1]))
    plane=(grid.reshape(-1,2)@np.array([fit['glomerulus_to_granule'],fit['golgi_to_granule']])+fit['intercept']).reshape((100,100))
    assert (y>=0).all()
    entries=np.column_stack((ids[GRC][use],drive[use],X[use],y[use],pred,y[use]-pred))
    result=dict(name=name,fit=fit,all_cells=allfit,source=source,window_ms_inclusive=[6000,6040],
        prefilter_input_max=limits.tolist(),response_range_hz=[float(y[use].min()),float(y[use].max())],
        plane_range_hz=[float(plane.min()),float(plane.max())],cell_counts=np.bincount(drive[use])[1:].tolist(),
        checks='Raw cell means, contact-wise accumulation, independent OLS, archived results and IDs agree.')
    print(name,fit,result['prefilter_input_max'],result['response_range_hz'],result['plane_range_hz'])
    return entries,result,dict(x=surface[:,0],y=surface[:,1],plane=plane,
        trial_glom=e[:,use].astype(np.int16),trial_goc=i[:,use].astype(np.int16),
        trial_grc=counts[GRC][:,use].astype(np.int16),points=entries)

if __name__=='__main__':
    data={};summary={};csvrows=[]
    for name,read in [('bsb',bsb),('calibrated',calibrated)]:
        entries,summary[name],record=points(name,*read())
        data.update({name+'_'+k:x for k,x in record.items()})
        for gid,d,e,i,r,p,res in entries:
            csvrows.append([name,int(gid),int(d),f'{e:.1f}',f'{i:.1f}',f'{r:.1f}',f'{p:.8f}',f'{res:.8f}'])
    np.testing.assert_array_equal(data['bsb_points'][:,:2],data['calibrated_points'][:,:2])
    summary['authors_script_sha256']=sha(REF/'plots/pop_responses.py')
    summary['script']='https://github.com/Helveg/deschepper-etal-2022-source/blob/897eb74e942ce64a90b67090cae0da7e467978f8/plots/pop_responses.py'
    summary['same_background_across_models']=False
    (OUT/'fits.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(OUT/'observations.npz',**data)
    with (OUT/'cells.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['dataset','GrC_ID','stimulated_dendrites','mean_Glom_spikes','mean_GoC_spikes',
                    'observed_Hz','OLS_Hz','residual_Hz'])
        w.writerows(csvrows)
