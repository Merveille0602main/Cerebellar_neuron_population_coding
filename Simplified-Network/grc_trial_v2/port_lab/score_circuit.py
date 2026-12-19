"""Score an in-loop subset run. Spike counts and event ticks stay separate."""
import json
import argparse
from pathlib import Path
from hashlib import sha256
import numpy as np


def filehash(path):
    with path.open('rb') as f:
        h=sha256()
        for w in iter(lambda:f.read(1<<20),b''):h.update(w)
    return h.hexdigest()


def hits(v,h):
    x=np.empty_like(v,dtype=bool)
    x[0]=v[0]>=h
    x[1:]=(v[:-1]<h)&(v[1:]>=h)
    return x


def events(x,y,dt,cell=False):
    assert x.shape==y.shape and x.ndim==2 and len(x)>0 and x.shape[1]>0
    a,b=[np.asarray(u,dtype=np.int64).sum(axis=0) for u in (x,y)]
    diff=b-a
    d=dict(columns=len(a),ref=int(a.sum()),trial=int(b.sum()),count_mismatch=int(np.sum(diff!=0)),
        changed_active=int(np.count_nonzero((a>0)!=(b>0))),absolute_count_change=int(np.sum(abs(diff))),
        ticks_differ=int(np.count_nonzero(x!=y)),matched_train_spikes=int(a[a==b].sum()),
        same_grid_events=int(np.sum((x!=0)&(y!=0))))
    if cell:
        d['ref_Hz'],d['trial_Hz']=[dict(mean=float(v.mean()),sd=float(v.std()),sd_convention='population') for v in
             (1000.*a/(len(x)*dt),1000.*b/(len(y)*dt))]
        d['mae_Hz']=float(1000.*np.mean(abs(diff))/(len(x)*dt))
    shifts=[]
    for i in np.flatnonzero((a==b)&(a>0)):
        shifts.extend(abs(np.flatnonzero(x[:,i])-np.flatnonzero(y[:,i])).tolist())
    d['max_matched_ms']=float(dt*max(shifts)) if shifts else None
    d['p95_matched_ms']=float(dt*np.quantile(shifts,.95)) if shifts else None
    for w in (1.,5.,10.):
        steps=round(w/dt)
        assert len(x)%steps==0
        t,u=[q.sum(axis=1,dtype=np.int64).reshape((-1,steps)).sum(axis=1) for q in (x,y)]
        d[f'population_{int(w)}ms']=dict(bins=len(t),absolute_difference=int(np.sum(abs(t-u))),
                           unequal_bins=int(np.sum(t!=u)),max_difference=int(max(abs(t-u))))
    return d


def grade(control,trial):
    with np.load(control,allow_pickle=False) as a,np.load(trial,allow_pickle=False) as b:
        for k in ('grc','core','out','edge','site_index','site_go','site_cv','site_branch','dt','ms',
                  'device','braincell','jax','sha'):np.testing.assert_array_equal(a[k],b[k])
        dt=float(a['dt'])
        assert dt==.025 and int(a['ms'])==40
        core=np.isin(a['grc'],a['core'])
        np.testing.assert_array_equal(core,b['send'])
        assert core.sum()==128 and (~core).sum()==2935
        data={}
        wave={}
        for k in ('ascending_axon_to_golgi','parallel_fiber_to_golgi','terminal','payload'):
            x,y=a[k],b[k]
            assert (x<=1).all() and (y<=1).all()
            data[k]=events(x,y,dt)
            if k=='payload':
                # Report right censoring separately. A scheduled event at tick
                # 1600 is outside the 1600-transition [0,1600) recording.
                shift=round(1./dt)
                arrivals=[]
                for f in (a,b):
                    col=f['terminal'][:,f['site_index']]
                    fulfilled=f['payload'].sum(axis=0,dtype=np.int64)
                    pending=col[-shift:].sum(axis=0,dtype=np.int64)
                    np.testing.assert_array_equal(fulfilled+pending,col.sum(axis=0))
                    arrivals.append(fulfilled+pending)
                data[k]['including_pending_mismatch_columns']=int(np.count_nonzero(arrivals[0]!=arrivals[1]))
                data[k]['pending_contact_count']=[int(v.sum()-u.sum()) for v,u in zip(arrivals,(x,y))]
                indices=np.flatnonzero(x.sum(0)!=y.sum(0))
                def censored(j):
                    site=int(a['site_index'][j])
                    return dict(contact_index=int(j),original_row=int(a['edge'][j]),GoC=int(a['site_go'][site]),
                        cv=int(a['site_cv'][site]),transitions=len(x),delay_steps=shift,
                        terminal_ticks=[np.flatnonzero(f['terminal'][:,site]).tolist() for f in (a,b)],
                        expected_arrival_ticks=[(np.flatnonzero(f['terminal'][:,site])+shift).tolist() for f in (a,b)],
                        observed_arrival_ticks=[np.flatnonzero(u[:,j]).tolist() for u in (x,y)])
                data[k]['boundary_examples']=[censored(j) for j in indices[:6]]
            if k=='terminal':
                # Cross-check a 1 ms delivery shift at every observed GABA receiver.
                for f,trains in ((a,x),(b,y)):
                    delayed=np.zeros_like(trains)
                    shift=round(1./dt)
                    delayed[shift:]=trains[:-shift]
                    np.testing.assert_array_equal(delayed[:,f['site_index']],f['payload'])
        for k in ('soma','golgi','calcium'):
            x,y=a[k],b[k]
            assert np.isfinite(x).all() and np.isfinite(y).all()
            wave[k]=dict(peak_abs=float(np.max(abs(x-y))))
            if k=='calcium':
                wave[k]['peak_relative_auc']=float(np.max(abs(y.sum(0)/x.sum(0)-1.)))
                continue
            masks={'sending_GrC':core,'readout_GrC':~core} if k=='soma' else {'GoC':np.ones(70,bool)}
            for label,mask in masks.items():
                for h in (-20,0):
                    data[f'{label}_{h}mV']=events(hits(x[:,mask],h),hits(y[:,mask],h),dt,True)
        return dict(mode=str(b['mode']),duration_ms=int(a['ms']),dt_ms=dt,events=data,
            all_counts_equal=all(e['count_mismatch']==0 for e in data.values()),
            all_ticks_equal=all(e['ticks_differ']==0 for e in data.values()),
            continuous_diagnostics=wave,GABA_delivery_verified=True,scoring_sha256=filehash(Path(__file__)),
            scope='Single short recurrent stress test. 128 sending GrCs, 2935 readouts, 70 GoCs. '
                  'Terminal detectors and payloads are monitored on 9160 GABA contacts to the readouts. '
                  'Contact counts include fan-out and are not numbers of independent spikes or cells.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',required=True,choices=['exact','quad'])
    a=p.parse_args()
    trial=a.work/f'{a.mode}.npz'
    meta=json.loads((a.out/f'{a.mode}_run.json').read_text())
    assert filehash(a.control)==meta['control_sha256'] and filehash(trial)==meta['candidate_sha256']
    r=grade(a.control,trial)
    r['run']=meta
    print(r['mode'],r['all_counts_equal'],r['all_ticks_equal'])
    for k,d in r['events'].items():print(k,d['ref'],d['trial'],d['count_mismatch'],d['max_matched_ms'])
    (a.out/f'{a.mode}_report.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
