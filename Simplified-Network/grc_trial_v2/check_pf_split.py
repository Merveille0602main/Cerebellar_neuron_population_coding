"""Independent event alignment and voltage checks for the causal split test."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from plan_pf_replay import edges, AA, PF, OUT, SPEC, MORPH
from protocol import STEPS, DT, ids_for, GRC, GOC, BURST_IDS, pairs

GABA='golgi_to_granule'


def hits(v,threshold=-20.):
    pre=np.vstack([np.full((1,v.shape[1]),-65.),v[:-1]])
    return (pre<threshold)&(v>=threshold)


def shift(events,steps):
    delayed=np.zeros_like(events)
    delayed[steps:]=events[:-steps]
    return delayed


def difference(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype==np.float64
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("Nonfinite data")
    delta=np.abs(a-b)
    timeseries=a.ndim==3 or a.shape[0]==40*STEPS
    trace=delta.reshape(len(delta),-1).max(axis=1) if timeseries else None
    return dict(samples=int(a.size),max_abs=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2))),
                first_step_with_difference=int(np.flatnonzero(trace>0)[0]+1) if timeseries and trace.any() else None,
                first_step_max_abs=float(trace[0]) if timeseries else None,
                reference_peak_abs=float(np.abs(a).max()),
                worst_sample_index=[int(x) for x in np.unravel_index(np.argmax(delta),delta.shape)],
                nonidentical=int(np.count_nonzero(delta)),sha256_a=sha256(a.tobytes()).hexdigest(),
                sha256_b=sha256(b.tobytes()).hexdigest())


def discrete(a,b):
    assert a.shape==b.shape and np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all()
    return dict(reference=int(a.sum()),candidate=int(b.sum()),mismatches=int(np.count_nonzero(a!=b)))


def event_list(a):
    return np.column_stack(np.nonzero(a)).astype(np.int32)


def save_samples(dest,a,b,c,retained,removed,independent):
    x,y=a['soma'][:,removed],c['soma']
    err=np.abs(x-y)
    ix=np.argsort(-err.max(axis=0))[:5]
    np.savez_compressed(dest/'voltage_samples.npz',time_ms=np.arange(1,len(x)+1)*DT,
        ids=c['grc'][ix],paired_soma_mV=x[:,ix],replay_soma_mV=y[:,ix],
        independent_max_error_mV=err[:,independent].max(axis=1),
        core_max_error_mV=np.max(abs(a['soma'][:,retained]-b['soma']),axis=1))


def physiology(ref,cand):
    """Descriptive checks only. These do not replace the pre-set absolute gates."""
    a=hits(ref)
    b=hits(cand)
    t,c=np.nonzero(a)
    out=dict(cells=ref.shape[1],active=int(a.any(axis=0).sum()),
             first_update_nonidentical=int(np.count_nonzero(ref[0]!=cand[0])),
             first_update_max_mV=float(np.max(np.abs(ref[0]-cand[0]))),
             max_mV=float(np.max(np.abs(ref-cand))),
             max_abs_peak_difference_mV=float(np.max(np.abs(ref.max(0)-cand.max(0)))),
             differing_counts=int((a.sum(axis=0)!=b.sum(axis=0)).sum()))
    if np.array_equal(a,b) and len(t):
        def frac(x):
            start=np.where(t==0,-65.,x[t-1,c])
            return (-20.-start)/(x[t,c]-start)
        out['max_interpolated_difference_ms']=float(DT*np.max(np.abs(frac(ref)-frac(cand))))
    return out


def validate(work,dest):
    with np.load(work/'paired.npz') as a,np.load(work/'core.npz') as b,np.load(work/'replay.npz') as c:
        for name in ('core','out','edge','site_index','site_go','site_cv','site_branch',
                     'dt','ms','device','jax','braincell','sha'):
            np.testing.assert_array_equal(a[name],b[name])
            np.testing.assert_array_equal(a[name],c[name])
        assert a['dt']==DT and a['ms']==40
        t=int(a['ms'])*STEPS
        core,out=b['grc'],c['grc']
        np.testing.assert_array_equal(core,a['core'])
        np.testing.assert_array_equal(out,a['out'])
        np.testing.assert_array_equal(a['grc'],np.union1d(core,out))
        senders=np.union1d(pairs(PF)[:,0],pairs(AA)[:,0])
        np.testing.assert_array_equal(out,np.setdiff1d(ids_for(GRC),senders))
        assert len(out)==2935 and np.isin(core,senders).all() and len(core) in (128,len(senders))
        gl=pairs('glomerulus_to_granule')
        inbound=gl[np.isin(gl[:,1],out)]
        activated=pairs('mossy_to_glomerulus')
        stim=activated[np.isin(activated[:,0],BURST_IDS),1]
        extra=np.isin(inbound[:,0],stim).sum()
        assert extra==383 and len(inbound)==11740
        comm,sites=edges(GABA)
        edge=a['edge']
        np.testing.assert_array_equal(edge,np.flatnonzero(np.isin(comm[:,1],out)))
        ids=comm[edge]
        independent=~np.isin(out,ids[:,1])
        assert len(edge)==9160 and independent.sum()==62
        inv=a['site_index']
        np.testing.assert_array_equal(ids[:,0],a['site_go'][inv])
        assert len(np.unique(inv))==len(a['site_go'])
        np.testing.assert_array_equal(a['sha'],sha256(Path(__file__).with_name('pf_split_run.py').read_bytes()).hexdigest())
        spec_hash=sha256()
        for f in [MORPH,SPEC/'manifest.json',*sorted(SPEC.glob('*/*.npz'))]:
            spec_hash.update(f.name.encode())
            spec_hash.update(sha256(f.read_bytes()).digest())
        assert spec_hash.hexdigest()==json.loads((OUT/'pf_split_plan.json').read_text())['spec_sha256']
        signals={}
        arrays={}
        retained=np.searchsorted(a['grc'],core)
        removed=np.searchsorted(a['grc'],out)
        for k in ('soma','calcium','end_v'):
            v=a[k]
            ix=0 if k=='end_v' else 1
            signals['core_'+k]=difference(np.take(v,retained,axis=ix),b[k])
            signals['readout_'+k]=difference(np.take(v,removed,axis=ix),c[k])
        for k in ('golgi','end_go'):signals[k]=difference(a[k],b[k])
        assert a['soma'].shape==(t,len(core)+len(out)) and a['golgi'].shape==(t,70)
        assert a['end_v'].shape==(len(core)+len(out),64) and a['end_go'].shape==(70,317)
        assert a['calcium'].shape==(t,len(core)+len(out),4)
        events={}
        functional={}
        for k in (AA,PF,'terminal'):
            events[k]=discrete(a[k],b[k])
            arrays[k]=event_list(a[k])
            arrays['core_'+k]=event_list(b[k])
        for k,ref,cand in [('core',a['soma'][:,retained],b['soma']),
                           ('replay_GoC',a['soma'][:,removed][:,~independent],c['soma'][:,~independent]),
                           ('independent',a['soma'][:,removed][:,independent],c['soma'][:,independent]),
                           ('GoC',a['golgi'],b['golgi'])]:
            functional[k]=physiology(ref,cand)
            for threshold in [-20.,0.]:
                name=f'{k}_{int(threshold)}mV'
                events[name]=discrete(hits(ref,threshold),hits(cand,threshold))
                arrays[name]=event_list(hits(ref,threshold))
                arrays['split_'+name]=event_list(hits(cand,threshold))
        ca=a['calcium'].sum(axis=0)
        assert (ca>0).all()
        for k,x,y in [('core',b,retained),('readout',c,removed)]:
            rel=np.abs(x['calcium'].sum(axis=0)/ca[y]-1.)
            functional[k+'_claws']=dict(n=int(rel.size),max_relative_calcium_area_error=float(rel.max()))
        expected=shift(a['terminal'],STEPS)[:,inv]
        assert expected.shape==(t,len(edge))
        events['detector_to_receptor']=discrete(expected,a['payload'])
        events['paired_to_replay_receptor']=discrete(a['payload'],c['payload'])
        soma=hits(a['golgi'])[:,np.searchsorted(ids_for(GOC),ids[:,0])]
        controls=dict(late_one_tick=discrete(expected,shift(a['terminal'],STEPS+1)[:,inv]),
                      soma_proxy=discrete(expected,shift(soma,STEPS)))
        arrays.update(receptor=event_list(expected),paired_payload=event_list(a['payload']),
            replay_payload=event_list(c['payload']),independent=independent,contacts=ids,
            compartments=sites[edge],go_ids=ids_for(GOC))
        for route in (AA,PF):
            contact=pairs(route)
            use=np.flatnonzero(np.isin(contact[:,0],core))
            order=np.argsort(contact[use,1],kind='stable')
            arrays[route+'_global_row']=use[order]
            assert len(use)==a[route].shape[1]
        for k in ('core','out','edge','site_index','site_go','site_cv','site_branch'):
            arrays[k]=a[k]
        positive=all(events[k]['reference']>0 for k in (AA,PF,'detector_to_receptor','core_-20mV',
                              'replay_GoC_-20mV','independent_-20mV','GoC_-20mV'))
        exact=all(v['mismatches']==0 for v in events.values())
        limits={'calcium':1.e-12,'voltage':1.e-8}
        close=all(v['max_abs']<=limits['calcium' if k.endswith('calcium') else 'voltage'] for k,v in signals.items())
        passed=positive and exact and close and controls['late_one_tick']['mismatches']>0
        summary=dict(passed=passed,conditions=dict(events_exact=exact,continuous_within_bounds=close,
                all_routes_exercised=positive),limits=limits,units=dict(calcium='mM',voltage='mV'),
            protocol='40 ms from reset, two broad volleys and five separate burst pulses, no BSB warmup',
            dt_ms=DT,steps=t,delivery_steps=STEPS,core_grc=len(core),readout_grc=len(out),goc=70,
            contacts=len(edge),glom=len(inbound),extra_burst_contacts=int(extra),sites=len(a['site_go']),
            first_inhibitory_arrival_zero_based_step=int(np.flatnonzero(expected.any(axis=1))[0]) if expected.any() else None,
            active_sites=int(np.any(a['terminal'],axis=0).sum()),active_contacts=int(np.any(expected,axis=0).sum()),
            active_source_goc=len(np.unique(a['site_go'][np.any(a['terminal'],axis=0)])),
            cross_block_arrivals=int(sum(expected[j:j+STEPS].sum() for j in range(400,t,400))),
            spec_sha256=spec_hash.hexdigest(),runner_sha256=str(a['sha']),jax=str(a['jax']),
            braincell=str(a['braincell']),device=str(a['device']),continuous=signals,events=events,
            negative_controls=controls,descriptive_only=functional,
            exceeded_absolute_bounds=[k for k,v in signals.items() if v['max_abs']>
                limits['calcium' if k.endswith('calcium') else 'voltage']])
        for name,stats in signals.items():
            stats['same_sha256']=stats['sha256_a']==stats['sha256_b']
        summary['events_order']='[zero-based step index, column]. Detector times label the transition. Payload times label the start of the transition.'
        dest.mkdir(exist_ok=True,parents=True)
        save_samples(dest,a,b,c,retained,removed,independent)
    np.savez_compressed(dest/'events.npz',**arrays)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k!='continuous'},indent=2))
    for key,v in signals.items():print(key,v['max_abs'],v['nonidentical'])
    if not passed:raise SystemExit("Causal split did not meet all acceptance criteria")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--dest',type=Path,default=OUT/'split_test')
    a=p.parse_args()
    validate(a.work,a.dest)
