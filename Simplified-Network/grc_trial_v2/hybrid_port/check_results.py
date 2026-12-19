"""Recalculate reported numbers without GPU. Supports partial reports in progress."""
import csv,json,argparse,hashlib
from pathlib import Path
import numpy as np
from review import HERE,OLD,RESULTS,BASE,run,digest,read,writer,evaluate,summarize

def validate_development():
    from select_policy import choose
    assert choose(RESULTS/'pilot_dev_0.025.json')==read(HERE/'frozen.json')
    m=read(RESULTS/'pilot_dev_0.025.json')
    comparison={}
    for name in m['policies']:
        a=[m['groups'][f'{name}_{k}'] for k in m['cuts']]
        comparison[name]=dict(n=sum(x['n'] for x in a),strict=sum(x['n_passed'] for x in a),
            soma_and_output_count=sum(x['n_count_ok'] for x in a),shifts=sum(x['shifted_detector_events'] for x in a),
            max_error_ms=max(x['maxima']['max_event_error_ms'] or 0. for x in a),
            mean_skip=float(np.mean([x['mean_skip'] for x in a])))
    assert comparison['off']['strict']==125 and comparison['off']['shifts']==0
    return comparison

def current():
    d=read(RESULTS/'current.json')
    assert d['events_record']==digest(RESULTS/'stress_archive_0.025.json')
    assert d['rows_sha256']==digest(RESULTS/'current.csv') and d['example_sha256']==digest(RESULTS/'current_3074.npz')
    with (RESULTS/'current.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==150 and d['samples']==1800000
    with np.load(RESULTS/'current_3074.npz',allow_pickle=False) as z:
        for k in ('quad','hybrid'):
            e=z[k]-z['exact']
            np.testing.assert_allclose(np.sqrt(np.mean(e*e)),d['example'][k+'_rms_pA'])
            np.testing.assert_allclose(np.max(abs(e)),d['example'][k+'_peak_pA'])
            np.testing.assert_allclose(np.mean([float(r[k+'_rms_pA'])**2 for r in rows])**.5,d[k]['rms_pA'])
            np.testing.assert_allclose(max(float(r[k+'_peak_pA']) for r in rows),d[k]['peak_pA'])
    return {k:d[k] for k in ['hybrid','quad']}

def check_loop(name):
    m=read(RESULTS/(name+'.json'))
    assert m['events_sha256']==digest(RESULTS/(name+'.npz'))
    quiet=name.startswith('quiet')
    v=m['comparison'] if quiet else m
    f=RESULTS/'quiet_port.npz' if quiet else OLD/'circuit/spikes.npz'
    if quiet:
        r=read(RESULTS/'quiet_port.json')
        assert r['drive']==m['drive'] and r['script']==m['script'] and digest(f)==r['events_sha256']
    with np.load(f,allow_pickle=False) as x,np.load(RESULTS/(name+'.npz'),allow_pickle=False) as y:
        for k in ('grc','core','out','site_index','site_go','site_cv','site_branch','edge','dt','ms'):
            np.testing.assert_array_equal(x[k],y[k])
        send=np.isin(x['grc'],x['core'])
        assert send.sum()==128 and (~send).sum()==2935
        np.testing.assert_array_equal(send,y['send'])
        prefix='' if quiet else 'control_'
        rows={}
        for route in ['ascending_axon_to_golgi','parallel_fiber_to_golgi','terminal','payload']:
            rows[route]=(x[prefix+route],y[route])
        for level in (-20,0):
            for label,mask in [('sending_GrC',send),('readout_GrC',~send)]:
                z='soma_'+str(level)
                rows[f'{label}_{level}mV']=(x[prefix+z][:,mask],y[z][:,mask])
            z='golgi_'+str(level)
            rows[f'GoC_{level}mV']=(x[prefix+z],y[z])
        for tag,(a,b) in rows.items():
            stat=v['events'][tag]
            assert a.shape==b.shape and int(a.sum())==stat['ref'] and int(b.sum())==stat['trial']
            assert np.count_nonzero(a!=b)==stat['ticks_differ']
            assert np.sum(a.sum(axis=0)!=b.sum(axis=0))==stat['count_mismatch']
        delay=round(1./float(y['dt']))
        for data,tag in ((x,prefix),(y,'')):
            tr=data[tag+'terminal']
            expected=np.zeros_like(tr)
            expected[delay:]=tr[:-delay]
            np.testing.assert_array_equal(expected[:,y['site_index']],data[tag+'payload'])
        used=y['skip'][:,send].astype(bool)
        later=(np.cumsum(used,axis=0)>0)&~used&y['soma_-20'][:,send].astype(bool)
        assert int(used.any(axis=0).sum())==m['any_sender_prediction']
        if quiet:assert int(later.any(axis=0).sum())==m['predicted_then_spiked']
        return dict(senders_ever_used=m['any_sender_prediction'],senders_then_spiked=int(later.any(axis=0).sum()),
            usage_senders=float(used.mean()),same_counts=all(v['events'][key]['count_mismatch']==0 for key in rows),
            same_ticks=all(v['events'][key]['ticks_differ']==0 for key in rows),
            observed={key:[int(a.sum()),int(b.sum())] for key,(a,b) in rows.items()})

def check_time():
    m=read(RESULTS/'speed.json')
    assert digest(RESULTS/'speed.npz')==m['counts_sha256'] and digest(HERE/'frozen.json')==m['frozen']
    output={}
    with np.load(RESULTS/'speed.npz') as z:
        for j,r in enumerate(m['stages']):
            t={key:np.asarray(s[j][m['warm']:]) for key,s in m['seconds'].items()}
            stats={}
            for key,d in r['summary'].items():
                assert len(t[key])==m['nblocks'] and np.all(t[key]>0)
                if not d['valid']:continue
                np.testing.assert_allclose(np.median(t[key])*1000/m['block'],d['ms_per_step'])
                np.testing.assert_allclose(np.median(t['ref']/t[key]),d['speed_vs_ref'])
                np.testing.assert_allclose(np.median(t['port']/t[key]),d['speed_vs_port'])
                assert d['soma']==int(z[key][j].sum())
                assert d['count_changed']==int(np.sum(z[key][j]!=z['ref'][j]))
                stats[key]=d
            output[r['name']]=dict(metrics=stats,usage=r['skip_fraction'])
    return output

def compare_predictor(files):
    comparisons=[]
    for key in files:
        alt=read(key)
        full=RESULTS/key.name.replace('nopredictor_','stress_')
        orig=read(full)
        for attr in ('bank','dt_ms','inputs','reference','case_names','nsteps'):
            assert alt[attr]==orig[attr]
        def settings(record):
            p=record['metadata']['policy']
            if isinstance(p,dict):
                assert len(p)==1
                p=next(iter(p.values()))
            return p
        a0,a1=settings(alt),settings(orig)
        assert a0[:-1]==a1[:-1] and (a0[-1],a1[-1])==(3,1)
        def grab(source):
            with source.with_suffix('.csv').open() as f:
                return {(int(d['keep']),d['case']):d for d in csv.DictReader(f)}
        a,b=grab(full),grab(key)
        assert len(b)==len(alt['cuts'])*len(alt['case_names']) and set(b)<=set(a)
        with np.load(key.with_suffix('.npz')) as e,np.load(full.with_suffix('.npz')) as v:
            np.testing.assert_array_equal(v['reference'],e['reference'])
            for k in alt['cuts']:
                same=np.array_equal(v['k'+str(k)],e['k'+str(k)])
                for name in orig['case_names']:
                    j=k,name
                    x,y=a[j],b[j]
                    comparisons.append(dict(bank=alt['bank'],keep=k,case=name,with_strict=x['passed'],
                        without_strict=y['passed'],with_shifted=int(x['shifted_detector_events']),
                        without_shifted=int(y['shifted_detector_events']),
                        with_max_ms=float(x['max_event_error_ms'] or 0.),
                        without_max_ms=float(y['max_event_error_ms'] or 0.),
                        same_all_trains_on_cut=same))
    writer(RESULTS/'predictor_comparison.csv',comparisons)
    return dict(n=len(comparisons),with_passed=sum(o['with_strict']=='True' for o in comparisons),
        without_passed=sum(o['without_strict']=='True' for o in comparisons),
        with_max_ms=max(o['with_max_ms'] for o in comparisons),
        without_max_ms=max(o['without_max_ms'] for o in comparisons),
        with_shifted=sum(o['with_shifted'] for o in comparisons),
        without_shifted=sum(o['without_shifted'] for o in comparisons),
        all_sites_all_ticks_equal_between_methods=all(o['same_all_trains_on_cut'] for o in comparisons))

def check_execution():
    m=read(RESULTS/'execution.json')
    assert m['sha256']==digest(RESULTS/'execution.npz')
    with np.load(RESULTS/'execution.npz') as z:
        for j,name in enumerate(('active','recovery','sparse')):
            tm={k:np.asarray(rows[j][m['warmup']:]) for k,rows in m['seconds'].items()}
            for k,d in m['summary'][name].items():
                assert np.all(tm[k]>0) and len(tm[k])==m['blocks']
                np.testing.assert_allclose(d['ms_per_step'],np.median(tm[k])*1000/m['block'])
                np.testing.assert_allclose(d['relative_to_port3'],np.median(tm['port3']/tm[k]))
                assert d['soma']==int(z[k][j].sum())
                assert d['unequal_count_cells']==int(np.count_nonzero(z[k][j]!=z['port1'][j]))
    return m['summary']

def validate(complete=False):
    m=run()
    more={}
    more['development']=validate_development()
    more['current']=current()
    for key in ['hybrid_s3_all','quiet_hybrid','quiet_fast']:
        if (RESULTS/(key+'.json')).exists():more[key]=check_loop(key)
    if (RESULTS/'speed.json').exists():more['timing']=check_time()
    ablate=[]
    with (BASE/'results/pf_split_cells.csv').open() as f:anatomy={int(r['GrC_ID']):int(r['exact_keep_PF']) for r in csv.DictReader(f)}
    for file in sorted(RESULTS.glob('nopredictor_*.json')):
        ablate.append(evaluate(file,anatomy,[]))
    if ablate:more['no_predictor']={'banks':ablate,'all':summarize(ablate),
          'paired':compare_predictor(sorted(RESULTS.glob('nopredictor_*.json')))}
    if (RESULTS/'execution.json').exists():more['execution']=check_execution()
    fast=[]
    for file in sorted(RESULTS.glob('fast_*_0.*.json')):
        base=RESULTS/file.name.replace('fast_','stress_')
        a,b=read(file),read(base)
        assert a['metadata']['kernel']['scan_unroll']==3
        assert a['metadata']['kernel']['ffi_alias']=='oldest_snapshot_to_next_state'
        for attr in ('bank','dt_ms','cuts','inputs','reference','case_names','nsteps'):
            assert a[attr]==b[attr]
        assert a['metadata']['policy']==next(iter(read(HERE/'frozen.json')['policies'].values()))
        entry=evaluate(file,anatomy,[])
        with np.load(file.with_suffix('.npz')) as v,np.load(base.with_suffix('.npz')) as w:
            assert set(v.files)==set(w.files)
            np.testing.assert_array_equal(v['reference'],w['reference'])
            entry['all_ticks_same_as_standard_mixed_run']=all(np.array_equal(v[tag],w[tag]) for tag in v.files)
        fast.append(entry)
    if fast:more['fast']=dict(banks=fast,summary=summarize(fast))
    if complete:
        assert m['historical']['comparisons']==6580 and len(m['anatomy'])==2
        assert m['new']['comparisons']==2310
        assert all(key in more for key in ('timing','execution','quiet_hybrid','quiet_fast','hybrid_s3_all'))
        assert more['fast']['summary']['comparisons']==8890
        assert more['no_predictor']['paired']['n']==1540
    (RESULTS/'cross_checks.json').write_text(json.dumps(more,allow_nan=False,indent=2)+'\n')
    return m,more

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--complete',action='store_true')
    d,more=validate(p.parse_args().complete)
    print('reviewed',d['historical'],d['new'],list(more))
