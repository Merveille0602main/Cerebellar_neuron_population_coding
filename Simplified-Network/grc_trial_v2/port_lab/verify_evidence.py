"""Independent checks on portable evidence. Usage: python -B verify_evidence.py."""
from pathlib import Path
import json,csv
from hashlib import sha256
import numpy as np
from score_circuit import events,filehash
from rate_score import read,spikes
from anatomy_rates import load_endpoints,run
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
R=HERE/'results'


def obj(name):return json.loads((R/name).read_text(encoding='utf8'))


def rates():
    ref=spikes(HERE.parent/'results/events_ref.npz')
    n=0
    for folder,prefix,dts in [('rates','quad',[.025,.0125]),('expanded','quad',[.025,.0125]),
                              ('local','localdev',[.025]),('local','localtest',[.025])]:
        report=obj(f'{folder}/{prefix}_report.json')
        assert report['reference']==filehash(HERE.parent/'results/events_ref.npz')
        for dt in dts:
            _,meta=read(R/folder/f'{prefix}_{dt}.json',ref)
            if meta!=report['runs'][str(dt)] or meta['control_mismatch_count']!=0:
                raise ValueError((folder,prefix,dt,'reference mismatch or incorrect grade'))
            n+=meta['control_site_trains']
    cuts,sites,hist=load_endpoints()
    result=obj('anatomy/anatomy.json')
    inputs=SimpleNamespace(primary=R/'rates',additional=R/'expanded')
    assert result['weights']==hist.tolist() and result['count']==len(cuts)
    for dt in [.025,.0125]:
        a,b,c,report=run(inputs,dt,cuts,sites,hist)
        assert result['grids'][str(dt)]==report and len(a)==56 and len(b)==150 and len(c)==20
    return n


def circuit():
    location=R/'circuit/spikes.npz'
    assert filehash(location)==obj('circuit/spikes.json')['sha256']
    with np.load(location,allow_pickle=False) as data:
        assert len(data['grc'])==3063
        core=np.isin(data['grc'],data['core'])
        dt=float(data['dt'])
        d=round(1./dt)
        def raster(m,k):
            for label,mask in [('sending_GrC',core),('readout_GrC',~core),('GoC',slice(None))]:
                if k.startswith(label+'_'):
                    h=int(k.removeprefix(label+'_').removesuffix('mV'))
                    site='golgi' if label=='GoC' else 'soma'
                    return data[f'{m}_{site}_{h}'][:,mask],True
            return data[f'{m}_{k}'],False
        for model in ('control','exact','quad'):
            r=data[f'{model}_terminal']
            payload=data[f'{model}_payload']
            np.testing.assert_array_equal(payload[d:],r[:-d,data['site_index']])
            assert not np.any(payload[:d])
        for model in ('exact','quad'):
            report=obj(f'circuit/{model}_report.json')
            for k,stats in report['events'].items():
                a,cell=raster('control',k)
                b,_=raster(model,k)
                if model=='exact':np.testing.assert_array_equal(a,b)
                rebuilt=events(a,b,dt,cell)
                for key,val in rebuilt.items():
                    if key in ('ref_Hz','trial_Hz','mae_Hz','p95_matched_ms'):
                        if isinstance(val,dict):
                            for field in ('mean','sd'):np.testing.assert_allclose(stats[key][field],val[field])
                        else:np.testing.assert_allclose(stats[key],val)
                    elif val!=stats[key]:raise ValueError((model,k,key,val,stats[key]))
            payload=report['events']['payload']
            hits=[data[f'{m}_terminal'][:,data['site_index']].sum(0) for m in ('control',model)]
            assert int(np.sum(hits[0]!=hits[1]))==payload['including_pending_mismatch_columns']
            assert int(hits[0].sum())-payload['ref']==payload['pending_contact_count'][0]
            assert int(hits[1].sum())-payload['trial']==payload['pending_contact_count'][1]
    return True


def other():
    env=obj('environment.json')
    graph=filehash(R/'local_first.json')
    assert all(v['graph']==graph for v in env['builds'].values())
    n=0
    peak=0.
    for trial in ('dev','challenge'):
        for dt in [.025,.0125]:
            obj1=obj(f'clamp/{trial}_{dt}_clamp.json')
            assert obj1['graph']==graph and sorted(r['keep'] for r in obj1['rows'])==list(range(14))
            n+=sum(r['samples'] for r in obj1['rows'])
            peak=max(peak,max(r['peak_error_pA'] for r in obj1['rows']))
    assert n==29232000 and peak<1.e-7
    for dt in [.025,.0125]:
        r=obj(f'ionic_{dt}.json')
        assert r['graph']==graph and len(r['worst'])==121 and max(r['worst'].values())<1.e-6
    paired={}
    for source in ('paired','port_pairs'):
        m=obj(source+'/report.json')
        assert m['total']==470 and m['passed']==m['total'] and m['detector_events']==m['detector_identical']
        for label,d in m['grades'].items():
            assert d['kernel']['graph_sha256']==graph and d['source_versions_agree']
            assert d['prior_reference']['mismatch_count']==d['prior_reference']['absent']==0
            if source=='port_pairs':
                assert d['kernel']['port_sha256']==env['port'] and d['kernel']['guard_fields']==118
                assert min(d['kernel']['endpoint_histogram'])>0
            with (R/source/(label+'_events.csv')).open() as file:
                rows=list(csv.DictReader(file))
            assert len(rows)==d['n']*21 and all(z['test']==z['ref'] for z in rows)
            assert all(int(z['tick_max'] or 0)==0 for z in rows if z['site']=='aa63' or z['site'].startswith('pf'))
        paired[source]=dict(cases=m['total'],detectors=m['detector_events'])
    return dict(paired=paired,clamp_samples=n,clamp_peak_pA=peak)


def bench():
    r=obj('timing.json')
    a=r['raw_block_s']
    assert all(len(x)==len(r['order']) for x in a.values())
    for k,v in a.items():
        data=r['summary'][k]
        assert sorted(q.index(k) for q in r['order'])==np.repeat(np.arange(len(a)),len(v)//len(a)).tolist()
        if data['valid']:
            np.testing.assert_allclose(np.median(np.array(a['ref'])/v),data['median_paired_speedup'])
            np.testing.assert_allclose(np.median(v)*1000./r['block_steps'],data['median_ms_per_step'])
        else:assert k=='quad'
    return True


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks require Python assertions')
    d=other()
    d.update(control_trains_checked=rates(),circuit=circuit(),timing=bench())
    print('verified',d)
