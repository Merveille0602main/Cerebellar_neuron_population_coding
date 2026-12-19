"""Verify compact split evidence without WSL, GPU, or access to the raw waveforms."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from plan_pf_replay import OUT, AA, PF, edges
from protocol import DT, STEPS, ids_for, pairs, GRC, GOC
from check_pf_split import discrete, shift


def expand(indices, ticks, columns):
    assert indices.ndim==2 and indices.shape[1]==2 and indices.dtype.kind in 'iu'
    assert np.all(indices>=0)
    raster=np.zeros((ticks,columns),dtype=np.uint8)
    raster[tuple(indices.T)]=1
    np.testing.assert_array_equal(np.column_stack(np.nonzero(raster)),indices)
    return raster


def verify(path):
    summary=json.loads((path/'summary.json').read_text())
    assert summary['dt_ms']==DT and summary['delivery_steps']==STEPS
    assert summary['conditions']['events_exact'] and summary['conditions']['all_routes_exercised']
    acceptable=all(row['max_abs']<=summary['limits']['calcium' if key.endswith('calcium') else 'voltage']
                   for key,row in summary['continuous'].items())
    assert summary['conditions']['continuous_within_bounds']==acceptable
    assert summary['passed']==(acceptable and summary['negative_controls']['late_one_tick']['mismatches']>0)
    assert summary['runner_sha256']==sha256(Path(__file__).with_name('pf_split_run.py').read_bytes()).hexdigest()
    t=summary['steps']
    with np.load(path/'events.npz') as data:
        def raster(name,n):
            return expand(data[name],t,n)
        def paired(name,key):
            np.testing.assert_array_equal(data[name],data[key])
            assert len(data[name])==summary['events'][name]['reference']
        np.testing.assert_array_equal(data['go_ids'],ids_for(GOC))
        senders=np.union1d(pairs(AA)[:,0],pairs(PF)[:,0])
        np.testing.assert_array_equal(data['out'],np.setdiff1d(ids_for(GRC),senders))
        assert np.isin(data['core'],senders).all()
        assert len(data['out'])==2935 and data['independent'].sum()==62
        contact,comp=edges('golgi_to_granule')
        keep=np.flatnonzero(np.isin(contact[:,1],data['out']))
        assert len(keep)==9160
        for key,ref in [('edge',keep),('contacts',contact[keep]),('compartments',comp[keep]),
                        ('independent',~np.isin(data['out'],contact[:,1]))]:
            np.testing.assert_array_equal(data[key],ref)
        for k in (AA,PF):
            x=pairs(k)
            a=np.flatnonzero(np.isin(x[:,0],data['core']))
            np.testing.assert_array_equal(data[k+'_global_row'],a[np.argsort(x[a,1],kind='stable')])
            paired(k,'core_'+k)
        paired('terminal','core_terminal')
        for group in ['core','GoC','independent','replay_GoC']:
            for threshold in (-20,0):
                key=f'{group}_{threshold}mV'
                paired(key,'split_'+key)
        site=data['site_index']
        np.testing.assert_array_equal(data['site_go'][site],data['contacts'][:,0])
        detector=raster('terminal',len(data['site_go']))
        expected=shift(detector,STEPS)[:,site]
        assert expected.any()
        for k in ('receptor','paired_payload','replay_payload'):
            np.testing.assert_array_equal(expected,raster(k,len(site)))
        late=shift(detector,STEPS+1)[:,site]
        soma=raster('GoC_-20mV',len(data['go_ids']))[:,np.searchsorted(data['go_ids'],contact[keep,0])]
        assert summary['negative_controls']==dict(late_one_tick=discrete(expected,late),
                                            soma_proxy=discrete(expected,shift(soma,STEPS)))
        assert discrete(expected,late)['mismatches']>0
    print('Verified compact spike and contact event records. Continuous traces require the raw files.')
    print('Overall split acceptance including continuous signals:',summary['passed'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--path',type=Path,default=OUT/'split_test')
    verify(p.parse_args().path)
