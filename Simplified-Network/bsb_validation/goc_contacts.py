"""Assign all GoC chemical contacts to ASC sections for the no-gap test."""
from pathlib import Path
import argparse
import numpy as np
import network
from network import layer
import brainstate as bs
from protocol import GRC,GOC,SIM,SPEC,ids_for
from initial_sites import inspect
from streams import read_author


def build(cache,destination):
    import hashlib,h5py
    bs.environ.set(precision=64)
    cells,morph=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
    m,b,apical=inspect(cells[GOC])
    ax=np.array([int(b.index) for b in morph[GOC].branches if b.type=='axon'])
    with np.load(SPEC/'connectivity/golgi_to_golgi.npz') as x:
        links=x['cell_pairs']
        compartments=x['compartment_pairs']
    pre,pre_x=layer._locations(m,compartments[:,0])
    post,post_x=layer._locations(m,compartments[:,1])
    if len(links)!=181476 or not np.isin(pre,ax).all() or not np.isin(post,b[~apical]).all():
        raise ValueError('Unexpected anatomical projection')
    ai=np.array([{int(k):i for i,k in enumerate(ax)}[i] for i in np.unique(pre)])
    axon=ai[np.searchsorted(np.unique(pre),pre)]
    dend=np.searchsorted(b,post)
    assert np.array_equal(ax[axon],pre) and np.array_equal(b[dend],post)
    ids=ids_for(GOC)
    np.testing.assert_array_equal(ids,np.arange(70))
    name='oscillations_4Hz_noGap'
    e,meta=read_author(SIM/'runs/bsb_reference/events'/(name+'.npz'))
    f=cache/meta['file']
    with f.open('rb') as fp:
        if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=meta['published_checksum']:
            raise ValueError('Archive checksum')
    with h5py.File(f,'r') as h:
        v=np.array([h['recorders/soma_voltages/'+str(i)][:3601] for i in ids])
    if not np.all(e[GOC].window(0.,90.).counts()==1) or e[GRC].window(0.,90.).ms.size:
        raise ValueError('Not a single volley')
    assert np.all(np.isin(links.ravel(),ids))
    print('contacts',len(links),'pre branches',len(np.unique(axon)),'post branches',len(np.unique(dend)))
    print('first divergence at',np.flatnonzero(np.ptp(v,axis=0)>0)[0]/40.)
    np.savez_compressed(destination,links=links,axon=axon,dend=dend,pre_x=pre_x,post_x=post_x,
        compartment_pairs=compartments,voltages=v,ids=ids)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    a=p.parse_args()
    build(a.cache,a.destination)
