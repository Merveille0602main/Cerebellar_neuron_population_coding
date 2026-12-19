"""Collect all physical GoC junctions and the two independent reference traces."""
from pathlib import Path
import argparse,hashlib
import h5py
import numpy as np
from network import layer
import brainstate as bs
from protocol import GRC,GOC,SIM,SPEC,ids_for
from initial_sites import inspect
from streams import read_author
from junction import mapped_contacts


def build(cache,destination):
    bs.environ.set(precision=64)
    cells,morph=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
    _,b,_=inspect(cells[GOC])
    endpoints,members,branches,x=mapped_contacts(morph[GOC],SPEC,SIM/'data/morphologies.hdf5')
    assert len(endpoints)==1041 and np.array_equal(members,endpoints[:,:,0])
    if not np.isin(branches,b).all():raise ValueError('Non-dendritic gap')
    dend=np.searchsorted(b,branches)
    np.testing.assert_array_equal(b[dend],branches)
    out=dict(members=members,gap_dend=dend,gap_x=x,endpoints=endpoints)
    ids=ids_for(GOC)
    np.testing.assert_array_equal(ids,np.arange(70))
    for key,name in [('control','oscillations_4Hz'),('no_gap','oscillations_4Hz_noGap')]:
        e,meta=read_author(SIM/'runs/bsb_reference/events'/(name+'.npz'))
        cfg=next(iter(meta['config']['simulations'].values()))
        assert ('gap_goc' in cfg['connection_models'])==(key=='control')
        f=cache/meta['file']
        with f.open('rb') as fp:
            if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=meta['published_checksum']:
                raise ValueError('Archive checksum')
        with h5py.File(f,'r') as h:
            v=np.array([h['recorders/soma_voltages/'+str(i)][:8001] for i in ids])
        assert v.shape==(70,8001)
        if e[GRC].window(0.,200.).ms.size:raise ValueError('Early GrC discharges')
        print(key,v.shape,'reference soma spikes',int(((v[:,:-1]<-20.)&(v[:,1:]>=-20.)).sum()),flush=True)
        out[key]=v
    np.savez_compressed(destination,**out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True)
    a=p.parse_args()
    build(a.cache,a.destination)
