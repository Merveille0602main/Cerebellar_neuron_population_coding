"""Stimulate a single induced feedback motif and inspect all nine receptor readouts.

A connectivity stress test only. Neighbouring Golgi cells and their junction
sites are selected from the same source graph. No synthetic contact is added.
"""
from pathlib import Path
from contextlib import nullcontext
import argparse,time
import numpy as np
from network import layer,bc,u,make
from historical_profile import goc_profile
import junction,brainstate as bs
from braincell.filter import LocsetMask
from braincell.network.event import _resolve_cell_location_cvs
from protocol import GOC,GRC,MF,GL,DT,SPEC,SIM,STEPS,ids_for,pairs
from streams import write_result
import sparse_kinetics,low_memory

STIM=np.array([2.,6.,10.,16.,22.])
STOP=50


def pilot(original):
    def select(contacts):
        pop=original(contacts)
        g=pop[GOC]
        a,b=pairs('gap_goc').T
        if not np.any(np.isin(a,g)&np.isin(b,g)&(a!=b)):
            p=b[np.isin(a,g)&(a!=b)]
            targets,n=np.unique(p,return_counts=True)
            partner=targets[np.argmin(abs(n-3))]
            pop[GOC]=np.unique(np.r_[g,partner])
        return pop
    return select


def install(net,ids):
    cell=net.populations[GOC].cell
    _,members,branches,x=junction.mapped_contacts(cell.morphology,SPEC,SIM/'data/morphologies.hdf5')
    mapped=ids_for(GOC)[members]
    used=np.isin(mapped,ids[GOC]).all(axis=1)
    mapped=mapped[used]
    if not (mapped[:,0]!=mapped[:,1]).any():raise RuntimeError('No cross-cell junction')
    local=np.searchsorted(ids[GOC],mapped)
    ends=[]
    ix=[]
    for side in [0,1]:
        locations=LocsetMask.from_columns(branches[used,side],x[used,side])
        ends.append(bc.mech.JunctionEndpoint(cell,locations,local[:,side]))
        ix.append(_resolve_cell_location_cvs(cell,locations))
    net.connect_junction('live_gap',endpoint=ends[0],
        junction=bc.mech.Junction(params={'g':1.*u.nS},partner=ends[1]))
    cell.record('gap_voltages',bc.observe.state('v'))
    return mapped,local,np.stack(ix,axis=-1)


def assay(mode,out):
    start=time.monotonic()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    active=mode=='candidate'
    context=goc_profile(tonic=True,mf_grc=True,nmda=True) if active else nullcontext()
    with context:
        original=layer._pilot_populations
        try:
            layer._pilot_populations=pilot(original)
            net,ids,meta=make('no_gap',mini=True,init=False)
        finally:layer._pilot_populations=original
        pairs4,loc,cvs=install(net,ids)
        for pop in (MF,GL):net.populations[pop].model.set_times([STIM*u.ms for _ in ids[pop]])
        classes={route.name:[m.__name__ for m in route.mechanisms] for route in layer.ROUTES if route.mechanisms}
        print('inputs',ids,'sites',pairs4,'methods',classes,flush=True)
        read=net.run(dt=DT*u.ms,duration=STOP*u.ms)
    meta.update(gap={'physical_contacts':len(pairs4),'conductance_nS_per_contact':1.},
                id=mode,ids=ids,stimulation_ms=STIM,dt_ms=DT,elapsed_s=time.monotonic()-start,
                receptor_classes=classes,recordings={},soma_spikes_ms={},gap_cells=pairs4,gap_cvs=cvs)
    data={}
    for pop in (GRC,GOC):
        for key,row in read.samples[pop].items():
            if key=='gap_voltages':
                x=np.asarray(row.values.to_decimal(u.mV)).reshape(-1,len(ids[pop]),317)
                v=x[:,loc,cvs]
                # 1 nS times 1 mV gives 1 pA.
                current=v[...,0]-v[...,1]
                data['gap_pA']=current
                meta['gap_max_abs_pA']=float(abs(current).max())
                if not np.isfinite(v).all() or meta['gap_max_abs_pA']<=0:raise ValueError('Inactive junction')
            elif key=='soma_v':
                x=np.asarray(row.values.to_decimal(u.mV)).reshape(-1,len(ids[pop]))
                assert len(x)==STOP*STEPS and np.isfinite(x).all()
                # Native recorder reads the voltage before each transition.
                last=net.populations[pop].cell.V.value[:,0].to_decimal(u.mV)
                x=np.vstack([x,last])
                data[pop+'_mV']=x
                meta['soma_spikes_ms'][pop]=[(np.flatnonzero((y[:-1]<-20)&(y[1:]>=-20))+1)*DT for y in x.T]
            else:
                x=np.asarray(row.values.to_decimal(u.nS)).reshape(STOP*STEPS,-1)
                if not np.isfinite(x).all():raise ValueError('Missing receptor current')
                y=x.sum(axis=1)
                data[key]=y
                hits=np.flatnonzero(y>1.e-9)
                meta['recordings'][key]=dict(n=x.shape[1],activated=int(np.sum(np.max(x,axis=0)>1.e-9)),
                    total_peak_nS=float(y.max()),total_area_nS_ms=float(y.sum()*DT),
                    first_positive_sample_ms=float(hits[0]*DT) if len(hits) else None,min_nS=x.min())
    if len(meta['recordings'])!=9 or sum(x['n'] for x in meta['recordings'].values())!=meta['receptor_rows']:
        raise ValueError('Missing chemical trace: '+str(meta['recordings'].keys()))
    meta['all_chemical_types_active']=all(x['activated']>0 for x in meta['recordings'].values())
    write_result(out.with_suffix('.json'),meta)
    np.savez_compressed(out.with_suffix('.npz'),**data)
    print('soma spikes',meta['soma_spikes_ms'],'all active',meta['all_chemical_types_active'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['baseline','candidate'])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assay(a.mode,a.out)
