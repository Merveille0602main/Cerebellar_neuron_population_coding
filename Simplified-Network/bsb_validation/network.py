"""Prepare full-v2 with an independent transient initializer, no refitting."""
from pathlib import Path
import sys
from functools import partial
from hashlib import sha256
import numpy as np
from protocol import (SIM,SPEC,DT,END,STEPS,SEED,MF,GL,GRC,GOC,ARMS,REST_INIT,WARM,
                      ids_for,direct_input,plan,pairs,token)

ROOT=SIM.parent
sys.path[:0]=[str(ROOT/'vendor/braincell'),str(ROOT/'src'),str(SIM),
              str(ROOT/'Cerebellar_Temporal_Binding'),str(SIM/'validation_v2')]

import braincell as bc
import brainunit as u
from braincell.filter import LocsetMask
from binned_source import BinnedEventSequence
from junction import NativeJunction
from cerebellar_reproduction import granular_layer as layer

INIT='direct_initializer'


def initializer(net, ids, seed, factory):
    # Config requests AMPA and AMPA_PF on one random dendrite. On the
    # 1.1.2 template only AMPA_PF is available under its literal key.
    # Target choice is seeded once and shared between paired conditions.
    name='initializer_ampa_pf'
    c=net.populations[GOC].cell
    branches=np.array([i for i,b in enumerate(c.morphology.branches) if b.type=='dendrite'])
    assert len(branches)==151
    branch=np.random.default_rng(11502).choice(branches,size=len(ids))
    sites=[LocsetMask.from_columns(np.array([b]),np.array([.5])) for b in branch]
    events=direct_input(seed,ids)
    dev=factory([events[int(i)]*DT*u.ms for i in ids])
    net.add_population(INIT,dev)
    mech=getattr(bc.mech,'SynapseSpec',bc.mech.Synapse)
    ix=np.arange(len(ids))
    c[ix].place(sites,mech('GoCAMPAPF2020',name=name,temperature_celsius=32.))
    target=c.synapses[name]
    np.testing.assert_array_equal(target.population_index,ix)
    net.connect(name,source=dev[ix],synapse=target,delay=0.*u.ms)
    return branch


def make(arm,seed=SEED,mini=False,init=True):
    morph=SIM/'data/morphologies.hdf5'
    if mini:
        ids=layer._pilot_populations(layer._load_contacts(SPEC))
    else:
        ids={k:ids_for(k) for k in (MF,GL,GRC,GOC)}
    p=plan(seed,False,ids[MF])
    gap,muted=ARMS[arm]
    factory=partial(BinnedEventSequence.from_times,dt_ms=DT,duration_ms=END,
                    max_unique_sources=max(len(ids[MF]),len(ids[GOC])))
    net,info=layer.build_granular_layer(SPEC,morph,SIM/'assets/braincell',full=not mini,fold_pf=True,
        muted_routes=muted,mossy_spike_times_ms={i:seq*DT for i,seq in p.items()},
        event_sequence_factory=factory)
    report={'neurons':info['population_counts'],'n_cv':info['control_volumes_per_cell'],
            'receptor_rows':net.connections.n_rows,'muted':list(muted),'gap':None,
            'contacts':{k:v['anatomical_contacts'] for k,v in info['routes'].items()}}
    if not mini:
        if report['receptor_rows']!=623575 or len(ids[GRC])!=28615 or len(ids[GOC])!=70:
            raise RuntimeError("Unexpected network")
        if gap:
            junction=NativeJunction.install(net,net.populations[GOC].cell,SPEC,morph,record_voltage=False)
            report['gap']=junction.metadata()
            report['gap'].pop('current_measurement',None)
    if init:
        report['startup_branches']=initializer(net,ids[GOC],seed,factory).tolist()
    return net,ids,report


def load_input(net,ids,seed,stimulated,mini=False,archived_rest=False):
    p=plan(seed,stimulated,ids[MF],archived_rest=archived_rest)
    if mini:
        p={int(i):np.array([20,180,340],np.int32) for i in ids[MF]}
    parent={int(y):int(x) for x,y in pairs('mossy_to_glomerulus')}
    direct=direct_input(seed,ids[GOC],REST_INIT if archived_rest else WARM) if INIT in net.populations else {}
    schedules={MF:p,GL:{int(i):p[parent[int(i)]] for i in ids[GL]}}
    if direct:
        schedules[INIT]=direct
    for name,table in schedules.items():
        device=net.populations[name].model
        device.set_times([a*DT*u.ms for a in table.values()])
        idx=np.asarray(device._rows.value)
        counts=np.asarray(device._counts.value)[0]
        # Compare each distinct row without creating a glomerulus x time array.
        row_events={}
        for i,a in zip(idx,table.values(),strict=True):
            if i not in row_events:
                at=np.flatnonzero(counts[i])
                row_events[i]=np.repeat(at,counts[i,at])
            if not np.array_equal(row_events[i],a):
                raise ValueError(f'Count-table mismatch in {name}')
    report={'seed':seed,'stimulated':stimulated,'archived_rest':archived_rest,
            'mf_hash':token(p),'init_hash':token(direct),
            'transient_collisions':sum(len(a)-len(np.unique(a)) for a in direct.values())}
    return p,direct,report
