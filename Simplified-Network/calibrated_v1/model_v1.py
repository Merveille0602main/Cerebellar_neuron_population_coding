"""Process-local full-v2 candidate. The baseline builder is never edited.

External MF and initializer schedules remain byte comparable to the control.
The initializer eligibility rule is postsynaptic. The stimulus device has
separate state on existing contacts and is silent in the resting protocol.
"""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from functools import partial
import json
import numpy as np
import network
from network import layer,bc,u,BinnedEventSequence,LocsetMask
from protocol import SIM,SPEC,DT,END,GL,GRC,GOC,MF,SEED,STEPS,BURST_IDS,BURST_MS,pairs
import historical_profile as history
import dbbs_candidate as dbbs
from braincell.mech import register_synapse
import jax.numpy as jnp
from cerebellar_reproduction import paper_synapses as syn
from lagged_gap import stamp,endpoints

STIM_GL='stimulus_device'

class _Bounded:
    # Keep the published facilitation unchanged wherever it is physically valid.
    def _facilitate(self,u_decay):
        return jnp.clip(super()._facilitate(u_decay),0.,1.)

@register_synapse("CappedAMPAPF")
class CappedAMPAPF(_Bounded,syn.GoCAMPAPF2020):pass

@register_synapse("CappedAMPAAA")
class CappedAMPAAA(_Bounded,syn.GoCAMPA_AA2020):pass

HERE=Path(__file__).resolve().parent
SITES=json.loads((Path(network.__file__).parent/'initial_sites.json').read_text())
DEFAULTS=dict(tonic=True,mf_grc=True,nmda=True,goc_gaba='mod_default',
              chem_center=True,gap_center=True,lag=True,split=True,apical=True,bounded=True,
              goc_gaba_readout_steps=1)


def phase_aware(original,steps):
    """Fold one numerical phase into the GoC chemical delivery ring only.

    Archived GABA.0 reads the current from the previous receptor state.
    Its release history uses elapsed time only. Delaying all arrivals at the
    same site by one tick gives this current phase without changing ISIs.
    Synaptic transmission is 1 ms. At dt=.025 ms the effective ring is 41 ticks.
    """
    if steps not in (0,1):raise ValueError('Invalid GABA.0 readout phase')
    def connect(net,route,*a,**kw):
        if not steps or route.name!='golgi_to_golgi':
            return original(net,route,*a,**kw)
        old=layer.CHEMICAL_DELAY
        try:
            layer.CHEMICAL_DELAY=(1.+steps*DT)*u.ms
            return original(net,route,*a,**kw)
        finally:
            layer.CHEMICAL_DELAY=old
    return connect


def attach_gap(net, key='gap_goc'):
    """NEURON parallel transfer timing at dt=0.025 ms, including same-node pairs."""
    import braincell.network._junctions as jn
    import braincell.quad._staggered as st
    import jax.numpy as jnp
    batch=net._junctions[key]
    cell=net.populations[GOC].cell
    count=cell.pop_size[0]
    members,cvs=[np.column_stack(a) for a in zip(jn._endpoint_rows(batch.left,count),
                                                jn._endpoint_rows(batch.right,count),strict=True)]
    g=np.asarray(batch.conductance_ns)
    same=(members[:,0]==members[:,1])&(cvs[:,0]==cvs[:,1])
    if key=='gap_goc' and (count!=70 or len(g)!=1041 or same.sum()!=4 or not np.all(g==1.)):
        raise ValueError('Unexpected section-centred gap topology')
    i,j,peer,pj,gs=endpoints(members,cvs,g)
    def advance(self,populations,t,dt):
        if self.left.size!=len(g)-same.sum() or populations[GOC].cell is not cell:
            raise RuntimeError('Junction population mismatch')
        cell.cache_ion_total_currents(cell.V.value)
        src,num,shape=st._prepare_dhs_voltage_system(cell,t,dt)
        row=src.dynamic_rows_np[j]
        cap=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
        scale=jnp.broadcast_to(cap,shape).reshape((-1,src.n_point))[i,row]
        diag,rhs=stamp(cell.V.value.to_decimal(u.mV),dt.to_decimal(u.ms),scale,
                       u.get_mantissa(num.diags),num.solves.to_decimal(u.mV),i,row,peer,pj,gs)
        return {GOC:st._solve_dhs_voltage_system(src,replace(num,diags=diag,solves=u.Quantity(rhs,u.mV)),shape)}
    jn.JunctionSolve.advance=advance
    return int(same.sum())


def extra_inputs(net,ids):
    """Duplicate only the device states for the four stimulated MFs."""
    cells={k:net.populations[k].cell for k in (GRC,GOC)}
    shape=SIM/'data/morphologies.hdf5'
    mapping={GRC:layer._folded_mapping(shape,cells[GRC].morphology),
             GOC:layer.build_morphology_mapping(shape,'GolgiCell',cells[GOC].morphology)}
    gl=pairs('mossy_to_glomerulus')
    src=np.intersect1d(ids[GL],gl[np.isin(gl[:,0],BURST_IDS),1])
    if not len(src):return 0
    device=BinnedEventSequence.from_times([np.array([])*u.ms for _ in src],
                                          dt_ms=DT,duration_ms=END,max_unique_sources=2)
    relay=net.add_population(STIM_GL,device)
    contacts=layer._load_contacts(SPEC)
    total=0
    for route in layer.ROUTES:
        if route.pre!=GL or not route.mechanisms:continue
        x=contacts[route.name]
        select=np.isin(x.cells[:,0],src)&np.isin(x.cells[:,1],ids[route.post])
        if not select.any(): continue
        view=layer.Contacts(x.cells[select],x.compartments[select])
        dup=replace(route,name='burst_'+route.name)
        placed=layer._place_route(relay,cells,mapping,{**ids,GL:src},dup,view,
            temperature_celsius=32.,receiver_mode='contact',grc_gaba_scales=None)
        layer._connect_route(net,dup,placed,record_synapses=False)
        total+=int(select.sum())*len(route.mechanisms)
    return total


def set_checked(device, schedules):
    device.set_times([a*DT*u.ms for a in schedules])
    idx=np.array(device._rows.value)
    counts=np.array(device._counts.value)[0]
    seen={}
    for i,a in zip(idx,schedules,strict=True):
        if i not in seen:
            nz=np.flatnonzero(counts[i])
            seen[i]=np.repeat(nz,counts[i,nz])
        np.testing.assert_array_equal(seen[i],a)


def split_stimulus(net,ids,p,stimulated):
    if STIM_GL not in net.populations:return
    parent={int(j):int(i) for i,j in pairs('mossy_to_glomerulus')}
    burst=np.rint(np.array(BURST_MS)*STEPS).astype(np.int32) if stimulated else np.empty(0,np.int32)
    target=[g for g in ids[GL] if parent[int(g)] in BURST_IDS]
    bg={}
    for m,a in p.items():
        if m in BURST_IDS:
            bg[m]=a[~np.isin(a,burst)]
            np.testing.assert_array_equal(np.sort(np.r_[bg[m],burst]),a)
        else:bg[m]=a
    set_checked(net.populations[GL].model,[bg[parent[int(g)]] for g in ids[GL]])
    set_checked(net.populations[STIM_GL].model,[burst]*len(target))


def initializer(net,ids,seed,factory,apical,bounded):
    c=net.populations[GOC].cell
    branches=np.array([i for i,b in enumerate(c.morphology.branches) if b.type=='dendrite'])
    draw=np.random.default_rng(11502).choice(branches,size=len(ids))
    if len(ids)==70:
        np.testing.assert_array_equal(ids,SITES['ids'])
        np.testing.assert_array_equal(draw,SITES['drawn'])
    idx=np.arange(len(ids))
    active=np.isin(ids,SITES['eligible_ids']) if apical else np.ones(len(idx),bool)
    if len(ids)==70 and apical and active.sum()!=36:raise ValueError('Changed apical eligibility')
    # Preserve *all* stimulus generator ticks, including those without a compatible receptor.
    table=network.direct_input(seed,ids)
    dev=factory([table[int(i)]*DT*u.ms for i in ids])
    net.add_population(network.INIT,dev)
    mech=getattr(bc.mech,'SynapseSpec',bc.mech.Synapse)
    name='initializer_ampa_pf'
    selected=idx[active]
    if len(selected):
        locations=[LocsetMask.from_columns(np.array([draw[i]]),np.array([.5])) for i in selected]
        c[selected].place(locations,mech('CappedAMPAPF' if bounded else 'GoCAMPAPF2020',
                                           name=name,temperature_celsius=32.))
        target=c.synapses[name]
        np.testing.assert_array_equal(target.population_index,selected)
        net.connect(name,source=dev[selected],synapse=target,delay=0.*u.ms)
    return draw


@contextmanager
def profile(**overrides):
    if set(overrides)-DEFAULTS.keys():raise KeyError(overrides)
    cfg={**DEFAULTS,**overrides}
    import equal_inputs
    import braincell.network._junctions as jn
    old_allowed=equal_inputs.ALLOWED
    old_gap=jn.JunctionSolve.advance
    old_init=network.initializer
    old_connect=layer._connect_route
    original=network.make
    loader=network.load_input
    with history.goc_profile(**{k:cfg[k] for k in ('tonic','mf_grc','nmda','goc_gaba','chem_center','gap_center')}):
        routes=layer.ROUTES
        try:
            layer._connect_route=phase_aware(old_connect,cfg['goc_gaba_readout_steps'])
            if cfg['bounded']:
                change={syn.GoCAMPAPF2020:CappedAMPAPF,syn.GoCAMPA_AA2020:CappedAMPAAA}
                layer.ROUTES=tuple(replace(r,mechanisms=tuple(change.get(m,m) for m in r.mechanisms)) for r in routes)
            equal_inputs.ALLOWED=old_allowed+(dbbs.DBBS2GrCAMPA,dbbs.DBBS2GrCNMDA,dbbs.DBBS2GoCNMDA,
                dbbs.DBBS2GoCGABADefault,dbbs.DBBS2GoCGABA,CappedAMPAPF,CappedAMPAAA)
            network.initializer=partial(initializer,apical=cfg['apical'],bounded=cfg['bounded'])
            def make(arm,**kw):
                net,ids,meta=original(arm,**kw)
                if cfg['lag'] and meta['gap']:
                    meta['same_node_gap']=attach_gap(net)
                meta['calibration']=cfg
                meta['goc_gaba_delay_ms']=dict(physical=1.,readout=cfg['goc_gaba_readout_steps']*DT,
                    effective=(1.+cfg['goc_gaba_readout_steps']*DT))
                meta['startup_enabled_ids']=SITES['eligible_ids'] if cfg['apical'] else SITES['ids']
                meta['extra_stimulus_receivers']=extra_inputs(net,ids) if cfg['split'] else 0
                meta['receptor_classes']={r.name:[m.__name__ for m in r.mechanisms] for r in layer.ROUTES if r.mechanisms}
                if not kw.get('mini',False) and cfg['split'] and not meta['extra_stimulus_receivers']:
                    raise ValueError('Missing separate stimulus receptors')
                return net,ids,meta
            def load(net,ids,seed,stimulated,**kw):
                p,d,info=loader(net,ids,seed,stimulated,**kw)
                if cfg['split']:split_stimulus(net,ids,p,stimulated)
                return p,d,info
            yield make,load
        finally:
            layer.ROUTES=routes
            layer._connect_route=old_connect
            network.initializer=old_init
            jn.JunctionSolve.advance=old_gap
            equal_inputs.ALLOWED=old_allowed
