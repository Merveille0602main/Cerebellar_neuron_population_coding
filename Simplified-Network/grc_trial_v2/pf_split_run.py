"""Causal split test, 64-CV GrCs only. One mode per fresh process.

Run paired, core, replay in order, then check_pf_split.py. The short drive
is a deliberately synchronous stress probe, NOT a BSB physiology protocol.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from functools import partial
import reduced
import numpy as np
import brainstate as bs
import brainunit as u
import braincell as bc
from braincell.filter import LocsetMask
import jax
import jax.numpy as jnp
import model_v1
from network import layer, BinnedEventSequence, NativeJunction
from protocol import DT, STEPS, GRC, GOC, GL, MF, BURST_IDS, SIM, SPEC, ids_for, anatomy, pairs
from plan_pf_replay import PF, AA, MORPH, edges

GABA='golgi_to_granule'
EXC='glomerulus_to_granule'
BLOCK=400
MS=40
N=MS*STEPS
START=perf_counter()


def note(*args):
    print(round(perf_counter()-START,2),*args,flush=True)


def groups(full=False):
    ids={key:ids_for(key) for key in (MF,GL,GRC,GOC)}
    gr=ids[GRC]
    senders=np.union1d(pairs(PF)[:,0],pairs(AA)[:,0])
    readout=np.setdiff1d(gr,senders)
    assert len(readout)==2935 and len(senders)==25680
    if not full:
        # Include AA-only and dual-output cells. Select by anatomy alone.
        drive=anatomy()[1]
        aa=np.isin(gr,pairs(AA)[:,0])
        pf=np.isin(gr,pairs(PF)[:,0])
        def first(mask,n):
            j=np.flatnonzero(mask)
            return gr[j[np.argsort(-drive[j],kind='stable')[:n]]]
        senders=np.sort(np.r_[first(aa&pf,64),first(aa&~pf,32),first(~aa&pf,32)])
    return ids,senders,readout


def drive(ids):
    # Two broad volleys on top of a fixed 4 Hz input and separate five-pulse burst.
    rng=np.random.default_rng(318)
    bg={}
    for i in ids[MF]:
        ticks=np.flatnonzero(rng.random(N)<4*DT/1000)
        bg[i]=np.unique(np.r_[ticks, np.array([1, 6])*STEPS+rng.integers(0,9,size=2)])
    burst=np.array([12,16,20,26,32])*STEPS
    return bg,burst


def event_source(times):
    return BinnedEventSequence.from_times([x*DT*u.ms for x in times],dt_ms=DT,
        duration_ms=MS,max_unique_sources=len({np.array(x,dtype=np.int64).tobytes() for x in times}))


def mapping(cells):
    return {GRC:layer._folded_mapping(MORPH,cells[GRC].morphology),
            GOC:layer.build_morphology_mapping(MORPH,'GolgiCell',cells[GOC].morphology)}


def monitor(go,go_map,ids,readout):
    # Independent of whether the source still has an in-core GABA edge.
    cells,segments=edges(GABA)
    rows=np.flatnonzero(np.isin(cells[:,1],readout))
    branches,_=layer._locations(go_map,segments[rows,0])
    unique,loc=np.unique(branches,return_inverse=True)
    detector=bc.VoltageCrossingSource(go,location=LocsetMask.from_columns(unique,np.full(len(unique),.5)),
                    threshold=layer.REFERENCE_THRESHOLD,name='readout_monitor')
    ix=np.searchsorted(ids[GOC],cells[rows,0])*len(unique)+loc
    sites,inv=np.unique(ix,return_inverse=True)
    info=dict(edge=rows,site_index=inv,site_go=ids[GOC][detector.population_index[sites]],
              site_cv=detector.cv_id[sites],site_branch=unique[detector.location_index[sites]])
    np.testing.assert_array_equal(info['site_go'][inv],cells[rows,0])
    assert len(rows)==9160
    return detector,sites,info


def get_arrivals(path,info):
    with np.load(path) as data:
        for k,a in info.items(): np.testing.assert_array_equal(a,data[k])
        raster=data['terminal']
        assert raster.shape==(N,len(info['site_go'])) and raster.dtype==np.uint8
    # Detection row k is the threshold crossing DURING transition k.
    # Delivery is at the beginning of transition k + STEPS.
    return [(np.flatnonzero(row[:N-STEPS])+STEPS) for row in raster.T]


def build(mode,work,full):
    ids,core,out=groups(full)
    live=mode!='replay'
    ids[GRC]={'core':core,'paired':np.union1d(core,out),'replay':out}[mode]
    all_contacts=layer._load_contacts(SPEC)
    contacts=layer._subset(all_contacts,ids)
    cells,_=layer._make_cells(SIM/'assets/braincell',ids,32.,-65.,fold_pf=True)
    assert cells[GRC].n_cv==64 and cells[GOC].n_cv==317
    maps=mapping(cells)
    det,sites,info=monitor(cells[GOC],maps[GOC],ids,out)
    info.update(grc=ids[GRC],core=core,out=out)
    net=bc.Network('pf_causal_split')
    bg,burst=drive(ids)
    parent={g:m for m,g in pairs('mossy_to_glomerulus')}
    assert len(parent)==len(ids[GL])
    relay=net.add_population(GL,event_source([bg[parent[i]] for i in ids[GL]]))
    stim=np.array([g for g in ids[GL] if parent[g] in BURST_IDS])
    extra=net.add_population(model_v1.STIM_GL,event_source([burst]*len(stim)))
    net.add_population(GRC,cells[GRC])
    if live:
        net.add_population(GOC,cells[GOC])
    else:
        arrivals=get_arrivals(work/'core.npz',{k:v for k,v in info.items() if k!='grc'})
        source=event_source(arrivals)
        net.add_population('recorded_GoC',source)
    routes=[r for r in layer.ROUTES if r.mechanisms and (live or r.post==GRC)]
    def place(dev,pop,r,c):
        return layer._place_route(dev,cells,maps,pop,r,c,temperature_celsius=32.,
                                   receiver_mode='contact',grc_gaba_scales=(1.,1.))
    placements={r.name:place(relay,ids,r,contacts[r.name]) for r in routes}
    for r in routes:
        placed=placements[r.name]
        if r.name==GABA:
            target=contacts[GABA].cells[:,1]
            order=np.argsort(target,kind='stable')
            oi=np.flatnonzero(np.isin(target[order],out))
            # In paired/replay, restore the original global contact-table order.
            if mode!='core':
                idx=oi[np.argsort(order[oi])]
                original=placed.source_index[idx]
                np.testing.assert_array_equal(placed.source.cv_id[original],info['site_cv'][info['site_index']])
                np.testing.assert_array_equal(placed.source.population_index[original],
                                             det.population_index[sites][info['site_index']])
        if r.name==GABA and not live:
            rec=placed.target.synapses[placed.mechanisms['gaba']]
            src=info['site_index'][order]
            link=net.connect(placed.mechanisms['gaba'],source=source[src],synapse=rec[placed.receiver_index],
                             delay=0.*u.ms)
            np.testing.assert_array_equal(link.source_index[idx],info['site_index'])
        else:
            layer._connect_route(net,r,placed,record_synapses=False)
    if live:
        junction=NativeJunction.install(net,cells[GOC],SPEC,MORPH,record_voltage=False)
        assert len(junction.endpoints)==1041 and model_v1.attach_gap(net)==4
    for r in routes:
        if r.pre!=GL:continue
        c=contacts[r.name]
        keep=np.isin(c.cells[:,0],stim)
        dup=replace(r,name='burst_'+r.name)
        sub=layer.Contacts(c.cells[keep],c.compartments[keep])
        d=place(extra,{**ids,GL:stim},dup,sub)
        layer._connect_route(net,dup,d,record_synapses=False)
    note(mode,'built',len(ids[GRC]),'GrCs, receptor rows',net.connections.n_rows,'monitored sites',len(sites))
    net.prepare_run(dt=DT*u.ms)
    import equal_inputs,painted,painted_hh
    shared=equal_inputs.install(net)
    painted.install(net)
    for _,wr in cells[GRC]._family_channel_nodes():
        node=getattr(wr,'_channel',wr)
        if isinstance(node,painted_hh.HH):
            painted_hh.configure(node)
    note('prepared','shared layouts',sum(v['shared'] for v in shared.values()))
    taps={}
    if mode!='core':
        store=cells[GRC]._get_synapse_store()
        view=net.connections[(GRC,GABA+'_gaba')]
        lid=store.layout_id(str(view.synapse_type[0]))
        assert np.all(np.asarray(view.delay.to_decimal(u.ms))==float(live))
        assert np.all(np.asarray(view.weight.to_decimal(u.uS))>0)
        rows=store.runtime_rows(view.synapse_id)[idx]
        node=cells[GRC]._runtime.get_runtime_node(lid)
        applied=bs.ShortTermState(jnp.zeros(len(rows),dtype=jnp.uint8))
        old=node.apply_events
        def record_payload(payload,V_post=None):
            applied.value=(payload.to_decimal(u.uS)[rows]>0).astype(jnp.uint8)
            return old(payload,V_post)
        node.apply_events=record_payload
        taps['payload']=lambda:applied.value
        if live:
            ds=net._prepared_run[1].delivery_state
            q=ds.queue_keys.index((GRC,lid))
            taps['ring']=lambda:(u.get_mantissa(ds.ring_buffers[q].value[ds.ring_cursors[q].value])[rows]>0).astype(jnp.uint8)
    if live:
        taps['terminal']=lambda:det.current_event_count(sites).astype(jnp.uint8)
        for r in (AA,PF):
            view=net.connections[(GOC,r+'_ampa')]
            owner=view.source
            taps[r]=partial(read_source,owner,view.source_index)
    return net,info,taps


def read_source(detector,ix):
    return detector.current_event_count(ix).astype(jnp.uint8)


def integrate(net,info,taps,work,mode):
    gr=net.populations[GRC].cell
    go=net.populations[GOC].cell if GOC in net.populations else None
    ca=dict(gr._family_ion_nodes())[('ion_channels','ca')]
    assert gr.V.value.dtype==jnp.float64
    @bs.transform.jit
    def run(ts):
        def advance(carry,t):
            gr._set_current_time(t*u.ms)
            if go is not None:go._set_current_time(t*u.ms)
            ring=taps['ring']() if 'ring' in taps else None
            net.update()
            out={k:f() for k,f in taps.items() if k!='ring'}
            if ring is not None:out['ring']=ring
            v=gr.V.value.to_decimal(u.mV)
            out['soma']=v[:,0]
            out['calcium']=ca.Ci.value[:,1:5].to_decimal(u.mM)
            out['bad']=~jnp.all(jnp.isfinite(v))
            if go is not None:
                out['golgi']=go.V.value.to_decimal(u.mV)[:,0]
                out['bad'] |= ~jnp.all(jnp.isfinite(go.V.value.to_decimal(u.mV)))
            return carry,out
        return bs.transform.scan(advance,(),ts)
    blocks=[]
    for begin in range(0,N,BLOCK):
        ticks=begin+np.arange(BLOCK)
        _,part=jax.block_until_ready(run(jnp.asarray(ticks*DT,dtype=jnp.float64)))
        part=jax.tree.map(np.asarray,part)
        if part.pop('bad').any() or not np.isfinite(part['calcium']).all():
            raise ValueError('Nonfinite state')
        if 'ring' in part:np.testing.assert_array_equal(part.pop('ring'),part['payload'])
        blocks.append(part)
        note(mode,'through ms',(begin+BLOCK)*DT,'events', {k:int(v.sum()) for k,v in part.items() if v.dtype==np.uint8})
    assert abs(float(gr.current_time.to_decimal(u.ms))-MS)<1.e-6
    for k in blocks[0]: info[k]=np.concatenate([x[k] for x in blocks])
    info['end_v']=np.asarray(gr.V.value.to_decimal(u.mV))
    if go is not None:info['end_go']=np.asarray(go.V.value.to_decimal(u.mV))
    np.savez(work/(mode+'.npz'),**info)
    note(mode,'saved',work)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['paired','core','replay'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--full',action='store_true',help='Use all feedback GrCs, requires a large GPU')
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    bs.environ.set(precision=64)
    import intrinsic_v1,sparse_kinetics,low_memory
    intrinsic_v1.install()
    sparse_kinetics.install(extended=True)
    low_memory.install()
    import cable,painted_hh
    assert jax.default_backend()=='gpu'
    cable.install()
    painted_hh.instrument()
    note(a.mode,jax.devices()[0].device_kind)
    with model_v1.profile():
        net,info,taps=build(a.mode,a.work,a.full)
        info.update(dt=DT,ms=MS,braincell=bc.__version__,jax=jax.__version__,
                    device=jax.devices()[0].device_kind,sha=sha256(Path(__file__).read_bytes()).hexdigest())
        integrate(net,info,taps,a.work,a.mode)


if __name__=='__main__':
    main()
