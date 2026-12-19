"""Single-cell paired tests for the calibrated full-v2 GrC. One model per scan."""
import argparse
import json
import time
import hashlib
from reduced import HERE, SIM, ROOT, builder, layout, bc, u, np
from pathlib import Path
import jax
import jax.numpy as jnp
import brainstate as bs
from braincell.filter import at, branch_in, LocsetMask
import network, model_v1, sparse_kinetics, low_memory
from binned_source import BinnedEventSequence
from protocol import GRC
from run_pair import protocols

OUT = HERE/'results'
# soma, four dendrites, AIS, middle and last AA and all actual PF detectors
PROBES = [0,1,2,3,4,6,10,13]+list(range(14,27))
LABELS = ['soma','d0','d1','d2','d3','ais','aa63','aa117']+[f'pf{i*20+10}' for i in range(13)]


def sha(a):
    return hashlib.sha256(a).hexdigest()


def bank(which):
    if which == 'archive':
        from archive_cases import cases
        return cases(), 300.
    cs = protocols()
    if which == 'dev':
        return cs, 120.
    if which == 'challenge':
        from challenges import cases
        return cases(), 240.
    raise ValueError(which)


def setup(model, cs, dt, duration):
    n = len(cs)
    net = bc.Network('trial')
    # Use the calibrated builder for painting, so tonic and future changes
    # cannot silently diverge from the reference during an isolated test.
    from unittest.mock import patch
    from cerebellar_reproduction import paper_granule_cell as pc
    from protocol import GOC
    with patch.object(pc,'PaperGranuleCell', builder(model)):
        cells,_ = network.layer._make_cells(SIM/'assets/braincell',{GRC:range(n),GOC:[0]},
                                            32.,-65.,fold_pf=True)
    gr = cells[GRC]
    assert gr.n_cv == 14+len(layout(model))
    idx = {b.name:list(gr.cv_tree.branch_to_cv_ids[int(b.index)]) for b in gr.morphology.branches}
    np.testing.assert_array_equal([idx['soma'][0]]+[idx[f'dendrite_{i}'][0] for i in range(4)]
        +[idx['axon_initial_segment'][0],idx['ascending_axon'][3],idx['ascending_axon'][-1]]
        +[idx[f'parallel_fiber_{i}'][0] for i in range(13)],PROBES)
    edges = sorted({0.,duration}|{x for c in cs for t,w,_ in c['clamp'] for x in (t,t+w)})
    if len(edges)>2:
        mid = (np.array(edges[:-1])+np.array(edges[1:]))/2
        amps = np.zeros((n,len(mid)))
        for i,c in enumerate(cs):
            for t,w,p in c['clamp']:
                amps[i,(mid>=t)&(mid<t+w)] += .001*p
        gr.place(at('soma',.5), bc.mech.CurrentClamp(delay=0.*u.ms,durations=np.diff(edges)*u.ms,
                                                   amplitudes=amps*u.nA))
        np.testing.assert_array_equal(gr.clamps.population_index,np.arange(n))
    net.add_population(GRC,gr)
    routes = {r.name:tuple(x.__name__ for x in r.mechanisms) for r in network.layer.ROUTES}
    src = routes['glomerulus_to_granule']
    assert set(src)=={'DBBS2GrCAMPA','DBBS2GrCNMDA'}
    inh = routes['golgi_to_granule']
    assert inh==('GrCGABA2020',)
    for family,types in [('exc',src),('inh',inh),('burst',src)]:
        pop,loc,events = [],[],[]
        for i,c in enumerate(cs):
            used = [j for j,v in enumerate(c.get(family,[])) if len(v)]
            if not used: continue
            assert max(used)<4
            loc.append(LocsetMask.from_columns(np.array([1+j for j in used]),np.full(len(used),.5)))
            pop.append(i)
            events.extend((i,j,c[family][j]) for j in used)
        if not events: continue
        rows=[np.asarray(seq)*u.ms for _,_,seq in events]
        dev=BinnedEventSequence.from_times(rows,dt_ms=dt,duration_ms=duration)
        net.add_population(family,dev)
        counts = np.asarray(dev._counts.value)[0]
        for k,(_,_,seq) in zip(np.asarray(dev._rows.value),events,strict=True):
            emp=np.repeat(np.arange(len(counts[k])),counts[k])
            np.testing.assert_array_equal(emp,np.rint(np.array(seq)/dt).astype(int))
        for typ in types:
            name=family+'_'+typ
            gr[np.array(pop)].place(loc,bc.mech.Synapse(typ,name=name,temperature_celsius=32.))
            rec = gr.synapses[name]
            np.testing.assert_array_equal(rec.population_index,[i for i,_,_ in events])
            pre=np.arange(len(events))
            link=net.connect('in_'+name,source=dev[pre],synapse=rec[pre],delay=0.*u.ms)
            np.testing.assert_array_equal(link.source_index,pre)
    return net,gr


def integrate(net,gr,dt,duration,block):
    net.prepare_run(dt=dt*u.ms)
    ca = dict(gr._family_ion_nodes())[('ion_channels','ca')]
    pick = np.array(PROBES)
    assert gr.V.value.dtype==jnp.float64
    @bs.transform.jit
    def scan(times):
        def step(carry,t):
            gr._set_current_time(t*u.ms)
            net.update()
            v=gr.V.value.to_decimal(u.mV)
            ci=ca.Ci.value[:,1:5].to_decimal(u.mM)
            bad=~(jnp.isfinite(v).all() & jnp.isfinite(ci).all())
            return carry,(v[:,pick],ci,bad)
        return bs.transform.scan(step,(),times)

    spans = round(duration/dt)
    assert spans%block==0
    v0 = np.asarray(gr.V.value.to_decimal(u.mV))[:,pick]
    c0 = np.asarray(ca.Ci.value.to_decimal(u.mM))[:,1:5]
    pieces = [np.concatenate([v0,c0],axis=-1)[None,...]]
    times = []
    for t in range(0,spans,block):
        grid = jnp.asarray((np.arange(block)+t)*dt,dtype=jnp.float64)
        start=time.perf_counter()
        _,(v,c,bad) = jax.block_until_ready(scan(grid))
        elapsed=time.perf_counter()-start
        if bool(np.asarray(bad).any()): raise ArithmeticError('Non-finite state')
        pieces.append(np.concatenate([np.asarray(v),np.asarray(c)],axis=-1))
        times.append(elapsed)
        if t==0:print('first block incl JIT',round(elapsed,3),flush=True)
    assert abs(float(gr.current_time.to_decimal(u.ms))-duration)<1.e-5
    return np.concatenate(pieces),times


def run(model,which,dt,work):
    start=time.perf_counter()
    cs,duration=bank(which)
    names = [x['name'] for x in cs]
    assert len(names)==len(set(names))
    key=f'{which}_{dt}_{model}'
    print('start',key,len(cs),jax.devices()[0].device_kind,flush=True)
    block=round(10./dt)
    with model_v1.profile():
        net,gr=setup(model,cs,dt,duration)
        print('built',gr.n_cv,net.connections.n_rows,round(time.perf_counter()-start,2),flush=True)
        v,sec=integrate(net,gr,dt,duration,block)
    elapsed=time.perf_counter()-start
    print('elapsed',key,round(elapsed,3),'warm median 10ms',round(np.median(sec[1:]),4),flush=True)
    work.mkdir(parents=True,exist_ok=True)
    np.save(work/(key+'.npy'),v,allow_pickle=False)
    info=dict(model=model,cases=cs,labels=LABELS+['ca'+str(j) for j in range(4)],n_cv=int(gr.n_cv),
         width_units=layout(model).tolist(),duration_ms=duration,dt_ms=dt,block_steps=block,
         receptor_rows=int(net.connections.n_rows),scan_seconds=sec,wall_seconds=elapsed,
         device=jax.devices()[0].device_kind,braincell=bc.__version__,jax=jax.__version__,
         input_sha256=sha(json.dumps(cs,sort_keys=True).encode()),traces_sha256=sha(v),
         sources={p.name:sha(p.read_bytes()) for p in (Path(__file__), HERE/'reduced.py',
            SIM/'bsb_validation/dbbs_candidate.py', SIM/'calibrated_v1/model_v1.py',
            ROOT/'src/cerebellar_reproduction/paper_granule_cell.py',
            ROOT/'src/cerebellar_reproduction/paper_synapses.py',
            SIM/'grc20_paired/run_pair.py')})
    (work/(key+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',default=['ref','cut21'])
    p.add_argument('--dt',type=float,nargs='+',default=[.025])
    p.add_argument('--bank',nargs='+',default=['dev'])
    p.add_argument('--work',type=Path,default=OUT/'raw')
    a=p.parse_args()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    for which in a.bank:
        for dt in a.dt:
            for m in a.models:
                run(m,which,dt,a.work)
