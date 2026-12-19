"""Run fixed, independent GrC protocols on the same BrainCell time grid, CPU x64."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import time
import sys

from grc20 import (HERE, SIM, ROOT, ReducedGrC20, PaperGranuleCell, LOAD, u, bc, np)
import brainstate as bs
import jax
from braincell.filter import at, LocsetMask
from cerebellar_reproduction import paper_synapses as syn  # register DBBS mechanisms

DURATION = 120.
# Criteria chosen before simulation. Each group passes only if every listed check passes.
LIMITS = dict(first_spike_ms=.2, width_relative=.05, peak_mV=3., voltage_mV=1.,
              epsp_relative=.05, pf_ms=.2, count_difference=0)
SITES = (10,30,50,110,230,490,990)


def protocols():
    items = []
    def add(name, kind, clamp=(), exc=(), inh=()):
        items.append(dict(name=name, kind=kind, clamp=clamp, exc=exc, inh=inh))
    add("rest","control")
    for p in (5,10,15,20,30,45,70):
        add(f"step{p}","step",[(10,90,p)])
    add("historical","pulse",[(2,2,40),(12,2,400)])
    for isi in (4,6,9,15,30):
        add(f"isi{isi}","pulse",[(10,1,140),(10+isi,1,140)])
    for n in (1,2,3,4):
        add(f"mf{n}","syn",exc=[[20]]*n)
    add("spread4","syn",exc=[[20],[22],[24],[26]])
    add("burst1","syn",exc=[[20,25,30,35,40]])
    add("burst2","syn",exc=[[20,25,30,35,40]]*2)
    add("burst4","syn",exc=[[20,25,30,35,40]]*4)
    for offset in (-3,0,3):
        add(f"burst2_gaba{offset:+}","syn",exc=[[20,25,30,35,40]]*2,
            inh=[[20+offset,30+offset,40+offset]]*4)
    return items


def wire(net, obj, name, cases, inputs):
    cell = obj.build().cell
    n = len(cases)
    assert cell.n_cv == (114 if name=="full" else 20)
    ids = {b.name:int(b.index) for b in cell.morphology.branches}
    lookup = {k:list(cell.cv_tree.branch_to_cv_ids[v]) for k,v in ids.items()}
    # A single clamp with one row per cell avoids indexed-clamp broadcasting.
    edges = sorted({0.,DURATION} | {t for c in cases for start,w,_ in c["clamp"]
                                    for t in (start,start+w)})
    mid = (np.array(edges[:-1])+np.array(edges[1:]))/2
    amps = np.zeros((n,len(mid)))
    for i, case in enumerate(cases):
        for onset,width,current in case["clamp"]:
            amps[i,(mid>=onset)&(mid<onset+width)] += current*.001
    cell.place(at("soma",.5),bc.mech.CurrentClamp(delay=0.*u.ms,
               durations=np.diff(edges)*u.ms,amplitudes=amps*u.nA))
    places = []
    syn_ids = []
    for i, case in enumerate(cases):
        if case["kind"] == "syn":
            syn_ids.append(i)
            places.append(LocsetMask.from_columns(
                np.array([ids[f"dendrite_{j}"] for j in range(4)]),np.full(4,.95)))
    syn_ids = np.array(syn_ids)
    # One receptor per claw per case. Inhibitory times are arrivals, no extra chemical delay.
    types = {"ampa":("exc",syn.GrCAMPA2020), "nmda":("exc",syn.GrCNMDA2020),
             "gaba":("inh",syn.GrCGABA2020)}
    factory = getattr(bc.mech,"SynapseSpec",bc.mech.Synapse)
    specs = [factory(c.__name__,name=k,temperature_celsius=32.) for k,(_,c) in types.items()]
    cell[syn_ids].place(places,*specs)
    np.testing.assert_array_equal(cell.clamps.population_index,np.arange(n))
    net.add_population(name,cell)
    for k,(source,_) in types.items():
        receptor = cell.synapses[k]
        np.testing.assert_array_equal(receptor.population_index,np.repeat(syn_ids,4))
        net.connect(name+"_"+k,source=inputs[source].model[np.arange(len(syn_ids)*4)],
                    synapse=receptor[np.arange(len(syn_ids)*4)],delay=0.*u.ms)
        cell.record(k,bc.observe.synapse(name=k).state("g"))
    cell.record("v",bc.observe.state("v"))
    probes = {"soma":lookup["soma"][0],"ais":lookup["axon_initial_segment"][0],
              "aa63":lookup["ascending_axon"][3],"aa117":lookup["ascending_axon"][-1]}
    for j in range(4):
        probes[f"dend{j}"]=lookup[f"dendrite_{j}"][0]
    for x in (SITES if name=="full" else SITES[:2]):
        offset=(x-10)//20
        probes[f"pf{x}"]=lookup[f"parallel_fiber_{2*offset if name=='full' else offset}"][0]
        if name=="full":
            probes[f"mirror{x}"]=lookup[f"parallel_fiber_{2*offset+1}"][0]
    if name=="reduced":
        for j in range(4):
            probes[f"load{j}"]=lookup[f"load_{j}"][0]
    return int(cell.n_cv), probes


def simulate(dt,out):
    cases = protocols()
    net = bc.Network("paired")
    started = time.monotonic()
    inputs={}
    for k in ("exc","inh"):
        rows=[np.asarray(c[k][j] if j<len(c[k]) else [],float)*u.ms
              for c in cases if c["kind"]=="syn" for j in range(4)]
        inputs[k]=net.add_population(k,bc.EventSequence.from_times(rows))
    info={}
    for name,model in (("reduced",ReducedGrC20),("full",PaperGranuleCell)):
        print("Building",name,dt,len(cases),flush=True)
        obj=model(pop_size=(len(cases),),name=name,temperature_celsius=32.,v_init_mV=-65.)
        info[name]=wire(net,obj,name,cases,inputs)
    print("Integrating",dt,net.connections.n_rows,flush=True)
    res=net.run(dt=dt*u.ms,duration=DURATION*u.ms)
    t=np.asarray(res.time.to_decimal(u.ms)).reshape(-1)
    np.testing.assert_allclose(t,np.arange(round(DURATION/dt))*dt,rtol=0,atol=1e-8)
    data={"t":t}
    for name,(ncv,probes) in info.items():
        v=np.asarray(res.samples[name]["v"].values.to_decimal(u.mV)).reshape(len(t),len(cases),ncv)
        if v.dtype!=np.float64 or not np.isfinite(v).all():
            raise ValueError("Invalid voltage trace")
        for k,cv in probes.items():
            data[name+"_"+k]=v[:,:,cv].copy()
        for k in ("ampa","nmda","gaba"):
            g=np.asarray(res.samples[name][k].values.to_decimal(u.nS)).reshape(len(t),-1,4)
            if not np.isfinite(g).all() or g.min() < -1e-8 or g.max() <= 0:
                raise ValueError("Invalid "+k)
            data[name+"_"+k+"_nS"]=g.sum(axis=-1)
        print(name,"ranges",v.min(),v.max(),"soma spikes",
              ((data[name+"_soma"][:-1]<-20)&(data[name+"_soma"][1:]>=-20)).sum(axis=0),flush=True)
    for k in ("ampa","nmda","gaba"):
        np.testing.assert_allclose(data["full_"+k+"_nS"],data["reduced_"+k+"_nS"],atol=1e-9,rtol=0)
    for x in SITES:
        np.testing.assert_allclose(data["full_pf"+str(x)],data["full_mirror"+str(x)],atol=1e-7,rtol=0)
    meta=dict(temperature_C=32.,initial_mV=-65.,dt_ms=dt,duration_ms=DURATION,
              precision=64,braincell=bc.__version__,jax=jax.__version__,device=jax.default_backend(),
              cases=cases,limits=LIMITS,sites_um=SITES,loads=LOAD,wall_seconds=time.monotonic()-started,
              probes={k:{a:int(b) for a,b in v[1].items()} for k,v in info.items()},
              units="clamp [onset ms,width ms,pA], synaptic arrival times ms per claw, voltage mV",
              sources={p.name:sha256(p.read_bytes()).hexdigest() for p in (
                HERE/"grc20.py",HERE/"run_pair.py",ROOT/"src/cerebellar_reproduction/paper_granule_cell.py",
                ROOT/"src/cerebellar_reproduction/paper_synapses.py",
                SIM/"assets/braincell/examples/neuron_compare/cell/grc_ma2020/grc_full_parameters.py")})
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/f"traces_{dt}.npz",**data)
    (out/f"protocol_{dt}.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Saved",dt,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt",nargs="+",type=float,default=[.025,.0125])
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    with bs.environ.context(precision=64):
        for dt in args.dt:
            simulate(dt,args.output)
