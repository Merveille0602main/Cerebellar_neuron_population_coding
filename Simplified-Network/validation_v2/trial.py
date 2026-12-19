"""One unsharded BrainCell trial. Fixed-step chunks share the live network and delay queues."""
from __future__ import annotations
import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SIM = Path(__file__).resolve().parents[1]
ROOT = SIM.parent
sys.path[:0] = [str(ROOT/'vendor/braincell'), str(ROOT/'src'), str(SIM), str(ROOT/'Cerebellar_Temporal_Binding')]
GRC, GOC, MF, GL = "granule_cell", "golgi_cell", "mossy_fibers", "glomerulus"
FF = "glomerulus_to_golgi"
AA, PF = "ascending_axon_to_golgi", "parallel_fiber_to_golgi"
INH, GG = "golgi_to_granule", "golgi_to_golgi"
MUTES = {"intact": (), "no_ff": (FF,), "no_fb": (AA, PF), "neither": (FF, AA, PF),
         "no_aa": (AA,), "no_pf": (PF,), "no_grc_gaba": (INH,), "no_goc_gaba": (GG,)}
FACTORIAL = ("intact", "no_ff", "no_fb", "neither")


def ticks(ms, dt):
    if not np.isfinite([ms, dt]).all() or min(ms,dt)<=0 or not np.isclose(ms/dt,round(ms/dt),atol=1e-7,rtol=0):
        raise ValueError("Expected a positive whole number of steps")
    return round(ms/dt)


def schedule(ids, protocol, seed, dt, duration):
    if seed < 0 or duration < 18:
        raise ValueError("Use a nonnegative seed and at least 18 ms")
    rng = np.random.default_rng(seed)
    if protocol == "dispersed":
        ratio = ticks(.05,dt)
        return {int(i):(rng.integers(40,161) + 60*np.arange(3))*ratio for i in ids}
    n = ticks(duration,dt)
    # Independent 4 Hz exponential intervals, quantized to the closest step.
    # Do not silently merge events on the same MF in the same tick.
    result = {}
    for i in ids:
        t = rng.exponential(250.)
        events = []
        while t < duration:
            k = int(np.floor(t/dt+.5))
            if k < n:
                events.append(k)
            t += rng.exponential(250.)
        if len(set(events))!=len(events):
            raise ValueError(f"MF {i} has colliding events. Refine dt or define a collision policy.")
        result[int(i)] = np.asarray(events, dtype=np.int64)
    return result


def load_design(spec, readout):
    manifest = json.loads((spec/"manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((readout/"manifest.json").read_text(encoding="utf-8"))["selection"]
    ids, core = {}, {}
    for name in (MF,GL,GRC,GOC):
        with np.load(spec/f"populations/{name}.npz") as d:
            ids[name] = np.sort(d["source_ids"])
        if name in (GRC,GOC):
            if "core_ids" in selection:
                members = np.asarray(selection["core_ids"][name],dtype=np.int64)
            else:
                with np.load(readout/f"populations/{name}.npz") as d:
                    members = np.sort(d["source_ids"])
            if not len(members) or len(set(members))!=len(members) or not np.isin(members,ids[name]).all():
                raise ValueError(f"{name}: missing or duplicate readout IDs")
            core[name] = np.sort(members)
    return manifest, ids, core


def run(args):
    started = time.perf_counter()
    n = ticks(args.duration_ms,args.dt_ms)
    size = ticks(args.chunk_ms,args.dt_ms)
    if n%size or not np.isclose(1/args.dt_ms,round(1/args.dt_ms)):
        raise ValueError("Use equal chunks and resolve 1 ms delays on the grid")
    spec = args.spec.resolve()
    manifest, ids, core = load_design(spec, args.readout or spec)
    plan = schedule(ids[MF],args.protocol,args.seed,args.dt_ms,args.duration_ms)
    payload = {str(i):seq.tolist() for i,seq in plan.items()}
    token = sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=False)
    out = args.output
    (out/'mf_ticks.json').write_text(json.dumps(payload,sort_keys=True)+'\n')
    import brainunit as u
    import brainstate
    import jax
    import braincell as bc
    from cerebellar_reproduction.granular_layer import build_granular_layer, ROUTES
    from cerebellar_reproduction.validation import validate_export
    from binned_source import BinnedEventSequence
    from junction import NativeJunction
    from run_forward import _input_digest, _runtime_digest
    brainstate.environ.set(precision=args.precision)
    devices = jax.devices()
    if args.require_gpu and (len(devices)!=1 or devices[0].platform!="gpu"):
        raise RuntimeError(f"Expected one isolated CUDA GPU. Found {devices}")
    validate_export(spec)
    morph = SIM/"data/morphologies.hdf5"
    params = {"dt_ms":args.dt_ms,"duration_ms":args.duration_ms,"chunk_ms":args.chunk_ms,
              "precision":args.precision,"fold_pf":not args.two_arms,"seed":args.seed,"protocol":args.protocol,
              "mf_ticks_sha256":token, "spec_sha256":_input_digest(spec,morph),
              "runtime_sha256":_runtime_digest(ROOT/'vendor/braincell'),"jax":jax.__version__,
              "braincell":bc.__version__,"record_g":args.record_g}
    files = [Path(__file__), SIM/'junction.py', ROOT/'Cerebellar_Temporal_Binding/binned_source.py',
             *sorted((ROOT/'src/cerebellar_reproduction').glob('*.py')),
             *sorted((SIM/'assets/braincell').rglob('*.py')), *sorted((SIM/'assets/braincell').rglob('*.asc')),
             *sorted((SIM/'assets/braincell').rglob('*.txt'))]
    params['program_sha256']=sha256(b''.join(sha256(f.read_bytes()).digest() for f in files)).hexdigest()
    report = dict(condition=args.condition, design=params, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  device=devices[0].device_kind, spec=str(spec), population_sizes={k:len(v) for k,v in ids.items()},
                  readout={k:v.tolist() for k,v in core.items()}, muted=list(MUTES[args.condition]),
                  steps=n, chunks=[], protocol_scope="diagnostic" if args.protocol=="dispersed" else "4 Hz baseline",
                  status="building")
    def save():
        tmp=out/'summary.tmp'
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(out/'summary.json')
    save()
    start=time.perf_counter()
    net,info=build_granular_layer(spec,morph,SIM/'assets/braincell',full=True,fold_pf=not args.two_arms,
        muted_routes=MUTES[args.condition],mossy_spike_times_ms={i:k*args.dt_ms for i,k in plan.items()},
        event_sequence_factory=partial(BinnedEventSequence.from_times,dt_ms=args.dt_ms,
                                      duration_ms=args.duration_ms,max_unique_sources=len(ids[MF])))
    gap=NativeJunction.install(net,net.populations[GOC].cell,spec,morph,record_voltage=False)
    report["junctions"]=gap.metadata()
    report["junctions"].pop("current_measurement",None)
    report["contact_rows"]={r:entry['anatomical_contacts'] for r,entry in info['routes'].items()}
    for name, num in report["contact_rows"].items():
        if num != manifest['connectivity'][name]['n_contact']:
            raise RuntimeError(f"Missing selected rows in {name}")
    report["chemical_rows"]=net.connections.n_rows
    report["control_volumes"]=info["control_volumes_per_cell"]
    receptors = {}
    for pop in (GRC,GOC):
        cell=net.populations[pop].cell
        cell.soma.record("soma",bc.observe.state("v"))
    if args.record_g:
        for route in ROUTES:
            for suffix in info["routes"][route.name].get("mechanisms",{}):
                name=f"{route.name}_{suffix}"
                net.populations[route.post].cell.record(name,bc.observe.synapse(name=name).state("g"))
                receptors[name]=(route.name,route.post)
    report["build_s"]=time.perf_counter()-start
    report["status"]="integrating"
    save()
    print("Built",report['chemical_rows'],"chemical rows, device",report["device"],flush=True)
    peaks={name:0. for name in receptors}
    observed={pop:np.zeros(len(ids[pop]),dtype=np.int64) for pop in (GRC,GOC)}
    with np.load(spec/'connectivity/mossy_to_glomerulus.npz') as d:
        parent={int(y):int(x) for x,y in d["cell_pairs"]}
    # Check the actual prequantized lookup tables used inside the integration loop.
    for name in (MF,GL):
        device=net.populations[name].model
        rows=np.asarray(device._rows.value)
        bins=np.asarray(device._counts.value)[0]
        for j,ident in enumerate(ids[name]):
            counts=bins[rows[j]]
            np.testing.assert_array_equal(np.flatnonzero(counts),plan[ident if name==MF else parent[ident]])
            if counts.max(initial=0)>1:
                raise RuntimeError("An input bin contains multiple events.")
    np.savez_compressed(out/'members.npz',**ids)
    for first in range(0,n,size):
        start=time.perf_counter()
        result=net.run(dt=args.dt_ms*u.ms,duration=args.chunk_ms*u.ms)
        chunk={}
        for pop in (GRC,GOC):
            v=np.asarray(result.samples[pop]["soma"].values.to_decimal(u.mV)).reshape(size,len(ids[pop]))
            if not np.isfinite(v).all():
                raise FloatingPointError(pop+" somatic voltage")
            chunk[pop+"_core_mV"]=v[:,np.searchsorted(ids[pop],core[pop])]
            chunk[pop+"_range_mV"]=np.array([v.min(),v.max()])
            e=result.events[pop]["spike"]
            steps=np.rint(np.asarray(e.time.to_decimal(u.ms))/args.dt_ms).astype(np.int64)
            if not np.all((steps>=first)&(steps<first+size)) or np.any(e.count!=1):
                raise ValueError("Out-of-chunk or non-unit soma event")
            chunk[pop+"_ids"]=ids[pop][e.source_id]
            chunk[pop+"_ticks"]=steps
            np.add.at(observed[pop],e.source_id,1)
        for k,(_,post) in receptors.items():
            g=np.asarray(result.samples[post][k].values.to_decimal(u.nS))
            if not np.isfinite(g).all() or g.min() < -1e-6:
                raise FloatingPointError(k+" conductance")
            peaks[k]=max(peaks[k],float(g.max()))
        times=np.asarray(result.time.to_decimal(u.ms))
        if times.shape!=(size,) or not np.array_equal(np.rint(times/args.dt_ms),np.arange(first,first+size)):
            raise RuntimeError("Noncontiguous time grid")
        jax.effects_barrier()
        seconds=time.perf_counter()-start
        np.savez_compressed(out/f"chunk_{first:08d}.npz",**chunk)
        stats=devices[0].memory_stats() or {}
        report['chunks'].append(dict(first_tick=first,n=size,run_and_host_s=seconds,
                                     peak_allocator_bytes=stats.get("peak_bytes_in_use")))
        report['peak_g_nS']=peaks
        save()
        print(f"tick {first+size}/{n}: {seconds:.3f}s",flush=True)
        del result,chunk,v
    for key,(route,_) in receptors.items():
        if route in MUTES[args.condition] and peaks[key]!=0:
            raise RuntimeError("Unexpected response on muted route "+key)
    report['spikes']={k:dict(total=int(arr.sum()),active=int((arr>0).sum()),
                         core=int(arr[np.searchsorted(ids[k],core[k])].sum())) for k,arr in observed.items()}
    report["elapsed_s"]=time.perf_counter()-started
    report['status']='completed'
    save()
    print(report['spikes'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--spec",type=Path,default=SIM/"data/feedback-v1/spec")
    parser.add_argument("--readout",type=Path,help="spec whose core IDs are used for measurement")
    parser.add_argument("--seed",type=int,default=318)
    parser.add_argument("--condition",choices=list(MUTES),default="intact")
    parser.add_argument("--protocol",choices=["dispersed","background"],default="dispersed")
    parser.add_argument("--duration-ms",type=float,default=18.)
    parser.add_argument("--chunk-ms",type=float,default=3.)
    parser.add_argument("--dt-ms",type=float,default=.05)
    parser.add_argument("--precision",type=int,choices=(32,64),default=32)
    parser.add_argument("--two-arms",action="store_true")
    parser.add_argument("--record-g",action="store_true")
    parser.add_argument("--require-gpu",action="store_true")
    run(parser.parse_args())


if __name__=="__main__":
    main()
