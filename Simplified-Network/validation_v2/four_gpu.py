"""Run the same granular layer on four separate RTX 5090s, paired by MF input.
One device per condition, no model parallelism. Use --dry-run to check the design.
"""
from __future__ import annotations
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from trial import SIM, MF, GRC, GOC, FACTORIAL, MUTES, ticks, load_design, schedule
from verify_trial import verify


def visible_devices():
    # Resolve the scheduler's logical ordinals via CUDA, before narrowing the
    # child's mask. An nvidia-smi index need not be a CUDA ordinal.
    cuda = ct.CDLL("libcuda.so.1")
    def check(operation, *args):
        status = getattr(cuda, operation)(*args)
        if status:
            raise RuntimeError(f"{operation} failed ({status})")
    check("cuInit", 0)
    n = ct.c_int()
    check("cuDeviceGetCount", ct.byref(n))
    cards = []
    for i in range(n.value):
        device, name, uid = ct.c_int(), ct.create_string_buffer(256), ct.create_string_buffer(16)
        check("cuDeviceGet", ct.byref(device), i)
        check("cuDeviceGetName", name, len(name), device)
        check("cuDeviceGetUuid", uid, device)
        cards.append(dict(name=name.value.decode(), id="GPU-"+str(uuid.UUID(bytes=uid.raw))))
    return cards


def select_devices(cards):
    ids = [x["id"] for x in cards]
    if len(cards)!=4 or len(set(ids))!=4 or any(not x["name"].endswith("RTX 5090") for x in cards):
        raise RuntimeError(f"Expose four distinct desktop RTX 5090s via CUDA_VISIBLE_DEVICES. Found {cards}")
    return dict(zip(FACTORIAL, ids, strict=True))


def effects(y):
    # Each simple effect adds an excitatory input to GoC, with the other kept on.
    return dict(add_ff_with_fb=y["intact"]-y["no_ff"], add_fb_with_ff=y["intact"]-y["no_fb"],
                add_ff_without_fb=y["no_fb"]-y["neither"], add_fb_without_ff=y["no_ff"]-y["neither"],
                interaction=y["intact"]-y["no_ff"]-y["no_fb"]+y["neither"])


def summarize(reports, devices):
    ref = reports["intact"]
    if set(reports)!=set(FACTORIAL) or len(set(devices.values()))!=4:
        raise ValueError("Incomplete factorial or repeated device")
    timing = {}
    for condition, r in reports.items():
        if (r["status"]!="completed" or r["condition"]!=condition or r["muted"]!=list(MUTES[condition])
            or r["gpu"]!=devices[condition] or not r["device"].endswith("RTX 5090")):
            raise ValueError(f"Unexpected status, condition or device for {condition}")
        for key in ("design","readout","population_sizes","contact_rows","junctions",
                    "chemical_rows","control_volumes","steps"):
            if ref[key]!=r[key]:
                raise ValueError(f"Unmatched {key} in {condition}")
        if not r["junctions"]["runtime_electrical_coupling"]:
            raise ValueError("Missing electrical coupling")
        design = r["design"]
        size = ticks(design["chunk_ms"],design["dt_ms"])
        if (r["steps"]!=ticks(design["duration_ms"],design["dt_ms"])
            or r["steps"]%size or [(c["first_tick"],c["n"]) for c in r["chunks"]]
            !=[(i,size) for i in range(0,r["steps"],size)]):
            raise ValueError("Incomplete or noncontiguous chunks")
        if design["record_g"]:
            if len(r["peak_g_nS"]) != 9:
                raise ValueError("Expected all nine receptor readouts")
            for route in MUTES[condition]:
                values = [v for k,v in r["peak_g_nS"].items() if k.startswith(route+"_")]
                if not values or any(values):
                    raise ValueError(f"Muting control failed for {route}")
        timing[condition] = dict(elapsed_s=r["elapsed_s"], build_s=r["build_s"],
            first_chunk_s=r["chunks"][0]["run_and_host_s"],
            subsequent_chunks_s=[c["run_and_host_s"] for c in r["chunks"][1:]],
            peak_jax_bytes=r["chunks"][-1]["peak_allocator_bytes"])
    results = {}
    for pop in (GRC,GOC):
        y = {c:r["spikes"][pop]["core"]/len(r["readout"][pop]) for c,r in reports.items()}
        results[pop] = dict(spikes_per_core_cell=y,effects=effects(y))
    return dict(design=ref["design"], devices=devices, timing=timing, readout=ref["readout"], results=results,
                scope="Single paired realization. Excitatory pathway interventions, not inhibitory current isolation.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, default=SIM/"data/feedback-v1/spec")
    p.add_argument("--readout", type=Path, default=SIM/"data/feedback-v1/spec")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--protocol", choices=["dispersed","background"], default="dispersed")
    p.add_argument("--seed", type=int, default=318)
    p.add_argument("--duration-ms", type=float, default=18.)
    p.add_argument("--chunk-ms", type=float, default=3.)
    p.add_argument("--dt-ms", type=float, default=.05)
    p.add_argument("--precision", type=int, choices=(32,64), default=32)
    p.add_argument("--record-g", action="store_true")
    p.add_argument("--two-arms", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if ticks(args.duration_ms,args.dt_ms)%ticks(args.chunk_ms,args.dt_ms):
        p.error("duration must be a multiple of chunk length")
    ticks(1., args.dt_ms)
    _, ids, core = load_design(args.spec,args.readout)
    drive = schedule(ids[MF],args.protocol,args.seed,args.dt_ms,args.duration_ms)
    token = sha256(json.dumps({str(i):v.tolist() for i,v in drive.items()},sort_keys=True).encode()).hexdigest()
    print("population", {p:len(v) for p,v in ids.items()}, "core", {p:len(v) for p,v in core.items()},
          "MF tick SHA-256",token,flush=True)
    commands = {}
    for condition in FACTORIAL:
        cmd = [sys.executable,"-B","-u",str(Path(__file__).with_name("trial.py")),"--require-gpu",
               "--output",str(args.output/condition),"--condition",condition,"--spec",str(args.spec),
               "--readout",str(args.readout),"--protocol",args.protocol,"--seed",str(args.seed),
               "--duration-ms",str(args.duration_ms),"--chunk-ms",str(args.chunk_ms),
               "--dt-ms",str(args.dt_ms),"--precision",str(args.precision)]
        if args.record_g:
            cmd.append("--record-g")
        if args.two_arms:
            cmd.append("--two-arms")
        commands[condition]=cmd
    if args.dry_run:
        print(json.dumps(commands,indent=2))
        return
    devices = select_devices(visible_devices())
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"launch.json").write_text(json.dumps(dict(commands=commands,devices=devices),indent=2)+"\n")
    processes = {}
    start = time.perf_counter()
    try:
        for c,cmd in commands.items():
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[c], JAX_PLATFORMS="cuda",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
            with (args.output/(c+".log")).open("w") as log:
                processes[c] = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        while True:
            status = [proc.poll() for proc in processes.values()]
            if None not in status or any(status):
                break
            time.sleep(1)
        if any(proc.poll()!=0 for proc in processes.values()):
            raise RuntimeError(f"Check worker logs in {args.output}. No combined estimate.")
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in processes.values():
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    wall = time.perf_counter()-start
    reports = {c:json.loads((args.output/c/"summary.json").read_text()) for c in processes}
    summary = summarize(reports,devices)
    if summary["design"]["mf_ticks_sha256"]!=token:
        raise ValueError("Worker input differs from launch plan")
    summary["wall_s"]=wall
    summary["verification"] = {c:verify(args.output/c)["populations"] for c in processes}
    (args.output/"comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(summary["results"])


if __name__=="__main__":
    main()
