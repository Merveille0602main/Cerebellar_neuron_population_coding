"""Descriptive current clamp, isolated network templates. Does not fit or certify cells."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
sys.path[:0] = [str(SIM.parent / "vendor/braincell"), str(SIM.parent / "src")]
import braincell as bc
import brainstate
import brainunit as u
from braincell.filter import at
from cerebellar_reproduction.granular_layer import _make_cells, GRC, GOC

# Two positive steps in sequence, with an intervening 200 ms recovery.
EPOCHS = (("spontaneous", 100, 600), ("hyper", 600, 750), ("recovery", 750, 950),
          ("low", 950, 1150), ("wash", 1150, 1350), ("high", 1350, 1550), ("end", 1550, 1650))
CURRENTS = {GRC: (-5, 10, 20), GOC: (-100, 100, 200)}


def metrics(voltage, dt, start, stop):
    # Derive upward crossings from recorded pre-step soma voltage, interpolated
    # at 0 mV. No additional refractory filter.
    y = voltage
    t = np.arange(len(y)) * dt
    ix = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    spikes = (ix - y[ix] / (y[ix+1] - y[ix])) * dt
    mask = (spikes >= start) & (spikes < stop)
    times = spikes[mask]
    segment = y[(t >= start) & (t < stop)]
    isi = np.diff(times)
    widths = []
    for i in ix[mask]:
        lo = max(0, i-round(1.5/dt))
        hi = min(len(y), i+round(3/dt))
        peak = np.argmax(y[i:hi]) + i
        half = (np.min(y[lo:i+1]) + y[peak])/2
        left = np.flatnonzero(y[lo:peak] < half)
        right = np.flatnonzero(y[peak:hi] < half)
        if left.size and right.size:
            widths.append(float((peak + right[0] - lo - left[-1] - 1)*dt))
    return dict(spikes=len(times), hz=len(times)*1000/(stop-start),
                latency_ms=float(times[0]-start) if times.size else None,
                median_isi_ms=float(np.median(isi)) if isi.size else None,
                isi_cv=float(np.std(isi)/np.mean(isi)) if isi.size>1 else None,
                median_ap_width_ms=float(np.median(widths)) if widths else None,
                voltage_range_mV=[float(segment.min()), float(segment.max())],
                last_30ms_mean_mV=float(segment[-round(30/dt):].mean()))


def run(step, fold, out):
    start = time.perf_counter()
    cells, _ = _make_cells(SIM/'assets/braincell', {GRC:[0], GOC:[0]}, 32., -65., fold_pf=fold)
    net = bc.Network("isolated")
    for name, cell in cells.items():
        for onset, length, pA in zip((600.,950.,1350.), (150.,200.,200.), CURRENTS[name], strict=True):
            cell.place(at("soma", .5), bc.mech.CurrentClamp(delay=onset*u.ms, durations=length*u.ms,
                                                           amplitudes=pA*0.001*u.nA))
        net.add_population(name, cell)
        cell.soma.record("v", bc.observe.state("v"))
    print(f"Starting isolated current clamp at {step} ms", flush=True)
    result = net.run(dt=step*u.ms, duration=1650.*u.ms)
    arrays = {"time_ms": np.asarray(result.time.to_decimal(u.ms))}
    np.testing.assert_allclose(arrays["time_ms"], np.arange(round(1650/step))*step, atol=1e-8, rtol=0)
    report = dict(dt_ms=step, cells={})
    for name, cell in cells.items():
        y = np.asarray(result.samples[name]["v"].values.to_decimal(u.mV)).reshape(-1)
        if y.shape != arrays["time_ms"].shape or y.dtype != np.float64 or not np.isfinite(y).all():
            raise ValueError(f"Invalid voltage for {name}")
        arrays[name+"_mV"] = y
        item = {key: metrics(y,step,a,b) for key,a,b in EPOCHS}
        item["reported_events"] = int(result.events[name]["spike"].count.sum())
        item["cv"] = int(cell.n_cv)
        if not item["spontaneous"]["spikes"] and not item["hyper"]["spikes"]:
            item["apparent_input_resistance_Mohm"] = (item["hyper"]["last_30ms_mean_mV"] -
                item["spontaneous"]["last_30ms_mean_mV"])*1000/CURRENTS[name][0]
        report["cells"][name] = item
    report["seconds"] = time.perf_counter()-start
    print({name:[round(data[k]['hz'],2) for k,_,_ in EPOCHS] for name,data in report['cells'].items()},flush=True)
    np.savez_compressed(out/f"voltage_{step}.npz", **arrays)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fold-pf",action="store_true")
    parser.add_argument("--steps",nargs="+",type=float,default=[.05,.025])
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    summary=dict(protocol="isolated sequential current steps, no synapses; first 100 ms excluded from baseline",
                 temperature_C=32,initial_mV=-65,braincell=bc.__version__,fold_pf=args.fold_pf,
                 epochs_ms=EPOCHS,step_order=["hyper","low","high"],currents_pA=CURRENTS,
                 measurements="0 mV upward interpolated; width at halfway from previous 1.5 ms minimum "
                              "to next 3 ms peak; Rin from last 30 ms means only if silent",
                 runs=[])
    with brainstate.environ.context(precision=64):
        for step in args.steps:
            if not 0<step<=.05 or not np.isclose(1/step,round(1/step)):
                parser.error("step must be positive, <=0.05 ms and divide 1 ms")
            summary["runs"].append(run(step,args.fold_pf,args.output))
            (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
