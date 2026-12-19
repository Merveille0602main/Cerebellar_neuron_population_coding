"""Fixed current pulses, no synapses. Compare all active GrC cable voltages at two time steps."""
import argparse
import json
from pathlib import Path
import sys

import braincell as bc
from braincell.filter import at
import brainstate
import brainunit as u
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / "src"), str(ROOT / "assets/braincell")]
from cerebellar_reproduction.paper_granule_cell import PaperGranuleCell


def paired_cells(dt):
    net = bc.Network("paired")
    members = {}
    for name, folded in (("full", False), ("folded", True)):
        cell = PaperGranuleCell(fold_pf=folded, pop_size=(1,), temperature_celsius=32, name=name).build().cell
        for onset, current in ((2.0, 0.04), (12.0, 0.4)):
            cell.place(at("soma", 0.5), bc.mech.CurrentClamp(
                delay=onset * u.ms, durations=2.0 * u.ms, amplitudes=current * u.nA))
        net.add_population(name, cell)
        cell.record("v", bc.observe.state("v"))
        members[name] = {b.name: list(cell.cv_tree.branch_to_cv_ids[int(b.index)])
                         for b in cell.morphology.branches}
    results = net.run(dt=dt * u.ms, duration=28.0 * u.ms)

    def voltage(name, branch):
        return traces[name][..., members[name][branch]]

    traces = {name: np.asarray(results.samples[name]["v"].values.to_decimal(u.mV)).reshape(
        len(results.time), 1, n) for name, n in (("full", 114), ("folded", 64))}
    for v in traces.values():
        if not np.isfinite(v).all() or v.dtype != np.float64:
            raise ValueError("Expected finite double-precision voltages")
    errors = []
    symmetry = []
    mismatch = 0
    for key in members["full"]:
        target = key
        if key.startswith("parallel_fiber_"):
            i = int(key.rsplit("_", 1)[1])
            target = f"parallel_fiber_{i // 2}"
            if i % 2:
                symmetry.append(abs(voltage("full", key) - voltage("full", f"parallel_fiber_{i-1}")))
        x, y = voltage("full", key), voltage("folded", target)
        errors.append(x - y)
        if key.startswith("parallel_fiber_") or key == "ascending_axon":
            def crossing(v):
                return (v[:-1] < -20) & (v[1:] >= -20)
            mismatch += int(np.count_nonzero(crossing(x) != crossing(y)))
    diff = np.concatenate(errors, axis=-1)
    if diff.shape[-1] != 114:
        raise ValueError("Incomplete comparison")
    spikes = {}
    for name in members:
        series = results.events[name]["spike"]
        spikes[name] = np.asarray(series.time.to_decimal(u.ms)).tolist()
    distal = voltage("full", "parallel_fiber_98")
    return dict(dt_ms=dt, max_full_arm_asymmetry_mV=float(np.max(symmetry)),
                max_abs_voltage_error_mV=float(np.max(abs(diff))),
                rms_voltage_error_mV=float(np.sqrt(np.mean(diff**2))),
                aa_and_pf_crossing_bin_disagreements=mismatch, soma_step_labels_ms=spikes,
                full_distal_pf_peak_mV=distal[..., 0].max(axis=0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with brainstate.environ.context(precision=64):
        stats = [paired_cells(step) for step in (0.05, 0.025)]
    result = dict(braincell=bc.__version__, precision=64, pulse_nA=[0.04, 0.4],
                  onset_ms=[2, 12], width_ms=2, duration_ms=28, temperature_C=32,
                  axon_threshold_mV=-20, comparisons=stats)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
