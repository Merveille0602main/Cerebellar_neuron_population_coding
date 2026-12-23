"""Audit source bins and the unchanged MF receptor event-gating rule.

This is an offline input/implementation audit, not a network simulation.
"""
import csv
import json
from pathlib import Path
import numpy as np
from load_mf_stimulus import ROOT, DEFAULT_INPUT, DT_MS, load_stimulus, read_rows


def audit(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    from pursuit_runtime import activate
    activate()
    import brainunit as u
    import model_v1
    from cerebellar_reproduction import granular_layer as layer
    # Read the actual calibrated class parameters; do not approximate Cdur.
    windows = {}
    with model_v1.profile(split=False):
        for route in layer.ROUTES:
            if route.pre == layer.GLOM:
                for cls in route.mechanisms:
                    model = cls((1,), temperature_celsius=32.)
                    windows[cls.__name__] = float(np.asarray(model.Cdur.to_decimal(u.ms)).flat[0])
    records = []
    totals = {name: 0 for name in windows}
    collision_total = 0
    for trial in read_rows(DEFAULT_INPUT / "trials.csv"):
        sim = trial["simulation_id"]
        schedules = load_stimulus(sim)["spike_times_ms"]
        for key, times in schedules.items():
            ticks = np.floor(np.asarray(times) / DT_MS + 0.5).astype(np.int64)
            unique = np.unique(ticks)
            collisions = len(ticks) - len(unique)
            collision_total += collisions
            for name, cdur in windows.items():
                last = -1e12
                accepted = 0
                for tick in unique:
                    t = tick * DT_MS
                    if t - last + 1e-6 >= cdur:
                        accepted += 1
                        last = t
                rejected = len(unique) - accepted
                totals[name] += rejected
                records.append((sim, key, name, cdur, len(ticks), len(unique),
                                collisions, rejected, accepted))
    with (output / "mf_release_gate_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["simulation_id", "model_mf_id", "receptor_class", "Cdur_ms",
                    "original_events", "occupied_steps", "same_step_extra_events",
                    "Cdur_rejected_occupied_steps", "predicted_release_triggers_per_contact"])
        w.writerows(records)
    data = dict(audit="offline reproduction of payload>0 and Cdur gate, not a recorded release trace",
                dt_ms=DT_MS, receptor_windows_ms=windows,
                same_step_extra_mf_events=collision_total,
                Cdur_rejected_mf_bins_by_receptor=totals,
                units="counts across 100 trials and 117 MF, per receptor class before fan-out",
                limitations="Does not claim synaptic current or full-dynamics equivalence.")
    (output / "mf_release_gate_audit.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return data


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "runs/fullscale_pursuit_validation")
    audit(p.parse_args().output)
