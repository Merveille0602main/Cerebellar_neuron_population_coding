"""Test event muting with a forced pilot, independently of spontaneous recruitment."""
import json
from pathlib import Path

from trial import SIM, GOC, GRC, MUTES
import numpy as np
import brainunit as u
import brainstate
import braincell
import jax
from cerebellar_reproduction.granular_layer import build_granular_layer, ROUTES


def measure(condition):
    net, meta = build_granular_layer(SIM / "data/full-v2/spec", SIM / "data/morphologies.hdf5",
        SIM / "assets/braincell", exercise_circuit=True, fold_pf=True, muted_routes=MUTES[condition])
    report = dict(rows=net.connections.n_rows, ids=meta["selected_global_ids"], peaks_nS={}, events={})
    run = net.run(dt=0.05*u.ms, duration=18.*u.ms)
    for route in ROUTES:
        if not route.mechanisms:
            continue
        if route.pre in (GOC, GRC):
            train = run.events[route.pre][route.name + "_axon"]
            report["events"][route.name] = int(np.sum(train.count))
            if not report["events"][route.name]:
                raise AssertionError(route.name + " axonal detector silent")
        for suffix in meta["routes"][route.name]["mechanisms"]:
            key = route.name + "_" + suffix
            g = np.asarray(run.samples[route.post][key].values.to_decimal(u.nS))
            if not np.isfinite(g).all() or (g < -1.e-6).any():
                raise ValueError(key + " invalid conductance")
            report["peaks_nS"][key] = float(g.max())
            if (g.max() == 0) != (route.name in MUTES[condition]):
                raise AssertionError(key + " unexpected state")
    print(condition, report["peaks_nS"], flush=True)
    return report


if __name__ == "__main__":
    with brainstate.environ.context(precision=32):
        results = {c:measure(c) for c in ("neither", "intact")}
    for key in ("rows", "ids"):
        if results["neither"][key] != results["intact"][key]:
            raise AssertionError("Changed network " + key)
    results.update(braincell=braincell.__version__, jax=jax.__version__, device=jax.devices()[0].device_kind,
                   mode="Forced soma pulses. Chemical motif only, no gap. Smoke test, not physiology.")
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
