"""Independent NumPy replay of AMPA release on archived wired AA/PF events."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from compare_pf import contact_trains

RUNS = ("original", "fold", "optimized-reference", "local")
ROUTES = ("ascending_axon_to_golgi", "parallel_fiber_to_golgi")
DT, DELAY, STOP = 0.05, 1.0, 18.0
TOL = 1e-10


def release(times):
    """Return accepted time, facilitation, residual resources, new release and active pool."""
    y = z = f = previous = 0.0
    rows = []
    for t in times:
        gap = t - previous
        if gap < 0:
            raise ValueError("Non-monotone detector train")
        if rows and gap + 1e-6 < 0.3:  # skip events during the open transmitter pulse
            continue
        a, b = np.exp(-gap / 30.0), np.exp(-gap / 35.1)
        z = z * b + y * (a - b) / (30.0 / 35.1 - 1.0)
        y *= a
        f *= np.exp(-gap / 54.0)
        f += 0.4 * (1 + 30*f) * (np.exp(-5*f) - np.exp(-5))
        increment = f * (1 - y - z)
        y += increment
        rows.append((t, f, 1 - y - z, increment, y))
        previous = t
    return np.asarray(rows).reshape(-1, 5)


def summarize(a, name, meta):
    trains = contact_trains(a, name, DT)
    if len(trains) != meta["routes"][name]["anatomical_contacts"]:
        raise ValueError("Contact table size mismatch")
    total = sum(map(len, trains))
    delay_steps, n = round(DELAY / DT), round(STOP / DT)
    arrivals = [[(k+delay_steps)*DT for k in tr if k + delay_steps < n] for tr in trains]
    replayed = [release(tr) for tr in arrivals]
    ids = np.repeat(np.arange(len(trains)), list(map(len, replayed)))
    x = np.concatenate(replayed)
    if not len(x) or not np.isfinite(x).all() or not all(k >= 0 for tr in trains for k in tr):
        raise ValueError("Invalid replay")
    def counts(mask):
        return {"contacts": len(np.unique(ids[mask])), "events": int(mask.sum())}

    return dict(contacts=len(trains), crossings=total,
                outside_window=total-sum(map(len, arrivals)),
                ignored_during_pulse=sum(map(len, arrivals))-len(x),
                accepted_events=len(x), at_least_two=sum(len(v) >= 2 for v in replayed),
                at_least_three=sum(len(v) >= 3 for v in replayed),
                u_over_one=counts(x[:, 1] > 1+TOL),
                negative_available_after=counts(x[:, 2] < -TOL),
                negative_increment=counts(x[:, 3] < -TOL),
                max_u=float(x[:, 1].max()), min_available_after=float(x[:, 2].min()),
                min_increment=float(x[:, 3].min()), min_y=float(x[:, 4].min()))


def audit():
    assay = json.loads((HERE / "synapse_assay.json").read_text(encoding="utf-8"))
    controls = {str(i): release([0, i, 2*i]).tolist() for i in (3, 10)}
    for receptor in ("GoCAMPA_AA2020", "GoCAMPAPF2020"):
        m = assay["mechanisms"][receptor]
        np.testing.assert_allclose([m["parameters"][k] for k in ("tau_1", "tau_rec", "tau_facil", "U", "Cdur")],
                                   [30, 35.1, 54, 0.4, 0.3], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.asarray(controls["10"])[:, 3], m["resource_check"]["triplet_10ms_delta_y"],
                                   rtol=0, atol=1e-12)
    runs = {}
    inputs = None
    for name in RUNS:
        run = ROOT / "runs/structure-v1" / name
        meta = json.loads((run / "forward_summary.json").read_text(encoding="utf-8"))
        sim = meta["simulation"]
        if (meta["receiver_mode"], sim["dt_ms"], sim["duration_ms"]) != ("contact", DT, STOP):
            raise ValueError(f"Incompatible run {name}")
        path = run / "forward_traces.npz"
        with np.load(path) as a:
            np.testing.assert_allclose(a["time_ms"], np.arange(round(STOP/DT))*DT, atol=1e-5, rtol=0)
            keys = ("mf_source_ids", "mossy_fibers_local_index", "mossy_fibers_time_ms",
                    "glomerulus_local_index", "glomerulus_time_ms")
            if inputs is None:
                inputs = {k: a[k] for k in keys}
            for key in keys:
                np.testing.assert_array_equal(inputs[key], a[key])
            runs[name] = dict(traces_sha256=sha256(path.read_bytes()).hexdigest(),
                              pf=meta["granule_pf"], routes={r: summarize(a, r, meta) for r in ROUTES})
    return dict(protocol="Contact-weighted detector crossings. Add 1 ms and retain [0,18) ms. "
                         "Independent deterministic AMPA replay only, not direct observations of release.",
                dt_ms=DT, threshold_tolerance=TOL, control_columns=["arrival_ms", "u", "available_after",
                "new_release", "y"], triplet_controls_by_isi_ms=controls, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    text = json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    if args.save:
        Path(__file__).with_suffix(".json").write_text(text, encoding="utf-8")
    else:
        print(text, end="")
