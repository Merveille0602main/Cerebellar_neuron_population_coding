"""Compare a full PF run with its folded counterpart on the same graph and MF input."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from compare_forward import POPULATIONS, SIMULATION_SETTINGS, _population_stats


def contact_trains(data, name, dt):
    """Return one train per original row, ignoring unwired detectors."""
    lookup = data[f"{name}_contact_detector"]
    ids, times, weights = (data[f"{name}_{field}"] for field in ("detector", "time_ms", "count"))
    ticks = np.rint(times.astype(float) / dt).astype(np.int64)
    np.testing.assert_allclose(ticks * dt, times, atol=1e-5, rtol=1e-6)
    trains = defaultdict(list)
    if (weights < 1).any() or (lookup < 0).any():
        raise ValueError("Invalid detector count or lookup")
    used = set(lookup.tolist())
    for ident, tick, count in zip(ids, ticks, weights, strict=True):
        if ident in used:
            trains[ident].extend([int(tick)] * int(count))
    return [trains[i] for i in lookup]


def contact_stats(a, b, route, dt):
    trains = [contact_trains(data, route, dt) for data in (a, b)]
    changed = shifted = paired = max_shift = 0
    for x, y in zip(*trains, strict=True):
        if len(x) != len(y):
            changed += 1
            continue
        for t, s in zip(x, y, strict=True):
            paired += 1
            shifted += int(t != s)
            max_shift = max(max_shift, abs(t - s))
    return dict(rows=len(trains[0]), contact_weighted_crossings=[sum(map(len, x)) for x in trains],
                rows_with_changed_counts=changed, paired_in_equal_count_rows=paired,
                shifted_crossings=shifted, max_paired_shift_ticks=max_shift if paired else None)


def compare(original, folded):
    first, second = [json.loads((p / "forward_summary.json").read_text(encoding="utf-8"))
                     for p in (original, folded)]
    if (first["granule_pf"], second["granule_pf"]) != ("two_arms", "symmetric_fold"):
        raise ValueError("Expected the two-arm reference followed by its folded variant")
    for key in ("input_sha256", "junction_mode", "receiver_mode", "population_counts", "braincell_runtime",
                "grc_gaba_scales", "diagnostic_current_clamps"):
        if first[key] != second[key]:
            raise ValueError(f"Unmatched {key}")
    for key in SIMULATION_SETTINGS:
        if first["simulation"][key] != second["simulation"][key]:
            raise ValueError(f"Unmatched {key}")
    for key in ("anatomical_contacts", "mechanisms"):
        if {r: t.get(key) for r, t in first["routes"].items()} != {
                r: t.get(key) for r, t in second["routes"].items()}:
            raise ValueError(f"Unmatched route {key}")
    sim = first["simulation"]
    dt = sim["dt_ms"]
    with (np.load(original / "forward_traces.npz") as a,
          np.load(folded / "forward_traces.npz") as b):
        if set(a.files) != set(b.files):
            raise ValueError("Different recorded quantities")
        for k in ("time_ms", "mf_source_ids", "mossy_fibers_time_ms", "mossy_fibers_local_index",
                  "glomerulus_time_ms", "glomerulus_local_index"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        if first["junction_mode"] != "off":
            np.testing.assert_array_equal(a["junction_contact_endpoints"], b["junction_contact_endpoints"])
        populations = {name: _population_stats(a, b, name) for name in POPULATIONS}
        axons, integrals = {}, {}
        for name in sorted(a.files):
            if name.endswith("_contact_detector"):
                route = name.removesuffix("_contact_detector")
                axons[route] = contact_stats(a, b, route, dt)
                if axons[route]["rows"] != first["routes"][route]["anatomical_contacts"]:
                    raise ValueError(f"Unmatched contact count for {route}")
            if name.endswith("_integral_nS_ms"):
                x, y = a[name], b[name]
                if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(f"Invalid conductance integrals for {name}")
                norm = np.linalg.norm(x)
                integrals[name.removesuffix("_integral_nS_ms")] = dict(
                    reference_sum_nS_ms=float(x.sum()), folded_sum_nS_ms=float(y.sum()),
                    max_abs_nS_ms=float(np.abs(x - y).max()),
                    relative_l2=float(np.linalg.norm(x - y) / norm) if norm > 0 else None)
        if len(axons) != 4 or len(integrals) != 9:
            raise ValueError("Expected all four axon routes and nine receptor populations")
    return dict(spec_and_morphology_sha256=first["input_sha256"], runtime=first["braincell_runtime"],
                stimulus=sim["stimulus"], dt_ms=dt, duration_ms=sim["duration_ms"],
                cv_per_cell=[v["control_volumes_per_cell"] for v in (first, second)],
                populations=populations, axons=axons, conductance_integrals=integrals,
                notes=["Paired observation, not a test of biological validity.",
                       "Axon times label steps at wired detectors before chemical delay, not successful releases.",
                       "Conductance integral uses pre-step states in stable target order, not electric charge."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("folded", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.original, args.folded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
