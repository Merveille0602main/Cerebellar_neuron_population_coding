"""Compare an induced granular-layer sample with its parent export (NumPy only).

Run from Simplified-Network with
python anatomy_audit.py --parent ../data/export/balanced --output anatomy.json
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


DEFAULT_SAMPLE = Path(__file__).resolve().parent / "data/spec"
MF, GL, GR, GO = "mossy_fibers", "glomerulus", "granule_cell", "golgi_cell"
RELAY, EXC, FF = "mossy_to_glomerulus", "glomerulus_to_granule", "glomerulus_to_golgi"
AA, PF = "ascending_axon_to_golgi", "parallel_fiber_to_golgi"
INH, REC, GAP = "golgi_to_granule", "golgi_to_golgi", "gap_goc"
ROUTES = {RELAY: (MF, GL), EXC: (GL, GR), FF: (GL, GO), AA: (GR, GO),
          PF: (GR, GO), INH: (GO, GR), REC: (GO, GO), GAP: (GO, GO)}


def load_spec(root):
    ids, xyz, rows = {}, {}, {}
    for name in (MF, GL, GR, GO):
        with np.load(root / "populations" / f"{name}.npz", allow_pickle=False) as z:
            values = z["source_ids"]
            if values.ndim != 1 or values.dtype.kind not in "iu" or len(np.unique(values)) != len(values):
                raise ValueError(f"{name}: expected distinct integer IDs")
            order = np.argsort(values)
            ids[name] = values[order]
            if name != MF:
                points = z["positions_um"]
                if points.shape != (len(values), 3) or not np.isfinite(points).all():
                    raise ValueError(f"{name}: invalid coordinates")
                xyz[name] = points[order]
    for route, (pre, post) in ROUTES.items():
        with np.load(root / "connectivity" / f"{route}.npz", allow_pickle=False) as z:
            cells = z["cell_pairs"]
            parts = [cells]
            if route != RELAY or "compartment_pairs" in z:
                parts.append(z["compartment_pairs"])
            if any(a.shape != (len(cells), 2) or a.dtype.kind not in "iu" for a in parts):
                raise ValueError(f"{route}: invalid endpoint array")
            for col, name in enumerate((pre, post)):
                if not np.isin(cells[:, col], ids[name]).all():
                    raise ValueError(f"{route}: unknown {name} endpoint")
            rows[route] = np.column_stack(parts)
    if not np.array_equal(np.sort(rows[RELAY][:, 1]), ids[GL]):
        raise ValueError("Each glomerulus must have exactly one mossy parent")
    return ids, xyz, rows


def stats(values):
    a = np.asarray(values)
    if not a.size:
        return {"n": 0}
    q = np.percentile(a, [0, 10, 50, 90, 100])
    result = dict(n=len(a), mean=float(a.mean()), sd=float(a.std()), zero=int((a == 0).sum()),
                  **dict(zip(("min", "p10", "median", "p90", "max"), q.tolist())))
    if a.dtype.kind in "iu":
        result["sum"] = int(a.sum())
        counts = Counter(a.tolist())
        if len(counts) <= 32:
            result["histogram"] = dict(sorted(counts.items()))
    return result


def degrees(pairs, col, population):
    names, counts = np.unique(pairs[:, col], return_counts=True)
    result = np.zeros(len(population), dtype=np.int64)
    chosen = np.isin(names, population)
    result[np.searchsorted(population, names[chosen])] = counts[chosen]
    return result


def compare_route(original, sample, populations, selected):
    """Restrict only the measured side for matched-parent degrees."""
    edges, multiplicity = np.unique(original, axis=0, return_counts=True)
    kept_edges, kept_mult = np.unique(sample, axis=0, return_counts=True)
    result = {"rows_per_directed_pair": {"parent": stats(multiplicity), "sample": stats(kept_mult)}}
    for i, direction in enumerate(("out", "in")):
        result[direction] = {}
        for metric, full, cut in (("partners", edges, kept_edges), ("rows", original, sample)):
            initial = degrees(full, i, populations[i])
            matched = initial[np.searchsorted(populations[i], selected[i])]
            observed = degrees(cut, i, selected[i])
            result[direction][metric] = {
                "parent": stats(initial), "same_ids_in_parent": stats(matched), "sample": stats(observed),
                "retention": float(observed.sum() / matched.sum()) if matched.sum() else None,
                "lost_last": int(((matched > 0) & (observed == 0)).sum()),
            }
    return result


def recurrent(rows, gap):
    same = rows[:, 0] == rows[:, 1]
    out = dict(self_rows=int(same.sum()), self_cells=len(np.unique(rows[same, 0])),
               excess_identical_endpoint_rows=len(rows) - len(np.unique(rows, axis=0)))
    if gap:
        records = Counter(map(tuple, rows.tolist()))
        for (a, b, x, y), count in records.items():
            if records[b, a, y, x] != count or (a, x) == (b, y):
                raise ValueError(f"Unpaired gap endpoint {(a, b, x, y)}")
        between = rows[rows[:, 0] < rows[:, 1], :2]
        out.update(mirror_verified=True, physical_contacts=len(rows) // 2,
                   within_cell_contacts=int(same.sum()) // 2, between_cell_contacts=len(between),
                   unordered_cell_pairs=len(np.unique(between, axis=0)),
                   contacts_per_unordered_pair=stats(np.unique(between, axis=0, return_counts=True)[1]))
    return out


def projections(rows):
    """Count paths through glomeruli separately from distinct upstream MF IDs."""
    relay = rows[RELAY][np.argsort(rows[RELAY][:, 1])]
    pairs = {k: v[:, :2] for k, v in rows.items()}
    for key, route in (("mf_via_glom_to_granule", EXC), ("mf_via_glom_to_golgi", FF)):
        gl, post = pairs[route].T
        pairs[key] = np.column_stack((relay[np.searchsorted(relay[:, 1], gl), 0], post))
    pairs["aa_or_pf"] = np.vstack((pairs[AA], pairs[PF]))
    for route in (REC, GAP):
        a = pairs[route]
        pairs[route + "_between_cells"] = a[a[:, 0] != a[:, 1]]
    return pairs


def coupling(pairs, granules, golgi):
    emitted = np.isin(granules, pairs["aa_or_pf"][:, 0])
    inhibited = np.isin(granules, pairs[INH][:, 1])
    outputs = set(map(tuple, pairs["aa_or_pf"].tolist()))
    inputs = set(map(tuple, pairs[INH][:, ::-1].tolist()))
    return {
        "grc_without_goc_input": int((~inhibited).sum()),
        "grc_without_goc_target": int((~emitted).sum()),
        "grc_isolated_from_goc": int((~emitted & ~inhibited).sum()),
        "grc_with_both_directions": int((emitted & inhibited).sum()),
        "reciprocal_grc_goc_pairs_on_selected_grc": sum(a in set_gr for a, _ in outputs & inputs)
            if (set_gr := set(granules.tolist())) else 0,
        "goc_without_grc_input": int((~np.isin(golgi, pairs["aa_or_pf"][:, 1])).sum()),
        "goc_without_grc_target": int((~np.isin(golgi, pairs[INH][:, 0])).sum()),
    }


def shared_inputs(pairs, ids, xyz):
    """Pairwise computations are limited to the sampled readout population."""
    if len(ids) > 1024:
        return {"skipped": "Pairwise analysis limited to 1024 readouts to bound memory."}
    left, right = np.triu_indices(len(ids), 1)
    distance = np.linalg.norm(xyz[left] - xyz[right], axis=1)
    shared = {}
    for kind, key in (("mf", "mf_via_glom_to_granule"), ("glomerulus", EXC), ("goc", INH)):
        connections = pairs[key]
        sources, targets = connections[np.isin(connections[:, 1], ids)].T
        names, index = np.unique(sources, return_inverse=True)
        incidence = np.zeros((len(ids), len(names)), dtype=np.int32)
        incidence[np.searchsorted(ids, targets), index] = 1
        shared[kind] = (incidence @ incidence.T)[left, right]
    bins = [0, 30, 60, 90, 120, 210, np.inf]
    result = []
    for lo, hi in zip(bins, bins[1:]):
        mask = (distance >= lo) & (distance < hi)
        result.append(dict(from_um=lo, below_um=None if np.isinf(hi) else hi,
                           pairs=int(mask.sum()), **{k: stats(v[mask]) for k, v in shared.items()}))
    return result


def two_step(pairs, readouts):
    """Two-edge walks into core GrCs. One path per partner triple, no contact weights."""
    goc_grc = np.unique(pairs[INH][np.isin(pairs[INH][:, 1], readouts)], axis=0)
    mids, targets = goc_grc.T
    index = np.searchsorted(readouts, targets)
    totals = {}
    for leg in (AA, PF, "aa_or_pf", "mf_via_glom_to_golgi"):
        incoming = Counter(np.unique(pairs[leg], axis=0)[:, 1])
        counts = np.zeros(len(readouts), dtype=np.int64)
        np.add.at(counts, index, [incoming[i] for i in mids])
        totals[leg] = counts
    return totals


def path_audit(parent, sub, readouts):
    before, after = (two_step(p, readouts) for p in (parent, sub))
    comparison = {}
    for name, all_counts in before.items():
        current = after[name]
        if np.any(current > all_counts):
            raise ValueError("An induced subgraph cannot add two-step paths")
        mask = all_counts > 0
        comparison[name] = dict(parent_paths=int(all_counts.sum()), retained_paths=int(current.sum()),
                                retention=float(current.sum() / all_counts.sum()) if mask.any() else None,
                                cells_with_no_parent_path=int((~mask).sum()),
                                cell_retention=stats(current[mask] / all_counts[mask]))
    return comparison


def audit(parent, sample=DEFAULT_SAMPLE):
    full, xyz, original = load_spec(Path(parent))
    sub, points, cut = load_spec(Path(sample))
    for pop, ids in sub.items():
        if not np.isin(ids, full[pop]).all():
            raise ValueError(f"{pop}: sample contains unknown IDs")
        if pop in xyz:
            np.testing.assert_array_equal(points[pop], xyz[pop][np.searchsorted(full[pop], ids)])
    for route, (pre, post) in ROUTES.items():
        rows = original[route]
        keep = np.isin(rows[:, 0], sub[pre]) & np.isin(rows[:, 1], sub[post])
        np.testing.assert_array_equal(cut[route], rows[keep], err_msg=f"{route}: induced rows differ")
    before, after = projections(original), projections(cut)
    manifest = json.loads((Path(sample) / "manifest.json").read_text(encoding="utf-8"))
    core = manifest.get("selection", {}).get("core_ids", {})
    readout = np.sort(np.asarray(core.get(GR, sub[GR]), dtype=np.int64))
    if len(np.unique(readout)) != len(readout) or not np.isin(readout, sub[GR]).all():
        raise ValueError("Invalid GrC readout IDs")
    positions = points[GR][np.searchsorted(sub[GR], readout)]
    endpoints = {**ROUTES, "mf_via_glom_to_granule": (MF, GR), "mf_via_glom_to_golgi": (MF, GO),
                 "aa_or_pf": (GR, GO), REC + "_between_cells": (GO, GO), GAP + "_between_cells": (GO, GO)}
    routes = {key: compare_route(before[key], after[key], (full[a], full[b]), (sub[a], sub[b]))
              for key, (a, b) in endpoints.items()}
    no_input = ~np.isin(sub[GR], after[INH][:, 1])
    nearest = np.linalg.norm(points[GR][:, None] - points[GO][None, :], axis=-1).min(axis=1)
    return {
        "verified": "Exact induced cell and compartment rows in original order, IDs and coordinates.",
        "definitions": [
            "Degrees include zero-degree members. SD uses the population denominator.",
            "Same IDs in parent restricts the degree-bearing endpoint only. Retention uses matched totals.",
            "Partners are distinct directed cell pairs. Rows preserve multiplicities and include loops unless filtered.",
            "Gap rows are directed. Physical counts require matched reverse records including compartment IDs.",
            "Shared inputs count distinct sources per unordered pair of readout GrCs, binned by soma distance.",
            "Two-step paths count distinct source-GoC-readout triples, including returns to the same GrC. "
            "No multiplicity, activity, gain, or timing weights. Only shared inputs and two-step paths "
            "use core IDs when present. All other matched statistics use all selected cells.",
        ],
        "population_sizes": {k: {"parent": len(v), "sample": len(sub[k])} for k, v in full.items()},
        "routes": routes,
        "recurrent": {k: {"parent": recurrent(original[k], k == GAP), "sample": recurrent(cut[k], k == GAP)}
                      for k in (REC, GAP)},
        "coupling": {"parent": coupling(before, full[GR], full[GO]),
                     "same_ids_in_parent": coupling(before, sub[GR], sub[GO]),
                     "sample": coupling(after, sub[GR], sub[GO])},
        "readout_grc_count": len(readout),
        "two_step_via_goc_to_readout_grc": path_audit(before, after, readout),
        "shared_inputs": {"same_ids_in_parent": shared_inputs(before, readout, positions),
                          "sample": shared_inputs(after, readout, positions)},
        "structural_negative_control": {
            "scope": "At fixed input events and initial state, changing only GoC to GrC GABA strength "
                     "should leave these GrCs unchanged in the sampled circuit. Groups are spatially confounded.",
            "grc_ids": sub[GR][no_input].tolist(),
            "lost_all_goc_input_after_sampling": int((no_input & np.isin(sub[GR], before[INH][:, 1])).sum()),
            "nearest_sampled_goc_um_without_input": stats(nearest[no_input]),
            "nearest_sampled_goc_um_with_input": stats(nearest[~no_input]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.parent, args.sample)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(ROUTES)} routes and wrote {args.output}")


if __name__ == "__main__":
    main()
