"""Audit eight anatomical projections and the boundary upstream of each GrC readout.

python -B validation_v2/circuit_audit.py [--parent data/full-v2/spec]
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE.parent))
from anatomy_audit import (AA, EXC, FF, GAP, GL, GO, GR, INH, MF, PF, REC, RELAY, ROUTES,
                           load_spec, projections, recurrent)

CASES = ("feedback-v1", "local-v1", "spec", "legacy-v1", "legacy-feedback-v1")
MF_GR, MF_GO = "mf_via_glom_to_granule", "mf_via_glom_to_golgi"
AX = "aa_or_pf"
MD5 = "f0e17f89718c05756eb07a5da77b5c4c"


def compare(old, new):
    """Compare aligned, nonnegative counts on exactly the same receiver/source IDs."""
    if old.shape != new.shape or (new > old).any() or (new < 0).any():
        raise ValueError("Invalid per-ID counts in induced graph")
    total, kept = int(old.sum()), int(new.sum())
    return dict(n=len(old), parent=total, kept=kept, fraction=kept / total if total else None,
                parent_zero=int((old == 0).sum()), zero=int((new == 0).sum()),
                lost_all=int(((old > 0) & (new == 0)).sum()), incomplete=int((new < old).sum()))


class Graph:
    def __init__(self, root, parent=None):
        meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if meta.get("source_md5") != MD5:
            raise ValueError("Unexpected source declaration")
        ids, xyz, rows = load_spec(root)
        self.ids, self.xyz, self.rows = ids, xyz, rows
        raw = meta.get("selection", {}).get("core_ids", {})
        self.core = {k: np.sort(np.asarray(raw.get(k, ids[k]), dtype=np.int64)) for k in (GR, GO)}
        for k, selected in self.core.items():
            if len(np.unique(selected)) != len(selected) or not np.isin(selected, ids[k]).all():
                raise ValueError(f"Unknown or repeated {k} in core")
        if parent is not None:
            for k in ids:
                pos = np.searchsorted(parent.ids[k], ids[k])
                np.testing.assert_array_equal(parent.ids[k][pos], ids[k])
                if k in xyz:
                    np.testing.assert_array_equal(parent.xyz[k][pos], xyz[k])
            for k in (MF, GL):
                np.testing.assert_array_equal(ids[k], parent.ids[k])
        self.morph = {}
        for key, (a, b) in ROUTES.items():
            if key != RELAY:
                with np.load(root / "connectivity" / f"{key}.npz", allow_pickle=False) as z:
                    self.morph[key] = z["morphology_pairs"]
            if parent is not None:
                x = parent.rows[key]
                keep = np.isin(x[:, 0], ids[a]) & np.isin(x[:, 1], ids[b])
                np.testing.assert_array_equal(x[keep], rows[key], err_msg=key)
                if key != RELAY:
                    np.testing.assert_array_equal(parent.morph[key][keep], self.morph[key], err_msg=key)

        # Work with global ID pairs. Ignore cached edge counts and local index arrays.
        self.pairs = projections(rows)
        self.ends = {**ROUTES, AX: (GR, GO), MF_GR: (MF, GR), MF_GO: (MF, GO),
                     REC + "_between_cells": (GO, GO), GAP + "_between_cells": (GO, GO)}
        self.degree = {}
        for k, (pre, post) in self.ends.items():
            pairs = self.pairs[k]
            edges = np.unique(pairs, axis=0)
            for j, pop in enumerate((pre, post)):
                for label, table in (("partners", edges), ("contacts", pairs)):
                    indices = np.searchsorted(ids[pop], table[:, j])
                    self.degree[k, j, label] = np.bincount(indices, minlength=len(ids[pop]))

    def matrix(self, key):
        """Rows are presynaptic IDs, columns postsynaptic IDs."""
        pre, post = self.ends[key]
        x, y = self.pairs[key].T
        out = np.zeros((len(self.ids[pre]), len(self.ids[post])), dtype=np.int32)
        np.add.at(out, (np.searchsorted(self.ids[pre], x), np.searchsorted(self.ids[post], y)), 1)
        return out

    def readout_inputs(self, key, core):
        x, y = self.pairs[key].T
        keep = np.isin(y, core)
        mat = np.zeros((len(core), len(self.ids[self.ends[key][0]])), dtype=np.int32)
        np.add.at(mat, (np.searchsorted(core, y[keep]), np.searchsorted(self.ids[self.ends[key][0]], x[keep])), 1)
        return mat

    def claw_audit(self):
        # In the published GrC morphology, inhibitory and excitatory terminals occupy
        # consecutive segments of the same dendrite. Check the mapping on every row.
        def slot(k, first):
            _, gr, _, tip = self.rows[k].T
            d, rem = np.divmod(tip - first, 9)
            if rem.any() or (d < 0).any() or (d >= 4).any():
                raise ValueError("Unexpected GrC dendrite endpoints")
            return 4 * np.searchsorted(self.ids[GR], gr) + d

        exc, inh = slot(EXC, 121), slot(INH, 120)
        np.testing.assert_array_equal(np.sort(exc), np.arange(4 * len(self.ids[GR])))
        if len(np.unique(inh)) != len(inh):
            raise ValueError("More than one GABA row per GrC claw")
        gl = np.empty_like(exc)
        gl[exc] = np.searchsorted(self.ids[GL], self.rows[EXC][:, 0])
        src = np.full(len(self.ids[GL]), -1)
        src[gl[inh]] = self.rows[INH][:, 0]
        np.testing.assert_array_equal(src[gl[inh]], self.rows[INH][:, 0])
        np.testing.assert_array_equal(np.flatnonzero(src[gl] >= 0), np.sort(inh))
        return dict(used_glomeruli=len(np.unique(gl)), inhibitory_glomeruli=int((src >= 0).sum()),
                    inhibitory_claws=len(inh), same_goc_on_all_retained_claws_verified=True)


def degrees(parent, graph, scope):
    out = {}
    for (name, j, metric), values in graph.degree.items():
        k = graph.ends[name][j]
        if k in scope:
            old = parent.degree[name, j, metric][np.searchsorted(parent.ids[k], scope[k])]
            new = values[np.searchsorted(graph.ids[k], scope[k])]
            out.setdefault(name, {}).setdefault(("out", "in")[j], {})[metric] = compare(old, new)
    return out


def walks(graph, core):
    """Integer products count ordered walks, never treating distinct routes as independent events."""
    read = np.searchsorted(graph.ids[GR], core)
    aa, pf = graph.matrix(AA), graph.matrix(PF)
    feedback, inhibition = aa + pf, graph.matrix(INH).T
    middle = inhibition[read].any(axis=0)
    drivers = feedback[:, middle].any(axis=1)
    records = {}
    for basis in ("partners", "contacts"):
        def weight(a):
            return (a > 0).astype(np.int32) if basis == "partners" else a

        f, h = weight(feedback), weight(inhibition)
        o, i = f[read], h[read]
        totals = dict(inhibitory=i.sum(1), output=o.sum(1), reciprocal=(o * i).sum(1),
                      AA=weight(aa).sum(0) @ i.T, PF=weight(pf).sum(0) @ i.T,
                      feedback=f.sum(0) @ i.T,
                      upstream_inhibition=h.sum(1) @ f @ i.T,
                      four_step=f.sum(0) @ h.T @ f @ i.T)
        for origin, direct, indirect in (("mf", MF_GR, MF_GO), ("glom", EXC, FF)):
            drive = weight(graph.matrix(indirect))
            shared = weight(graph.readout_inputs(direct, core)) @ drive
            totals[origin + "_feedforward"] = drive.sum(0) @ i.T
            totals[origin + "_shared_with_direct"] = (shared * i).sum(1)
        for tag, leg in (("chemical", REC), ("electrical", GAP)):
            side = weight(graph.matrix(leg + "_between_cells"))
            totals[tag + "_incoming"] = side.sum(0) @ i.T
            totals[tag + "_three_step"] = f.sum(0) @ side @ i.T
            totals[tag + "_closed"] = ((o @ side) * i).sum(1)
        records[basis] = totals
    return records, graph.ids[GR][drivers], graph.ids[GO][middle]


def driver_audit(parent, graph, old, kept):
    """Match distinct AA/PF drivers to their own inhibitory inputs, conditioning on driver retention."""
    if not np.isin(kept, old).all():
        raise ValueError("Unexpected new feedback source")
    out = dict(parent=len(old), retained=len(kept), omitted=len(old) - len(kept))
    for metric in ("partners", "contacts"):
        a = parent.degree[INH, 1, metric][np.searchsorted(parent.ids[GR], kept)]
        b = graph.degree[INH, 1, metric][np.searchsorted(graph.ids[GR], kept)]
        out[metric] = compare(a, b)
    return out


def isolation(graph, core):
    ix = np.searchsorted(graph.ids[GR], core)
    inputs = graph.degree[INH, 1, "partners"][ix] > 0
    outputs = graph.degree[AX, 0, "partners"][ix] > 0
    return dict(no_inhibition=int((~inputs).sum()), no_output_to_goc=int((~outputs).sum()),
                isolated_from_goc=int((~inputs & ~outputs).sum()), both=int((inputs & outputs).sum()))


def summarize(parent, graph, case):
    read = graph.core[GR]
    baseline, drivers, mids = walks(parent, read)
    current, kept, kept_mids = walks(graph, read)
    results = {}
    for basis, reference in baseline.items():
        results[basis] = {key: compare(a, current[basis][key]) for key, a in reference.items()}
    if case != "spec":
        for key in ("inhibitory", "output", "reciprocal", "mf_feedforward",
                    "glom_shared_with_direct", "chemical_closed", "electrical_closed"):
            for basis in results:
                np.testing.assert_array_equal(baseline[basis][key], current[basis][key])
    if case in ("feedback-v1", "legacy-feedback-v1"):
        np.testing.assert_array_equal(mids, kept_mids)
        for key in (AA, PF, FF):
            # Equality of both incident legs certifies every source/middle/target
            # tuple, including multiplicities and exact compartment endpoints.
            a, b = parent.rows[key], graph.rows[key]
            np.testing.assert_array_equal(a[np.isin(a[:, 1], mids)], b[np.isin(b[:, 1], mids)])
        for basis in results:
            np.testing.assert_array_equal(baseline[basis]["feedback"], current[basis]["feedback"])
    return {
        "counts": {k: len(v) for k, v in graph.ids.items()},
        "core_goc": graph.core[GO].tolist(), "intermediate_goc": kept_mids.tolist(),
        "degrees": degrees(parent, graph, graph.ids), "core_degrees": degrees(parent, graph, graph.core),
        "isolation": {"all_retained": isolation(graph, graph.ids[GR]), "core": isolation(graph, read),
                      "same_core_in_parent": isolation(parent, read)},
        "goc_connections": {k: recurrent(graph.rows[k], k == GAP) for k in (REC, GAP)},
        "claws": graph.claw_audit(), "walks": results, "drivers": driver_audit(parent, graph, drivers, kept),
        "partner_walks_by_grc": {"id": read.tolist(), **{k: v.tolist() for k, v in current["partners"].items()}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DATA / "full-v2/spec")
    parser.add_argument("--output", type=Path, default=HERE / "circuit.json")
    args = parser.parse_args()
    parent = Graph(args.parent)
    if (len(parent.ids[GR]), len(parent.ids[GO])) != (28615, 70):
        raise ValueError("Expected the full published granular layer")
    report = dict(source_md5_declared=MD5, scope=[
        "Verified the eight induced tables in parent order including original cell, compartment and morphology pairs.",
        "Degree denominators are matched ID sets on one side. Core uses only declared GrC/GoC IDs. "
        "Zero and incomplete count individual IDs. Empty retention is null.",
        "Walks end on the same 256 core GrCs. Partners count distinct node sequences, contacts count products "
        "of row multiplicities. AA and PF merge only in partner counts. MF edges collapse the relay leg.",
        "Shared inputs have the same MF or glomerulus on the direct and feedforward legs. "
        "Claws refer to paired BSB dendrite indices, not ultrastructural measurements.",
        "Upstream inhibition starts GoC-GrC-GoC. Four step starts GrC-GoC-GrC-GoC. Revisited nodes are allowed.",
        "Side edges are between different GoCs. Incoming begins GoC-GoC, three step begins GrC-GoC-GoC. "
        "Closed requires the starting GrC be the target. Electrical edges use one oriented traversal.",
        "Drivers are distinct AA/PF sources to GoCs inhibiting the core. Their own input comparison "
        "conditions on the source still driving at least one such GoC. Walk counts do not measure functional gain.",
    ], parent={"goc_connections": {k: recurrent(parent.rows[k], k == GAP) for k in (REC, GAP)},
               "claws": parent.claw_audit(), "isolation": isolation(parent, parent.ids[GR])}, cases={})
    cores = {}
    for case in CASES:
        graph = Graph(DATA / "spec" if case == "spec" else DATA / case / "spec", parent)
        family = "local" if case in ("local-v1", "feedback-v1") else "legacy"
        expected = cores.setdefault(family, graph.core)
        for k in (GR, GO):
            np.testing.assert_array_equal(expected[k], graph.core[k])
        report["cases"][case] = summarize(parent, graph, case)
        print(case, report["cases"][case]["drivers"]["partners"])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
