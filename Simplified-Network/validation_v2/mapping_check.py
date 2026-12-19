"""CPU-only endpoint and compartment audit. No simulation or parameter changes."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
DATA = SIM / "data"
H5 = DATA / "morphologies.hdf5"
ASSETS = SIM / "assets/braincell"
os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="-1")
sys.path[:0] = [str(SIM.parent / "vendor/braincell"), str(SIM.parent / "src"), str(SIM), str(ASSETS)]

import braincell as bc
import brainunit as u
import jax
from braincell.filter import LocsetMask
from braincell.network.event import _resolve_cell_location_cvs
from cerebellar_reproduction import granular_layer as layer
from cerebellar_reproduction.morphology_mapping import build_morphology_mapping, _load_bsb_branches
from examples.neuron_compare.cell.goc_ma2020.parameters import dend_region_name
from anatomy_audit import AA, EXC, FF, GAP, GL, GO, GR, INH, PF, REC, load_spec
from junction import mapped_contacts

SPECS = {name: DATA / name / "spec" for name in ("full-v2", "feedback-v1", "local-v1",
                                                  "legacy-v1", "legacy-feedback-v1")}
SPECS["spec"] = DATA / "spec"
ONE = {pop: np.array([0]) for pop in layer.POPULATIONS}


def summary(values):
    keys = ("min", "p10", "median", "p90", "max")
    return dict(n=len(values), **dict(zip(keys, np.percentile(values, [0, 10, 50, 90, 100]).tolist())))


def templates(folded):
    cells, morph = layer._make_cells(ASSETS, ONE, 32.0, -65.0, fold_pf=folded)
    mapping = {GO: build_morphology_mapping(H5, "GolgiCell", morph[GO]),
               GR: layer._folded_mapping(H5, morph[GR]) if folded else
                   build_morphology_mapping(H5, "GranuleCell", morph[GR])}
    info = {}
    for kind in (GR, GO):
        m = mapping[kind]
        if m.unmapped_compartments:
            raise ValueError(f"Unmapped {kind} segments: {m.unmapped_compartments}")
        info[kind] = dict(transform=m.transform_name, branches=len(morph[kind].branches),
                          mapped_segments=len(m.locations), cv_count=int(cells[kind].n_cv))
    return cells, morph, mapping, info


def regions(cell, morphology, mapping):
    # Establish correspondence from geometry rather than assuming matching branch numbers.
    dendrites = [b for b in morphology.branches if b.type == "dendrite"]
    by_id = {int(b.index): j for j, b in enumerate(dendrites)}
    pairs, conflicts = Counter(), []
    tag = np.full(len(mapping.locations), "", dtype="U12")
    painted = np.full(len(mapping.locations), "", dtype="U12")
    for b in _load_bsb_branches(H5, "GolgiCell"):
        if "dendrites" not in b.labels:
            continue
        key = mapping.branch_matches[b.branch_id]
        ordinal = by_id[key]
        if ("basal_dendrites" in b.labels) == ("apical_dendrites" in b.labels):
            raise ValueError(f"Ambiguous labels on branch {b.branch_id}")
        expected = "dend_basal" if "basal_dendrites" in b.labels else "dend_apical"
        name = dend_region_name(ordinal)
        for index in cell.cv_tree.branch_to_cv_ids[key]:
            names = {m.instance_name for m in cell.cvs[index].density_mech}
            required = {"CaHVA_dend_basal"} if name == "dend_basal" else {"Cav2p3_dend_apical", "Cav3p1_dend_apical"}
            if not (required | {"ca_" + name, "Nav_" + name}) <= names:
                raise ValueError(f"Paint mismatch for {key}, {index}: {names}")
        sl = slice(b.compartment_start, b.compartment_start + b.n_compartment)
        tag[sl], painted[sl] = expected, name
        pairs[expected + "_to_" + name] += 1
        if name != expected:
            conflicts.append(dict(bsb=b.branch_id, braincell=key, ordinal=ordinal,
                                  bsb_region=expected, template_region=name))
    if sum(pairs.values()) != 151:
        raise ValueError("Unexpected dendrite count")
    return tag, painted, dict(branch_counts=dict(pairs), disagreements=conflicts,
                              dendritic_CVs_checked=sum(cv.branch_type == "dendrite" for cv in cell.cvs))


def resolve(cell, branch_ids, x):
    return _resolve_cell_location_cvs(cell, LocsetMask.from_columns(branch_ids, x))


def placement_checks(cells, mapping):
    # All members share one template. Place one representative row for every distinct
    # presynaptic and postsynaptic BSB segment on one cell of each type.
    from types import SimpleNamespace

    relay = SimpleNamespace(model=bc.EventSequence.from_times([np.array([1.]) * u.ms]))
    source = layer._load_contacts(SPECS["full-v2"])
    probes = {}
    for route in layer.ROUTES:
        if not route.mechanisms:
            continue
        cp = source[route.name].compartments
        indices = np.union1d(*(np.unique(col, return_index=True)[1] for col in cp.T))
        path = layer.Contacts(np.zeros((len(indices), 2), dtype=int), cp[indices])
        placed = layer._place_route(relay, cells, mapping, ONE, route, path,
                                    temperature_celsius=32., receiver_mode="contact", grc_gaba_scales=(1., 1.))
        probes[route.name] = route, placed, path.compartments
    report, detectors = {}, {}
    for name, (route, placed, cp) in probes.items():
        branch, x = layer._locations(mapping[route.post], cp[:, 1])
        post_cv = resolve(cells[route.post], branch, x)
        for receptor in placed.mechanisms.values():
            sites = placed.target.synapses[receptor]
            np.testing.assert_array_equal(sites.cv_id, post_cv, err_msg=receptor)
            np.testing.assert_array_equal(sites.branch_id, branch)
            np.testing.assert_allclose(sites.branch_x, x, rtol=0, atol=1e-7)
        report[name] = dict(rows_tested=len(cp), distinct_post_segments=len(np.unique(cp[:, 1])),
                            receptors=list(placed.mechanisms), native_target_cv_verified=True)
        if route.pre != GL:
            bid, x = layer._locations(mapping[route.pre], cp[:, 0])
            detector = placed.source.cv_id[placed.source_index]
            expected = resolve(cells[route.pre], bid, np.full(len(cp), 0.5))
            np.testing.assert_array_equal(detector, expected)
            at_segment = resolve(cells[route.pre], bid, x)
            size = len(mapping[route.pre].locations)
            lut = np.full((size, 2), -1)
            lut[cp[:, 0]] = np.column_stack((detector, at_segment))
            detectors[name] = lut
            report[name].update(distinct_pre_segments=len(np.unique(cp[:, 0])),
                                native_midpoint_detector_verified=True)
    return report, detectors

def distances(ids, xyz, rows, core, tips):
    # Raw BSB frame, template origin at the published position. A placement diagnostic,
    # not a physical estimate of synaptic cleft width or dendritic electrotonic length.
    gl, gr, _, site = rows[EXC].T
    soma = xyz[GR][np.searchsorted(ids[GR], gr)]
    glom = xyz[GL][np.searchsorted(ids[GL], gl)]
    offset = glom - soma
    report = {}
    for name, mask in (("all", np.ones(len(gr), bool)), ("core", np.isin(gr, core))):
        radii = np.linalg.norm(offset[mask], axis=1)
        report[name] = dict(soma_to_glomerulus_um=summary(radii),
                            tip_to_glomerulus_um=summary(np.linalg.norm((offset - tips[site])[mask], axis=1)),
                            soma_distance_over_13_5_um=int((radii > 13.5).sum()))
    return report


def check_graph(spec, tags, painted, detectors, cells, maps, tips, zeros):
    ids, xyz, rows = load_spec(spec)
    core = json.loads((spec / "manifest.json").read_text()).get("selection", {}).get("core_ids", {}).get(GR, ids[GR])
    result = {"granule_geometry": distances(ids, xyz, rows, core, tips), "goc_targets": {}, "detectors": {}}
    for key in (AA, PF, FF, REC, GAP):
        segments = rows[key][:, 3]
        a, b = tags[segments], painted[segments]
        expected = "dend_apical" if key == PF else "dend_basal"
        result["goc_targets"][key] = dict(
            rows=len(segments), h5_labels=dict(Counter(a.tolist())),
            painted=dict(Counter(b.tolist())), h5_vs_paint=int((a != b).sum()),
            h5_vs_route=int((a != expected).sum()), paint_vs_route=int((b != expected).sum()),
            exceptions=[dict(row_index=int(j), cells=rows[key][j, :2].tolist(), post_segment=int(segments[j]),
                             bsb_branch=maps[GO].location(segments[j]).bsb_branch_id,
                             braincell_branch=maps[GO].location(segments[j]).branch_id)
                        for j in np.flatnonzero((a != expected) | (b != expected))])
    # Physical junctions are represented by mirrored directed rows in the graph.
    endpoints, _, branch, x = mapped_contacts(cells[GO].morphology, spec, H5)
    gap_cv = resolve(cells[GO], branch.ravel(), x.ravel()).reshape(-1, 2)
    b, x = layer._locations(maps[GO], endpoints[..., 1].ravel())
    np.testing.assert_array_equal(resolve(cells[GO], b, x), gap_cv.ravel())
    same = endpoints[:, 0, 0] == endpoints[:, 1, 0]
    result["gap"] = dict(physical=len(endpoints), same_cell=int(same.sum()),
                         same_cell_same_cv=int((same & (gap_cv[:, 0] == gap_cv[:, 1])).sum()),
                         either_end_mismatched=int((tags[endpoints[..., 1]] != painted[endpoints[..., 1]]).any(1).sum()),
                         same_cell_same_cv_endpoints=endpoints[same & (gap_cv[:, 0] == gap_cv[:, 1])].tolist())
    for name, lookup in detectors.items():
        site = rows[name][:, 2]
        mid, local = lookup[site].T
        if (mid < 0).any():
            raise ValueError("Detector probe missing")
        result["detectors"][name] = dict(rows=len(site), same_cv=int((mid == local).sum()),
                                          fraction=float((mid == local).mean()),
                                          midpoint_detector_cvs_per_template=len(np.unique(mid)),
                                          segment_matched_cvs_per_template=len(np.unique(local)))
        if name in (INH, REC):
            result["detectors"][name]["zero_length_bsb_rows"] = int(np.isin(site, zeros).sum())
    return result


def main():
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    report = dict(braincell=bc.__version__, h5_sha256=sha256(H5.read_bytes()).hexdigest(), notes=[
        "No dynamics. One cell of each type per morphology, native contact placement on representatives "
        "spanning every distinct endpoint segment. Statistics weight all original contact rows.",
        "GoC regions use the imported dendritic ordinal and verified regional calcium channels, pump and Nav "
        "instance names on every dendritic CV. Gap target counts include mirrored rows.",
        "Route convention assumes PF apical and all other modeled GoC dendritic contacts basal. Exceptions "
        "are original zero-based table rows, not automatically mapping errors.",
        "Same CV compares the actual presynaptic branch-midpoint detector with the CV of the BSB segment "
        "midpoint on that same branch. Same CV need not mean same electrical point or exact coordinate.",
        "Distances are Euclidean in published xyz coordinates with no wrapping. Tips are raw HDF5 GrC "
        "dendrite endpoints translated by the GrC position. No cell rotation or template deformation. "
        "These reference coordinates do not imply physical apposition or cable path length.",
    ])
    grc = _load_bsb_branches(H5, "GranuleCell")
    tips = np.full((sum(b.n_compartment for b in grc), 3), np.nan)
    for b in grc:
        if "dendrites" in b.labels:
            tips[b.compartment_start + b.n_compartment - 1] = b.points_um[-1]
    zeros = [int(b.compartment_start + j) for b in _load_bsb_branches(H5, "GolgiCell")
             for j in np.flatnonzero((np.diff(b.points_um, axis=0) == 0).all(axis=1))]
    for folded in (False, True):
        cells, morph, mapping, info = templates(folded)
        go, mask, check = regions(cells[GO], morph[GO], mapping[GO])
        placed, lookups = placement_checks(cells, mapping)
        key = "folded" if folded else "original"
        report[key] = dict(templates=info, go_regions=check, placement=placed)
        print(key, info, check["branch_counts"], flush=True)
        if not folded:
            original = lookups
            continue
        report["zero_length_bsb_goc_segments"] = []
        for ident in zeros:
            site = mapping[GO].location(ident)
            cvs = cells[GO].cv_tree.branch_to_cv_ids[site.branch_id]
            report["zero_length_bsb_goc_segments"].append(dict(
                segment=ident, bsb_branch=site.bsb_branch_id, braincell_branch=site.branch_id, x=site.x,
                branch_CVs=len(cvs), cv_lengths_um=[float(cells[GO].cvs[j].length.to_decimal(u.um)) for j in cvs],
            ))
        for name, pair in original.items():
            np.testing.assert_array_equal(pair[:, 0] == pair[:, 1], lookups[name][:, 0] == lookups[name][:, 1])
        report["same_cv_classification_matches_both_templates"] = True
        report["cases"] = {k: check_graph(p, go, mask, lookups, cells, mapping, tips, zeros)
                           for k, p in SPECS.items()}
    (HERE / "mapping.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["cases"]["feedback-v1"], flush=True)


if __name__ == "__main__":
    main()
