"""Opt-in calibrated_v1 network with just the GrC template replaced.

Run in a dedicated process. Keep the trial context open through build and
integration just like model_v1.profile(). No calibration files or input graphs
are written. The CLI checks wiring only, without any integration or CUDA setup.
"""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import os

if __name__ == "__main__":
    os.environ["JAX_PLATFORMS"] = "cpu"

import reduced  # local project and BrainCell search paths
import numpy as np
import brainstate as bs
from braincell.network.event import _resolve_cell_location_cvs
from cerebellar_reproduction import paper_granule_cell as pgc
from cerebellar_reproduction.morphology_mapping import _load_bsb_branches
from network import LocsetMask, layer, u
from protocol import GRC, GOC, SIM, SPEC, SEED
import model_v1

SHAPE = SIM / "data/morphologies.hdf5"
ORIGINAL_MAPPING = layer._folded_mapping
PF = "parallel_fiber_to_golgi"
AA = "ascending_axon_to_golgi"
ROWS = {PF: 63552, AA: 22431, "golgi_to_granule": 96887, "glomerulus_to_granule": 114460}


def projected_mapping(source_hdf5, folded):
    """Only expose original HDF5 sites with unchanged folded geometry.

    Tapered sections can reuse a branch name but have different geometry.
    All missing or changed PF sections are deliberately unmapped. A future
    projection to such a section fails through MorphologyMapping.location.
    """
    full = pgc.build_paper_granule_morphology(fold_pf=True)
    ref = ORIGINAL_MAPPING(source_hdf5, full)
    available = {b.name: b for b in folded.branches}
    keep = set()
    for a in full.branches:
        b = available.get(a.name)
        same = b is not None and int(b.index) == int(a.index) and all(
            np.array_equal(getattr(a, key).to_decimal(u.um), getattr(b, key).to_decimal(u.um))
            for key in ("points", "radii_proximal", "radii_distal"))
        if same:
            keep.add(int(a.index))
        elif not a.name.startswith("parallel_fiber_"):
            raise ValueError(f"Changed proximal geometry or branch ID for {a.name}")
    sites = {k: v for k, v in ref.locations.items() if v.branch_id in keep}
    missing = tuple(sorted(set(ref.locations) - sites.keys()))
    if ref.unmapped_compartments or len(ref.locations) != 149:
        raise ValueError("Unexpected reference anatomy")
    if not {f"parallel_fiber_{i}" for i in range(13)} <= {s.branch_name for s in sites.values()}:
        raise ValueError("All 13 proximal PF detectors must be retained at their original positions")
    return replace(ref, locations=sites, unmapped_compartments=missing,
                   branch_matches={k: v for k, v in ref.branch_matches.items() if v in keep})


@contextmanager
def trial(model):
    """Provide the ordinary make, load API with calibrated_v1 default settings."""
    if layer._folded_mapping is not ORIGINAL_MAPPING:
        raise RuntimeError("Use one trial profile at a time")
    # The native _make_cells imports pgc.PaperGranuleCell at call time.
    # Hooking that import preserves the calibration wrapper adding tonic GABA.
    with patch.object(pgc, "PaperGranuleCell", reduced.builder(model)), \
         patch.object(layer, "_folded_mapping", projected_mapping), \
         model_v1.profile() as api:
        yield api


def endpoints(cell, mapping, segments):
    branch, x = layer._locations(mapping, segments)
    # Calibrated v1 uses section centres for chemical placement and detection.
    centre = np.full(len(branch), .5)
    cvs = _resolve_cell_location_cvs(cell, LocsetMask.from_columns(branch, centre))
    if np.any((cvs < 0) | (cvs >= cell.n_cv)):
        raise ValueError("Endpoint outside trial cell")
    return branch, x, cvs


def audit(model):
    """Compare all GrC-side endpoints and source indices without allocating the full network."""
    full, test = [
        reduced.builder(kind)(temperature_celsius=32., fold_pf=True, name=label).build().cell
        for kind, label in (("ref", "original"), (model, "candidate"))]
    ref = ORIGINAL_MAPPING(SHAPE, full.morphology)
    candidate = projected_mapping(SHAPE, test.morphology)
    for dropped in candidate.unmapped_compartments:
        try:
            candidate.location(dropped)
        except KeyError:
            continue
        raise AssertionError(f"Unexpected fallback for {dropped}")
    ids = layer._all_populations(SPEC)
    stats = {}
    for route in layer.ROUTES:
        if GRC not in (route.pre, route.post):
            continue
        name = route.name
        path = SPEC / "connectivity" / (name + ".npz")
        with np.load(path, allow_pickle=False) as z:
            global_pairs, local = z["cell_pairs"], z["local_pairs"]
            cp = z["compartment_pairs"]
            np.testing.assert_array_equal(z["edge_pairs"][z["contact_to_edge"]], local)
        if global_pairs.shape != (ROWS[name], 2) or cp.shape != global_pairs.shape:
            raise ValueError(f"Changed contact count for {name}")
        for j, population in enumerate((route.pre, route.post)):
            np.testing.assert_array_equal(np.searchsorted(ids[population], global_pairs[:, j]), local[:, j])
            np.testing.assert_array_equal(ids[population][local[:, j]], global_pairs[:, j])
        is_out = route.pre == GRC
        segments, ix = np.unique(cp[:, 0 if is_out else 1], return_inverse=True)
        ix = ix.reshape(-1)
        src = endpoints(full, ref, segments)
        dst = endpoints(test, candidate, segments)
        for a, b in zip(src, dst, strict=True):
            np.testing.assert_array_equal(a[ix], b[ix])
        for seg in segments:
            if candidate.location(seg) != ref.location(seg):
                raise ValueError(f"Changed segment identity for {name} at {seg}")
        names = {ref.location(i).branch_name for i in segments}
        expected = ({f"parallel_fiber_{i}" for i in range(13)} if name == PF else
                    {"ascending_axon"} if name == AA else {f"dendrite_{i}" for i in range(4)})
        if names != expected or len(np.unique(dst[2])) != len(expected):
            raise ValueError(f"Incomplete detector or receptor coverage for {name}")
        report = dict(rows=len(ix), unique_segments=len(segments), distinct_branches=len(names),
                      cv_ids=np.unique(dst[2]).tolist(), table_sha256=sha256(path.read_bytes()).hexdigest())
        if name == PF:
            # Read distances from the original two-arm anatomy, never from
            # the doubled electrical length of the folded model.
            branches = {b.branch_id: b for b in _load_bsb_branches(SHAPE, "GranuleCell")}
            z_um = []
            for seg in segments:
                site = ref.location(seg)
                branch = branches[site.bsb_branch_id]
                j = site.bsb_segment_index
                z = float(branch.points_um[j:j + 2, 2].mean())
                index = int(site.branch_name.rsplit("_", 1)[1])
                np.testing.assert_allclose(abs(z), 20 * index + 10, rtol=0, atol=1.e-8)
                z_um.append(z)
            report["source_segment_ids"] = segments.tolist()
            report["anatomical_z_um"] = z_um
            report["contacts_per_segment"] = np.bincount(ix).tolist()
        if is_out:
            def indices(branches):
                # Native contact mode sorts rows by target. A voltage detector
                # source is flattened by cell then by sorted unique branch ID.
                order = np.argsort(local[:, 1], kind="stable")
                b, inverse = np.unique(branches[ix], return_inverse=True)
                return (local[:, 0] * len(b) + inverse.reshape(-1))[order]
            np.testing.assert_array_equal(indices(src[0]), indices(dst[0]))
            report["detector_indices_exact"] = True
        stats[name] = report
    if stats.keys() != ROWS.keys():
        raise ValueError("Missing route")
    return dict(model=model, reference_cv=int(full.n_cv), trial_cv=int(test.n_cv),
                full_v2_GrC_contacts=sum(ROWS.values()), routes=stats,
                omitted_or_regridded_bsb_segments=len(candidate.unmapped_compartments),
                max_pf_detector_distance_um=max(map(abs, stats[PF]["anatomical_z_um"])),
                chemical_branch_x=.5,
                scope="All full-v2 GrC endpoint tables checked. No membrane simulation.")


def mini(profile):
    """Fingerprint the actual native placements in the published small chemical motif."""
    signature = {}

    def capture(*args, **kwargs):
        placed = original(*args, **kwargs)
        route = args[4]
        arrays = [placed.source_index, placed.receiver_index, placed.target_indices]
        if route.pre in (GRC, GOC):
            arrays.append(placed.source.cv_id[placed.source_index])
        for key in placed.mechanisms.values():
            receptor = placed.target.synapses[key]
            arrays.extend([receptor.population_index, receptor.branch_id, receptor.cv_id,
                           receptor.branch_x])
        signature[route.name] = sha256(b"".join(np.asarray(v).tobytes() for v in arrays)).hexdigest()
        return placed

    original = layer._place_route
    with profile as (make, load), patch.object(layer, "_place_route", capture):
        net, ids, meta = make("no_gap", mini=True, init=False)
        _, _, inputs = load(net, ids, SEED, False, mini=True)
        if not ROWS.keys() <= signature.keys():
            raise ValueError("Incomplete mini circuit")
        return dict(contacts=meta["contacts"], rows=int(net.connections.n_rows),
                    grc_cv=int(net.populations[GRC].cell.n_cv), goc_cv=int(net.populations[GOC].cell.n_cv),
                    classes=meta["receptor_classes"], placement_sha256=signature, input=inputs,
                    ids={k: v.tolist() for k, v in ids.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    bs.environ.set(precision=64)
    stats = audit(args.model)
    if not args.audit_only:
        before = (pgc.PaperGranuleCell, layer._folded_mapping, layer._make_cells, layer._place_route)
        baseline = mini(model_v1.profile())
        candidate = mini(trial(args.model))
        if baseline.pop("grc_cv") != stats["reference_cv"] or candidate.pop("grc_cv") != stats["trial_cv"]:
            raise ValueError("Unexpected GrC model in native circuit")
        if candidate != baseline:
            raise ValueError("Native mini wiring mismatch: " + str(
                [k for k in baseline if baseline[k] != candidate[k]]))
        if before != (pgc.PaperGranuleCell, layer._folded_mapping, layer._make_cells, layer._place_route):
            raise RuntimeError("Unrestored network hook")
        stats["mini_no_gap"] = dict(exact=True, **candidate)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.model, stats["trial_cv"], stats["full_v2_GrC_contacts"], args.out)


if __name__ == "__main__":
    main()
