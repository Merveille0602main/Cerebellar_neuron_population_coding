"""Derive GrC cable port currents from the calibrated 64-CV voltage records.

Usage: python -B pf_port_reference.py --raw /path/to/ports
       python -B pf_port_reference.py --verify

The input files are dev_0.025_ref and challenge_0.025_ref (JSON and NPY).
The recording must include all 50 folded PF voltage columns. The default
exports the five structural groups. No membrane dynamics are re-simulated.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "port_reference"
ROOT = HERE.parents[1]
PAPER = ROOT / "src/cerebellar_reproduction/paper_granule_cell.py"
PARAMETERS = HERE.parent / "assets/braincell/examples/neuron_compare/cell/grc_ma2020/parameters.py"
DT = 0.025
LEVEL = -20.
KEEP = np.array([0, 3, 6, 9, 13])
SITES = ["aa117"] + [f"pf{10 + 20*i}" for i in range(50)]
BANKS = {"dev": (25, 120.), "challenge": (60, 240.)}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def literal(path, name):
    for statement in ast.parse(path.read_text(encoding="utf8")).body:
        if (isinstance(statement, ast.Assign)
                and getattr(statement.targets[0], "id", None) == name):
            return float(ast.literal_eval(statement.value))
    raise KeyError(name)


def geometry():
    """Obtain all 14 possible cut conductances and check the compiled geometry.

    Each adjacent pair is separated by one massless node in the folded
    chain. BrainCell assembles the half-CV edges in _compute/cable.py then
    eliminates algebraic rows in quad/_staggered.py. A two-neighbor boundary
    has a Schur complement equal to two resistances in series. At keep=0 the
    AA half is shared by both physical PF arms, so only the distal halves
    are in parallel before the series reduction.
    """
    ra = literal(PARAMETERS, "RA_OHM_CM")
    aa = literal(PAPER, "PAPER_ASCENDING_AXON_LENGTH_UM") / literal(
        PAPER, "PAPER_ASCENDING_AXON_NSEG")
    da = literal(PAPER, "PAPER_ASCENDING_AXON_DIAMETER_UM")
    pf = literal(PAPER, "PAPER_PARALLEL_FIBER_SECTION_LENGTH_UM")
    dp = literal(PAPER, "PAPER_PARALLEL_FIBER_DIAMETER_UM")
    compiled = json.loads((RESULTS / "geometry.json").read_text(encoding="utf8"))["ref"]
    np.testing.assert_allclose(compiled["pf_apparent_width_each_arm_um"], pf)
    np.testing.assert_allclose(compiled["equivalent_folded_ra_ohm_cm"], ra/4)

    def half_Mohm(length, diameter, resistivity):
        return resistivity * length * 1e-4 / (2 * np.pi * (diameter * 1e-4/2)**2 * 1e6)

    pf_half = half_Mohm(2*pf, dp, ra/4)
    aa_half = half_Mohm(aa, da, ra)
    np.testing.assert_allclose(pf_half, half_Mohm(pf, dp, ra)/2, rtol=1e-12)
    np.testing.assert_allclose(100*pf_half, compiled["PF_folded_total_axial_Mohm"], rtol=1e-12)
    np.testing.assert_allclose(100*np.pi*pf*dp, compiled["pf_area_um2"], rtol=1e-12)
    upstream = np.r_[aa_half, np.full(13, pf_half)]
    downstream = np.full(14, pf_half)
    g = 1e3 / (upstream + downstream)

    for gl, gr, effective in zip(1e3/upstream, 1e3/downstream, g):
        matrix = np.array([[gl, 0., -gl], [0., gr, -gr], [-gl, -gr, gl+gr]])
        reduced = matrix[:2, :2] - matrix[:2, 2:] @ matrix[2:, :2] / matrix[2, 2]
        np.testing.assert_allclose(reduced, effective*np.array([[1., -1.], [-1., 1.]]),
                                   rtol=1e-12)
    return g, upstream, downstream


def braincell_geometry(g):
    """Static operator check only. No cell integration or GPU is needed."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    from reduced import builder, u, bc
    import brainstate as bs
    from braincell.quad._staggered import build_cv_axial_operator

    bs.environ.set(precision=64)
    gr = builder("ref")(fold_pf=True, temperature_celsius=32.).build().cell
    operator = np.asarray(build_cv_axial_operator(
        gr, node_tree=gr.node_tree, scheduling=gr._node_scheduling_unchecked()))
    # Negative off-diagonal per ms times the row capacitance in pF gives nS.
    capacitance = np.array([float((c.area*c.cm).to_decimal(u.pF)) for c in gr.cvs])
    k = np.arange(len(g)) + 13
    forward = -operator[k, k+1] * capacitance[k]
    reverse = -operator[k+1, k] * capacitance[k+1]
    for check in (forward, reverse):
        np.testing.assert_allclose(check, g, rtol=1e-10, atol=1e-12)
    return dict(version=bc.__version__, n_cv=gr.n_cv, forward_nS=forward.tolist(),
                reverse_nS=reverse.tolist(),
                max_abs_error_nS=float(max(abs(forward-g).max(), abs(reverse-g).max())))


def crossings(a):
    return (a[:-1] < LEVEL) & (a[1:] >= LEVEL)


def prior_check(raw, meta, key):
    """Compare the overlapping recorded voltages with archived event ticks."""
    protocol = RESULTS / "taper41x6R5691" / f"protocol_{key}.json"
    old = json.loads(protocol.read_text(encoding="utf8"))
    if (old["input_sha256"] != meta["input_sha256"] or old["cases"] != meta["cases"]
            or sha(json.dumps(meta["cases"], sort_keys=True).encode()) != old["input_sha256"]):
        raise ValueError("Stimulus differs from the previous reference")
    with np.load(RESULTS / "events_ref.npz", allow_pickle=False) as z:
        index, offsets, ticks = z["index"], z["offsets"], z["ticks"]
        rows = {(case, site): ticks[offsets[i]:offsets[i+1]]
                for i, (name, case, site) in enumerate(index) if name == key}
    sites = old["labels"][:21]
    if len(rows) != len(sites)*len(meta["cases"]) or meta["labels"][:21] != sites:
        raise ValueError("Archived recording sites differ")
    total = 0
    for i, c in enumerate(meta["cases"]):
        events = crossings(raw[:, i, :21])
        for j, label in enumerate(sites):
            step = np.flatnonzero(events[:, j]) + 1
            np.testing.assert_array_equal(step, rows[c["name"], label])
            total += len(step)
    return dict(cases_sites=len(rows), events=total, mismatched_ticks=0)


def export(raw_dir, bank, out, keep, dtype):
    key = f"{bank}_{DT}_ref"
    meta = json.loads((raw_dir / (key+".json")).read_text(encoding="utf8"))
    raw = np.load(raw_dir / (key+".npy"), mmap_mode="r", allow_pickle=False)
    n, duration = BANKS[bank]
    if (meta["model"] != "ref" or meta["n_cv"] != 64 or meta["dt_ms"] != DT
            or meta["duration_ms"] != duration or meta["labels"][7:58] != SITES
            or raw.shape != (round(duration/DT)+1, n, 62) or raw.dtype != np.float64
            or sha(raw) != meta["traces_sha256"]):
        raise ValueError(f"{key} is not an intact 64-CV reference with all PF sites")
    np.testing.assert_array_equal(meta["width_units"], np.ones(50))
    np.testing.assert_allclose(raw[0, :, :58], -65., rtol=0, atol=1e-12)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite voltage or calcium")
    prior = prior_check(raw, meta, key)
    g, left, right = geometry()
    volts = np.take(raw, 7+keep, axis=2)
    next_v = np.take(raw, 8+keep, axis=2)
    currents = (volts - next_v) * g[keep]
    deltas = volts - next_v
    # Test sign against the loss of electrical power and both half-currents.
    boundary = (volts*right[keep] + next_v*left[keep]) / (left[keep]+right[keep])
    kcl = max(float(np.max(np.abs(currents - 1e3 * v / r)))
              for v, r in ((volts-boundary, left[keep]), (boundary-next_v, right[keep])))
    if kcl > 1e-9 or np.min(currents*deltas) < 0 or not np.all(currents[0] == 0):
        raise ArithmeticError("Incorrect boundary-current convention")
    # Current can reverse on recovery. The more strongly driven AA end
    # need not reverse in every input bank. Check propagation on a step.
    pos = np.max(currents, axis=(0, 1))
    neg = np.min(currents, axis=(0, 1))
    names = [c["name"] for c in meta["cases"]]
    j = names.index("step10" if bank == "dev" else "long10")
    spikes = crossings(volts[:, j])
    first = currents[spikes.argmax(axis=0)+1, j, np.arange(len(keep))]
    if not spikes.any(axis=0).all() or not np.all(first > 0):
        raise ArithmeticError("Check current sign on outward spike propagation")
    v, i = volts.astype(dtype), currents.astype(dtype)
    dv = float(np.max(abs(v-volts)))
    di = float(np.max(abs(i-currents)))
    np.testing.assert_array_equal(crossings(v), crossings(volts))
    if max(dv, di) > 1e-5:
        raise ArithmeticError("Use --float64 to avoid storage loss")
    path = out / f"{bank}.npz"
    np.savez_compressed(path, t_ms=np.arange(len(v))*DT, cases=np.array(names), keep=keep,
                        V_mV=v, I_pA=i, g_nS=g[keep])
    row = dict(bank=bank, dtype=str(v.dtype), shape=list(v.shape), bytes=path.stat().st_size,
               sha256=sha(path.read_bytes()), raw_sha256=meta["traces_sha256"],
               input_sha256=meta["input_sha256"], device=meta["device"],
               source_sha256=meta["sources"], previous_reference=prior,
               max_half_current_residual_pA=kcl, min_pA=neg.tolist(), max_pA=pos.tolist(),
               rms_pA=np.sqrt(np.mean(currents**2, axis=(0, 1))).tolist(),
               step10pA_first_upcrossing_pA=first.tolist(),
               storage_max_error_mV=dv, storage_max_error_pA=di,
               storage_port_threshold_tick_changes=0)
    return row


def verify(folder):
    report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    g, _, _ = geometry()
    for bank, (n, duration) in BANKS.items():
        row = report["banks"][bank]
        file = folder / f"{bank}.npz"
        if sha(file.read_bytes()) != row["sha256"]:
            raise ValueError("Port file hash mismatch")
        with np.load(file, allow_pickle=False) as z:
            keep = z["keep"]
            v, i = z["V_mV"], z["I_pA"]
            if v.shape != (round(duration/DT)+1, n, len(keep)) or i.shape != v.shape:
                raise ValueError("Unexpected port dimensions")
            if len(set(z["cases"])) != n or not np.isfinite(v).all() or not np.isfinite(i).all():
                raise ValueError("Invalid cases or data")
            np.testing.assert_array_equal(keep, report["keep"])
            np.testing.assert_allclose(z["g_nS"], g[keep], rtol=1e-12)
            np.testing.assert_array_equal(z["t_ms"], np.arange(len(v))*DT)
            np.testing.assert_array_equal(i[0], 0.)
            np.testing.assert_array_equal(v[0], -65.)
        print(bank, "verified", row["shape"], row["previous_reference"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Folder with both full reference arrays")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--all-ports", action="store_true", help="Export every cut from 0 to 13")
    parser.add_argument("--float64", action="store_true", help="Retain unrounded port signals")
    parser.add_argument("--braincell-cpu", action="store_true", help="Check full folded axial operator")
    parser.add_argument("--verify", action="store_true", help="Recheck existing compact files only")
    args = parser.parse_args()
    if args.verify:
        return verify(args.out)
    if not args.raw:
        parser.error("--raw is required to derive the port records")
    g, left, right = geometry()
    operator = braincell_geometry(g) if args.braincell_cpu else None
    keep = np.arange(14) if args.all_ports else KEEP
    dtype = np.float64 if args.float64 else np.float32
    args.out.mkdir(parents=True, exist_ok=True)
    rows = {bank: export(args.raw, bank, args.out, keep, dtype) for bank in BANKS}
    report = dict(
        purpose="Open-loop load calibration using dev, independent challenge replay only. "
                "These voltage-driven references do not validate closed-loop dynamics.",
        convention="V_mV is the retained midpoint. I_pA is g_nS times proximal minus distal "
                   "mV, positive into the discarded tail. It includes both symmetric arms. "
                   "The shared half of the ascending axon is counted once.",
        sampling="Arrays use [time, case, keep index]. Row 0 is initial. Subsequent rows "
                 "use simultaneous post-step voltages. No lag, clipping or resampling. "
                 "Storage conversion is applied only after current calculation in float64.",
        dt_ms=DT, threshold_mV=LEVEL, keep=keep.tolist(),
        braincell_static_operator=operator,
        ports=[dict(keep=k, upstream=SITES[k], downstream=SITES[k+1],
                    upstream_half_Mohm=left[k], downstream_half_Mohm=right[k], g_nS=g[k])
               for k in range(14)],
        script_sha256=sha(Path(__file__).read_bytes()),
        geometry_sha256=sha((RESULTS/"geometry.json").read_bytes()),
        event_archive_sha256=sha((RESULTS/"events_ref.npz").read_bytes()),
        banks=rows)
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    verify(args.out)


if __name__ == "__main__":
    main()
