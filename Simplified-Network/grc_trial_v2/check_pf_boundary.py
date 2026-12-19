"""Check padded PF boundary runs against their simultaneous 64-CV reference.

The 8 proximal V traces, the retained PF locations and the 4 dendritic Ca
traces are scored. A passing partial grid says nothing about missing PF
outputs. Oracle forcing is a diagnostic, never a predictive replacement.
"""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from compare import GATES, LIMITS, crossings, first_shape

HERE = Path(__file__).resolve().parent
CORE = ["soma", "d0", "d1", "d2", "d3", "ais", "aa63", "aa117"]
PF = [f"pf{10 + 20*i}" for i in range(13)]
LABELS = CORE + PF + [f"ca{i}" for i in range(4)]
KINDS = ("oracle", "cut", "rc_fit", "linear", "quadratic")
KEEPS = (0, 3, 6, 9, 13)


def load(work, bank):
    meta = json.loads((work / f"{bank}.json").read_text(encoding="utf8"))
    traces = np.load(work / f"{bank}.npy", allow_pickle=False, mmap_mode="r")
    models, cases, dt = meta["models"], meta["cases"], meta["dt_ms"]
    n, duration = {"dev": (25, 120.), "challenge": (60, 240.)}[bank]
    if dt not in (GATES["nominal_dt_ms"], GATES["refined_dt_ms"]) or meta["labels"] != LABELS:
        raise ValueError(f"{bank}: unexpected dt or readout labels")
    if len(cases) != n or len({x["name"] for x in cases}) != n or cases[0]["kind"] != "control":
        raise ValueError(f"{bank}: unexpected case bank or missing blank control")
    if sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest() != meta["input_sha256"]:
        raise ValueError(f"{bank}: input checksum mismatch")
    if len(models) != 26 or len({m["name"] for m in models}) != 26:
        raise ValueError(f"{bank}: expected 26 distinct templates")
    if tuple(models[0][k] for k in ("name", "kind", "keep")) != ("ref", "ref", 50):
        raise ValueError(f"{bank}: expected the 64-CV reference first")
    if {(m["kind"], m["keep"]) for m in models[1:]} != {(k, n) for k in KINDS for n in KEEPS}:
        raise ValueError(f"{bank}: incomplete boundary grid")
    if traces.shape != (round(duration/dt)+1, 26, n, len(LABELS)) or traces.dtype != np.float64:
        raise ValueError(f"{bank}: unexpected trace axes or precision")
    if not traces.flags.c_contiguous or sha256(traces).hexdigest() != meta["traces_sha256"]:
        raise ValueError(f"{bank}: trace checksum mismatch or non-C layout")
    return meta, traces


def score_case(x, y, blank_x, blank_y, t, dt, case, sites):
    """x and y contain only retained voltages followed by all four Ca columns."""
    scores = dict.fromkeys(LIMITS)
    row = dict(case=case["name"], case_kind=case["kind"], passed=False, failed="",
               ref_soma=None, trial_soma=None, ref_aa63=None, trial_aa63=None,
               mismatch_sites=0, matched_detector_events=0, shifted_detector_events=0,
               max_abs_soma_mV=None, **scores)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        row["failed"] = "nonfinite"
        return row
    why = []
    sx, sy = (crossings(a[:, :-4], dt, GATES["threshold_mV"]) for a in (x, y))
    for j, (site, (p, a), (q, b)) in enumerate(zip(sites, sx, sy, strict=True)):
        if site in ("soma", "aa63"):
            row["ref_" + site], row["trial_" + site] = len(p), len(q)
        if len(p) != len(q):
            row["mismatch_sites"] += 1
            why.append("count_" + site)
        elif len(p):
            key = "max_event_error_ms"
            scores[key] = max(scores[key] or 0., float(np.max(abs(a-b))))
            if j == 6 or j >= len(CORE):
                row["matched_detector_events"] += len(p)
                row["shifted_detector_events"] += int(np.count_nonzero(p != q))
                key = "max_detector_tick_time_error_ms"
                scores[key] = max(scores[key] or 0., int(np.max(abs(p-q)))*dt)

    row["max_abs_soma_mV"] = float(np.max(abs(x[:, 0] - y[:, 0])))
    c1, c2 = sx[0][1], sy[0][1]
    if len(c1) and len(c2):
        peak, w = first_shape(x[:, 0], t, c1)
        pq, z = first_shape(y[:, 0], t, c2)
        scores["max_first_peak_error_mV"] = abs(peak-pq)
        if not w or not z:
            why.append("missing_halfwidth")
        else:
            scores["max_first_halfwidth_relative"] = abs(z/w-1.)
    elif not len(c1) and not len(c2):
        scores["max_silent_somatic_error_mV"] = row["max_abs_soma_mV"]
        if case["kind"] in ("syn", "paired"):
            ma = float(np.max(x[:, 0] - blank_x))
            if not np.isfinite(ma):
                why.append("nonfinite_reference_blank")
            elif ma >= 1.:
                mb = float(np.max(y[:, 0] - blank_y))
                scores["max_epsp_relative_above_1mV"] = abs(mb/ma-1.)

    ia, ib = (v[1:, -4:].sum(axis=0)*dt for v in (x, y))
    if np.any(ia <= 0) or np.any(ib <= 0):
        why.append("invalid_calcium_integral")
    else:
        scores["max_dendrite_calcium_auc_relative"] = float(np.max(abs(ib/ia-1.)))
    for key, val in scores.items():
        if val is not None:
            if not np.isfinite(val):
                why.append("nonfinite_" + key)
                scores[key] = None
            elif val > LIMITS[key] + 1.e-12:
                why.append(key)
    return dict(row, **scores, failed=" ".join(why), passed=not why)


def summarize(rows):
    maxima, worst = {}, {}
    for key in LIMITS:
        r = max((a for a in rows if a[key] is not None), key=lambda a: a[key], default=None)
        maxima[key] = None if r is None else r[key]
        worst[key] = None if r is None or r[key] == 0. else r["case"]
    passed = sum(a["passed"] for a in rows)
    return dict(n=len(rows), n_passed=passed, passed=passed == len(rows),
                n_nonfinite=sum("nonfinite" in a["failed"] for a in rows),
                n_count_mismatch_cases=sum(a["mismatch_sites"] > 0 for a in rows),
                count_mismatch_cases_sites=sum(a["mismatch_sites"] for a in rows),
                matched_detector_events=sum(a["matched_detector_events"] for a in rows),
                shifted_detector_events=sum(a["shifted_detector_events"] for a in rows),
                maxima=maxima, worst_case=worst)


def run(work, dest):
    report = dict(scope="Retained voltage sites and all four claws only. No imputed PF outputs. "
                        "Detector tick errors are AA63 and retained PF only. Timing requires "
                        "equal counts at the site. Null maxima denote no valid comparisons. "
                        "Oracle cases use reference information and are diagnostics only.",
                  gates_sha256=sha256((HERE/"gates.json").read_bytes()).hexdigest(), banks={})
    rows = []
    for bank in ("dev", "challenge"):
        if bank == "challenge" and not any((work / f"{bank}.{ext}").exists() for ext in ("json", "npy")):
            continue
        meta, v = load(work, bank)
        dt = meta["dt_ms"]
        t = np.arange(len(v))*dt
        baseline = np.array(v[:, 0])
        info = {k: meta[k] for k in ("input_sha256", "traces_sha256", "dt_ms", "device", "jax",
                "braincell", "fits_sha256", "runner_sha256", "teacher_sha256",
                "isolation_Ra_factor", "max_reference_voltage_difference_mV") if k in meta}
        if "runner_sha256" in info:
            runner = HERE / "pf_boundary_run.py"
            if info["runner_sha256"] != sha256(runner.read_bytes()).hexdigest():
                raise ValueError("Boundary runner changed after data acquisition")
        results = {}
        for j, model in enumerate(meta["models"][1:], 1):
            sites = CORE + PF[:model["keep"]]
            # Copy one template at a time, avoiding a second full padded tensor.
            cols = list(range(len(sites))) + [21, 22, 23, 24]
            x, y = (np.ascontiguousarray(a[:, :, cols]) for a in (baseline, v[:, j]))
            items = []
            for i, case in enumerate(meta["cases"]):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    score = score_case(x[:, i], y[:, i], x[:, 0, 0], y[:, 0, 0], t, dt, case, sites)
                items.append(dict(bank=bank, model=model["name"], kind=model["kind"],
                                  keep=model["keep"], **score))
            rows.extend(items)
            results[model["name"]] = dict(kind=model["kind"], keep=model["keep"],
                                           n_voltage_sites=len(sites), **summarize(items))
        report["banks"][bank] = dict(info, models=results,
            oracle_pass=all(r["passed"] for r in results.values() if r["kind"] == "oracle"),
            passing_predictive_models=[name for name,r in results.items() if r["kind"] != "oracle" and r["passed"]])
        del v, x, y, baseline
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"cases.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(len(rows), "case comparisons ->", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    run(args.work, args.dest)
