"""Pair one physically shortened GrC with the panel's full reference.

The same-K disconnected panel row is an implementation cross-check, never
the reference for acceptance. Read existing .npy arrays without writing a
second, interleaved copy of the panel.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import buffer_score as score

HERE = Path(__file__).resolve().parent
BANKS = {"dev": (25, 120.), "challenge": (60, 240.), "archive": (150, 300.)}
SHARED = ("dt_ms", "runner_sha256", "fits_sha256", "device", "jax", "braincell")
DETECTORS = ["aa63"] + score.PF


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def catalog(folder, mode):
    out = {}
    for path in sorted(folder.glob("*.json")):
        m = json.loads(path.read_text(encoding="utf8"))
        key = m["bank"]
        if key not in BANKS or key in out or m["mode"] != mode:
            raise ValueError(f"{path}: unexpected mode or duplicate bank")
        count, duration = BANKS[key]
        if len(m["cases"]) != count or m["duration_ms"] != duration:
            raise ValueError(f"{path}: incomplete bank")
        if m["exact_disconnection"] is not (mode == "panel"):
            raise ValueError(f"{path}: wrong boundary mode")
        models = m["models"]
        if not models or (mode == "short" and len(models) != 1):
            raise ValueError(f"{path}: require one short model")
        for model in models[int(mode == "panel"):]:
            k = model["keep"]
            if (type(k) is not int or not 0 <= k < 50 or model["kind"] != "quadratic"
                    or model["name"] != f"k{k}"):
                raise ValueError(f"{path}: invalid PF candidate")
        if mode == "short" and models[0]["keep"] < len(score.PF):
            raise ValueError(f"{path}: not all PF detectors are present")
        cv = 64 if mode == "panel" else 14 + models[0]["keep"]
        if m["physical_cv"] != cv:
            raise ValueError(f"{path}: expected {cv} physical CVs")
        if m["nonfinite_rows"] != []:
            raise ValueError(f"{path}: nonfinite internal states in rows {m['nonfinite_rows']}")
        if m["runner_sha256"] != digest(HERE/"buffer_scan.py"):
            raise ValueError(f"{path}: runner hash mismatch")
        if len(m["fits_sha256"]) != 64 or len(bytes.fromhex(m["fits_sha256"])) != 32:
            raise ValueError(f"{path}: missing fit digest")
        if out:
            previous = next(iter(out.values()))[1]
            for field in (*SHARED, "models"):
                if m[field] != previous[field]:
                    raise ValueError(f"{path}: inconsistent {field} across banks")
        out[key] = path, m
    if out.keys() != BANKS.keys():
        raise ValueError(f"{folder}: expected exactly {list(BANKS)}")
    return out


def pair(short_info, panel_info):
    sp, sm = short_info
    pp, pm = panel_info
    for key in (*SHARED, "bank", "cases", "input_sha256", "labels", "duration_ms"):
        if sm[key] != pm[key]:
            raise ValueError(f"{sp}: panel and short disagree on {key}")
    candidate = sm["models"][0]
    if candidate not in pm["models"][1:]:
        raise ValueError(f"{sp}: no matching disconnected candidate")
    index = pm["models"].index(candidate)
    checked, data = score.load(pp)
    if checked != pm:
        raise ValueError(f"{pp}: panel metadata changed")
    trial = np.load(sp.with_suffix(".npy"), allow_pickle=False, mmap_mode="r")
    if (trial.shape != data[:, :1].shape or trial.dtype != np.float64 or
            not trial.flags.c_contiguous or sha256(trial).hexdigest() != sm["traces_sha256"]):
        raise ValueError(f"{sp}: wrong short array shape, precision, layout or digest")
    if json.loads(sp.read_text(encoding="utf8")) != sm:
        raise ValueError(f"{sp}: short metadata changed")
    return trial[:, 0], data[:, 0], data[:, index], index


def cross_check(trial, panel, ref, cases):
    """Process adjacent blocks with one shared boundary sample for crossings."""
    n = len(cases)
    peak = np.zeros((n, len(score.LABELS)))
    nv = len(score.LABELS)-4
    mismatch = np.zeros((n, nv), dtype=np.int64)
    counts = np.zeros_like(mismatch)
    threshold = score.GATES["threshold_mV"]
    for i in range(0, len(trial)-1, 256):
        span = slice(i, i+257)
        s, p = trial[span], panel[span]
        for key, trace in (("short", s), ("panel", p), ("ref", ref[span])):
            if not np.isfinite(trace).all():
                raise ValueError(f"{key}: nonfinite readout in chunk starting at tick {i}")
        with np.errstate(over="ignore", invalid="ignore"):
            peak = np.maximum(peak, np.abs(s-p).max(axis=0))
        a, b = ((v[:-1, :, :nv] < threshold) & (v[1:, :, :nv] >= threshold) for v in (s, p))
        mismatch += np.count_nonzero(a != b, axis=0)
        counts += np.count_nonzero(a, axis=0)
    peaks = peak.max(axis=0)
    if not np.isfinite(peaks).all():
        raise ArithmeticError("Nonfinite short-vs-panel difference")
    ticks = dict(zip(score.LABELS[:nv], mismatch.sum(axis=0).tolist()))
    detector_errors = sum(ticks[k] for k in DETECTORS)
    return dict(n_valid=n, max_abs_mV=float(peaks[:nv].max()), max_abs_mM=float(peaks[nv:].max()),
                max_abs_by_probe_mV=dict(zip(score.LABELS[:nv], peaks[:nv].tolist())),
                max_abs_by_claw_mM=dict(zip(score.LABELS[nv:], peaks[nv:].tolist())),
                tick_mismatch_by_probe=ticks, detector_tick_mismatches=detector_errors,
                short_events_by_probe=dict(zip(score.LABELS[:nv], counts.sum(axis=0).tolist())),
                all_events_same_tick=not sum(ticks.values()), detectors_same_tick=not detector_errors)


class PairedRows:
    """Minimal read-only indexing adapter for buffer_score.evaluate."""
    def __init__(self, ref, trial):
        self.data = ref, trial
        self.itemsize = ref.itemsize

    def __len__(self):
        return len(self.data[0])

    def __getitem__(self, key):
        t, model, cases, col = key
        return self.data[model][t, cases, col]


def confirm(short, panel, dest):
    sources = catalog(short, "short")
    controls = catalog(panel, "panel")
    report = dict(scope="Short vs full 64-CV reference. max_pass_last is the largest "
                  "passing prefix (-1 for a core failure). n_passed_by_last starts at 0. "
                  "Other scores include AA63 and all 13 PF detectors. cross_check compares "
                  "short vs the same K disconnected panel, on finite pairs only. Event masks "
                  "are compared at each tick including crossings from the initial sample.",
                  gates_sha256=digest(HERE/"gates.json"), scorer_sha256=digest(HERE/"check_pf_boundary.py"),
                  buffer_score_sha256=digest(HERE/"buffer_score.py"),
                  confirmation_sha256=digest(Path(__file__)), runs={})
    rows = []
    for bank in BANKS:
        sp, sm = sources[bank]
        pp, pm = controls[bank]
        trial, ref, padded, j = pair(sources[bank], controls[bank])
        cross = cross_check(trial, padded, ref, sm["cases"])
        meta = dict(sm, models=[pm["models"][0], sm["models"][0]])
        info, items = score.evaluate(sp.stem, meta, PairedRows(ref, trial))
        info.update(physical_cv=sm["physical_cv"], panel_stem=pp.stem,
                    panel_traces_sha256=pm["traces_sha256"], panel_model_index=j,
                    short_nonfinite_rows=sm["nonfinite_rows"], panel_nonfinite_rows=pm["nonfinite_rows"],
                    cross_check=cross)
        report["runs"][sp.stem] = info
        rows.extend(items)
        del trial, ref, padded
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"cases.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(len(rows), "short vs reference cases ->", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    confirm(args.short, args.panel, args.dest)
