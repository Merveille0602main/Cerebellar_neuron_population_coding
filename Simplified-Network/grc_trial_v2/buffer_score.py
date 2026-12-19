"""Grade every PF output prefix against a simultaneous calibrated GrC.

All grades include the eight non-PF voltage probes and the four calcium
traces. A last contact of n requires passing *all* PF probes 1 through n.
No trial is credited for an unrecorded or emulated axonal event.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from check_pf_boundary import CORE, PF, LABELS, GATES, score_case, summarize

HERE = Path(__file__).resolve().parent


def load(path):
    meta = json.loads(path.read_text(encoding="utf8"))
    cases, models = meta["cases"], meta["models"]
    dt, duration = meta["dt_ms"], meta["duration_ms"]
    if meta["bank"] not in ("dev", "challenge", "archive") or meta["labels"] != LABELS:
        raise ValueError(f"{path}: unrecognized bank or probe order")
    if dt not in (GATES["nominal_dt_ms"], GATES["refined_dt_ms"]) or duration <= 0:
        raise ValueError(f"{path}: unexpected integration grid")
    if not cases or len({c["name"] for c in cases}) != len(cases):
        raise ValueError(f"{path}: empty bank or duplicate case names")
    if (meta["bank"] != "archive" and any(c["kind"] in ("syn", "paired") for c in cases)
            and cases[0]["kind"] != "control"):
        raise ValueError(f"{path}: include the blank first for EPSP comparisons")
    if sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest() != meta["input_sha256"]:
        raise ValueError(f"{path}: input checksum mismatch")
    if len(models) < 2 or len({m["name"] for m in models}) != len(models):
        raise ValueError(f"{path}: need distinct reference and candidate names")
    if tuple(models[0][k] for k in ("name", "kind", "keep")) != ("ref", "ref", 50):
        raise ValueError(f"{path}: expected 64-CV reference first")
    if any(type(m["keep"]) is not int or not 0 <= m["keep"] < 50 for m in models[1:]):
        raise ValueError(f"{path}: invalid retained length")
    data = np.load(path.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
    steps = round(duration/dt)
    if not np.isclose(steps*dt, duration, rtol=0., atol=1.e-9):
        raise ValueError(f"{path}: nonintegral step count")
    if data.dtype != np.float64 or data.shape != (steps+1, len(models), len(cases), len(LABELS)):
        raise ValueError(f"{path}: invalid precision, axis order or duration")
    if not data.flags.c_contiguous or sha256(data).hexdigest() != meta["traces_sha256"]:
        raise ValueError(f"{path}: non-C layout or trace checksum mismatch")
    if any(not 0 <= i < len(cases)*len(models) for i in meta.get("nonfinite_rows",[])):
        raise ValueError(f"{path}: bad nonfinite index")
    if any(i<len(cases) for i in meta.get("nonfinite_rows",[])):
        raise ValueError(f"{path}: nonfinite reference")
    return meta, data


def _mismatch(row):
    # The original scorer skips all event counting if the selected data are invalid.
    return None if row["ref_soma"] is None else row["mismatch_sites"] > 0


def grade(x, y, blank_x, blank_y, t, dt, case, keep):
    """Return the conservative result plus the first failed prefix, if any."""
    last = min(keep, len(PF))

    def score(n):
        sites = CORE + PF[:n]
        a, b = (np.concatenate((v[:, :len(sites)], v[:, -4:]), axis=1) for v in (x, y))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return score_case(a, b, blank_x, blank_y, t, dt, case, sites)

    full = score(last)
    best, first = last, None
    if not full["passed"]:
        # Adding one PF detector changes no earlier site or calcium calculation.
        # The pass set is a prefix. Find its end without scoring 14 times.
        lo, hi, first = -1, last, full
        while hi-lo > 1:
            mid = (lo+hi)//2
            trial = score(mid)
            if trial["passed"]:
                lo = mid
            else:
                hi, first = mid, trial
        best = lo
    return dict(max_pass_last=best, conservative_last=last, count_mismatch=_mismatch(full),
                first_failed=first["failed"] if first else "",
                first_count_mismatch=_mismatch(first) if first else False, **full)


def evaluate(stem, meta, data):
    dt, cases = meta["dt_ms"], meta["cases"]
    t = np.arange(len(data))*dt
    bank = meta["bank"]
    has_blank = bank != "archive" and cases[0]["kind"] == "control"
    rows, models = [], {}
    # Keep temporary copies of the reference and candidate bounded when a
    # high-resolution archive is memory mapped. Do not duplicate the batch.
    batch = max(1, (64*1024**2)//(len(t)*len(LABELS)*data.itemsize))
    for j, model in enumerate(meta["models"][1:], 1):
        keep = model["keep"]
        last = min(keep, len(PF))
        blank_x, blank_y = (np.array(data[:, z, 0, 0]) if has_blank else None for z in (0, j))
        items = []
        for start in range(0, len(cases), batch):
            part = cases[start:start+batch]
            x, y = (np.array(data[:, z, start:start+len(part), :]) for z in (0, j))
            for i, case in enumerate(part):
                # score_case recognizes EPSPs by case kind. Archive subsets
                # have no blank, even if labelled as paired stimuli.
                target = case if has_blank else dict(case, kind="archive")
                score = grade(x[:, i], y[:, i], blank_x, blank_y, t, dt, target, keep)
                if j*len(cases)+start+i in meta.get("nonfinite_rows",[]):
                    score.update(passed=False, max_pass_last=-1, first_failed="nonfinite_internal",
                                 first_count_mismatch=None, count_mismatch=None,
                                 failed=(score["failed"]+" nonfinite_internal").strip())
                score["case_kind"] = case["kind"]
                items.append(dict(stem=stem, bank=bank, dt_ms=dt, model=model["name"],
                                  kind=model["kind"], keep=keep, **score))
            del x, y
        rows.extend(items)
        bounds = [r["max_pass_last"] for r in items]
        models[model["name"]] = dict(kind=model["kind"], keep=keep, conservative_last=last,
            max_pass_last=min(bounds), n_passed_by_last=[sum(v >= n for v in bounds)
                                                         for n in range(last+1)],
            failures=[r["case"] for r in items if not r["passed"]],
            n_count_unavailable=sum(r["count_mismatch"] is None for r in items), **summarize(items))
    info = {k: meta[k] for k in ("bank", "dt_ms", "duration_ms", "input_sha256", "traces_sha256",
            "runner_sha256", "fits_sha256", "teacher_sha256", "device", "jax", "braincell",
            "mode","physical_cv","exact_disconnection","nonfinite_rows") if k in meta}
    return dict(info, models=models), rows


def run(work, dest):
    paths = sorted(p for p in work.glob("*.json") if p.resolve() != (dest/"summary.json").resolve())
    if not paths:
        raise ValueError(f"No input metadata in {work}")
    report = dict(scope="max_pass_last is the largest passing PF prefix, or -1 if the core "
                  "fails. Zero means core only. Every grade includes AA and four claws. "
                  "Model maxima of passing prefixes use the minimum across cases. "
                  "n_passed_by_last is indexed from zero to conservative_last. All other "
                  "metrics refer to the longest tested prefix. Event timing is conditional "
                  "on equal site counts. Blank count_mismatch means unavailable. "
                  "No claim is made beyond the tested cases and retained sites.",
                  gates_sha256=sha256((HERE/"gates.json").read_bytes()).hexdigest(),
                  scorer_sha256=sha256((HERE/"check_pf_boundary.py").read_bytes()).hexdigest(),
                  runs={})
    rows = []
    for path in paths:
        meta, data = load(path)
        result, items = evaluate(path.stem, meta, data)
        del data
        report["runs"][path.stem] = result
        rows.extend(items)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"cases.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(len(paths), "banks,", len(rows), "case comparisons ->", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    run(args.work, args.dest)
