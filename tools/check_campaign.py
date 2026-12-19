"""Recompute the main endpoints directly from compact paired spike trains, with NumPy only."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "Simplified-Network"
CAL = NET / "calibrated_v1"
TABLES = CAL / "results/paired"
ARCHIVE = NET / "evidence/paired"
sys.path[:0] = [str(NET / "bsb_validation"), str(NET)]
from protocol import (ARMS, DT, GOC, GRC, MF, SEEDS, SPEC, STEPS, anatomy, ids_for,
                      pairs, plan, token)
from run_forward import _input_digest


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name, columns):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    result = {tuple(r[k] for k in columns): r for r in records}
    require(len(result) == len(records), f"Duplicate rows in {name}")
    return result


def check_network():
    layout = json.loads((NET / "validation_v2/full_preflight.json").read_bytes())
    for pop, size in layout["matched_populations"].items():
        ids = ids_for(pop)
        require(len(ids) == size and len(np.unique(ids)) == size, pop)
    for route, size in layout["route_rows"].items():
        require(pairs(route).shape == (size, 2), route)
    pre, post = pairs("golgi_to_golgi").T
    require(int((pre == post).sum()) == 5441, "GoC self-contact count")
    require(len(set(zip(pre[pre != post], post[pre != post]))) == 1100, "Directed GoC pairs")
    drive = anatomy()[1]
    np.testing.assert_array_equal(np.bincount(drive), [25192, 2361, 892, 164, 6])
    return _input_digest(SPEC, NET / "data/morphologies.hdf5")


def check_pulses(data, session, info, row, seed):
    rest = session == "rest"
    a, b = (4000, 8000) if rest else (5500, 6500)
    require((info["from"], info["to"]) == ((200, 8000) if rest else (5200, 6500)), session)
    timetable = plan(seed, not rest, archived_rest=rest)
    require(info["seed"] == seed and token(timetable) == info["mf_hash"], "MF schedule")
    expected = np.concatenate(list(timetable.values()))
    idx = np.repeat(np.arange(len(timetable)), [len(v) for v in timetable.values()])
    np.testing.assert_array_equal(data[session + "_mf_ix"], idx)
    np.testing.assert_array_equal(data[session + "_mf_at"], expected)
    hit = (expected > a * STEPS) & (expected < b * STEPS)
    times = np.column_stack((idx[hit], expected[hit] - a * STEPS)).astype("<i8")
    digest = hashlib.sha256(times[np.lexsort((times[:, 0], times[:, 1]))].tobytes()).hexdigest()
    require(digest == row["mf_ticks"], f"Input pairing mismatch in {session}")


def recovery(during, later):
    """Wait from last early spike to first spike at or after 40 ms. Times are integer ticks."""
    last = np.full(70, -1, dtype=np.int64)
    first = np.full(70, np.iinfo(np.int32).max, dtype=np.int64)
    np.maximum.at(last, *during)
    np.minimum.at(first, *later)
    selected = last >= 0
    censored = first[selected] >= 6500 * STEPS
    delay = (first[selected] - last[selected]) / STEPS
    delay[censored] = np.inf
    return delay


def main():
    require(STEPS == 40 and DT == 0.025, "Wrong clock")
    meta = json.loads((ARCHIVE / "manifest.json").read_bytes())
    require(meta["dt_ms"] == DT and meta["threshold_mV"] == -20, "Event metadata")
    reference = check_network()
    rest = rows("rest.csv", ["version", "arm"])
    trial = rows("trials.csv", ["version", "arm", "trial"])
    require(len(meta["arms"]) == 8, "Expected eight paired arms")
    for version in ("baseline", "calibrated"):
        for arm in ARMS:
            name = version + "_" + arm
            spec = meta["arms"][name]
            file = ARCHIVE / (name + ".npz")
            require(sha(file) == spec["sha256"], name + " event digest")
            require(spec["hashes"]["spec"] == reference, "Unexpected graph")
            intervals = []
            sessions = ["rest"] + [f"burst_{s}" for s in SEEDS]
            require(set(spec["sessions"]) == set(sessions), name + " missing session")
            with np.load(file, allow_pickle=False) as data:
                for pop in (GRC, GOC, MF):
                    np.testing.assert_array_equal(data[pop + "_ids"], ids_for(pop))
                for key in sessions:
                    steady = key == "rest"
                    seed = 318 if steady else int(key.split("_")[1])
                    info = spec["sessions"][key]
                    row = rest[version, arm] if steady else trial[version, arm, str(seed)]
                    check_pulses(data, key, info, row, seed)
                    for n, (kind, size) in enumerate((("gr", 28615), ("go", 70))):
                        ix = data[f"{key}_{kind}_ix"].astype(int)
                        t = data[f"{key}_{kind}_at"].astype(np.int64)
                        require(len(ix) == len(t) == info["spikes_m20"][n], name + key)
                        require(np.all((ix >= 0) & (ix < size)), "Cell index")
                        require(np.all((t > info["from"] * STEPS) & (t <= info["to"] * STEPS)), key)
                        require(np.all(np.diff(t * size + ix) > 0), "Event order")
                        if steady:
                            count = np.bincount(ix[(t > 4000 * STEPS) & (t < 8000 * STEPS)],
                                                minlength=size)
                            expected = [float(row[kind + suffix]) for suffix in
                                        ("_Hz", "_sd", "_silent", "_total")]
                            np.testing.assert_allclose([count.mean()/4, count.std()/4,
                                                        (count == 0).sum(), count.sum()], expected)
                        else:
                            hits = (t > 6000 * STEPS) & (t < 6040 * STEPS)
                            require(hits.sum() == int(row[kind + "_spikes"]), name + " spike count")
                            require(np.unique(ix[hits]).size == int(row[kind + "_active"]),
                                    name + " recruited cells")
                            if kind == "go":
                                late = (t >= 6040 * STEPS) & (t < 6500 * STEPS)
                                intervals.extend(recovery((ix[hits], t[hits]), (ix[late], t[late])))
            times = np.array(intervals)
            # The shortest possible right-censored delay is 460 ms. Earlier ranks are observed.
            require(np.median(times) < 460, "Median not identifiable at this horizon")
            hz = rest[version, arm]
            print(f"{name:34s} rest GrC {float(hz['gr_Hz']):.3f} Hz  "
                  f"GoC {float(hz['go_Hz']):.3f} Hz  "
                  f"censored {np.isinf(times).sum()}/{len(times)}  median {np.median(times):.3f} ms")
    print("Verified network, 8 resting sessions, 80 sensory trials and all MF input schedules.")


if __name__ == "__main__":
    main()
