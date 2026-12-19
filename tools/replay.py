"""Replay archived metrics directly from the paired spike trains. Requires SciPy."""
from pathlib import Path
import json
import numpy as np

from check_campaign import ARCHIVE, NET, TABLES, rows, require, sha
from protocol import ARMS, MF, GRC, GOC, STEPS, SEEDS, REST_BG, REST_END
from streams import read_author, Events
from rhythm import rest_suite
from sensory import sensory_suite, verify_author_stimulus
from excess_sync import measures

BSB = NET / "evidence/bsb_reference/events"


def unpack(record, session):
    return {pop: Events(record[f"{session}_{kind}_ix"].astype(int),
                        record[f"{session}_{kind}_at"].astype(float) / STEPS,
                        len(record[pop + "_ids"]))
            for kind, pop in (("mf", MF), ("gr", GRC), ("go", GOC))}


def rest(data, row):
    stats, _ = rest_suite(data, REST_BG)
    obs, _ = measures(data[GOC].window(REST_BG, REST_END).tracks(), [(REST_BG, REST_END)])
    near = obs["width_ms"][50]["near"]
    result = dict(near_raw=near["observed"], near_excess=near["excess"])
    for prefix, pop in (("gr", GRC), ("go", GOC)):
        spec = stats["oscillations"][pop]
        result[prefix + "_theta_peak"] = spec["author_smooth_theta_local"]["Hz"]
        result[prefix + "_theta_ratio"] = spec["fixed_ratio_5_10_over_3_30"]
    for field, value in result.items():
        np.testing.assert_allclose(value, float(row[field]), rtol=1e-7, atol=1e-10, err_msg=field)
    print(f"{row['version']} {row['arm']}: {result['go_theta_peak']:.2f} Hz GoC theta peak, "
          f"{near['observed']:.2%} raw coincidence, {near['excess']:.2%} excess", flush=True)


def sensory(name, trials):
    result, arrays = sensory_suite(trials, compute_mi=False)
    with np.load(TABLES / ("burst_" + name + ".npz"), allow_pickle=False) as published:
        for key in ("grc_spikes", "grc_latency_20", "grc_latency_40", "goc_spikes",
                    "goc_peak_Hz", "goc_postburst_interval_ms"):
            np.testing.assert_allclose(arrays[key], published[key], equal_nan=True, err_msg=name + key)
    print(f"{name}: mean active GrCs {result['activated_grc_40ms']['mean']:.1f}", flush=True)


def main():
    table = rows("rest.csv", ["version", "arm"])
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())["arms"]
    for version in ("baseline", "calibrated"):
        for arm in ARMS:
            name = version + "_" + arm
            path = ARCHIVE / (name + ".npz")
            require(sha(path) == manifest[name]["sha256"], name)
            with np.load(path, allow_pickle=False) as data:
                rest(unpack(data, "rest"), table[version, arm])
                sensory(name, [unpack(data, f"burst_{s}") for s in SEEDS])
    for arm, suffix in (("control", ""), ("no_gap", "_noGap")):
        events, _ = read_author(BSB / ("oscillations_4Hz" + suffix + ".npz"))
        rest(events, table["bsb", arm])
    paths = sorted(BSB.glob("results_sensory_burst_*.npz"))
    require(len(paths) == 10, "Missing author trials")
    sensory("bsb_control", [verify_author_stimulus(*read_author(p)) for p in paths])


if __name__ == "__main__":
    main()
