#!/usr/bin/env python3
"""Select one saved pursuit stimulus and attach it to the full-scale calibrated network.

Project code. The context-managed builder keeps the calibrated profile active.
No events are resampled and no dynamics are run by this entry point.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from contextlib import contextmanager
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SPEC = ROOT / "data/full-v2/spec"
DEFAULT_INPUT = ROOT / "data/stimuli/pursuit_20"
INPUT_STOP_MS = 1100.0
DT_MS = 0.025
RUN_DURATION_MS = 1100.025


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repository_revision():
    """Git metadata is optional when sharing a source archive."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_stimulus(simulation_id, input_dir=DEFAULT_INPUT):
    """Return saved times keyed by original MF source_id and source metadata."""
    require(isinstance(simulation_id, str) and
            re.fullmatch(r"C20_(ipsi|contra)_R(00[1-9]|0[1-4][0-9]|050)", simulation_id) is not None,
            "编号应为 C20_ipsi_R001 至 R050，或 C20_contra_R001 至 R050。")
    data_dir = Path(input_dir).expanduser().resolve()
    index = [r for r in read_rows(data_dir / "trials.csv") if r["simulation_id"] == simulation_id]
    require(len(index) == 1, f"{simulation_id} 必须在试次表中恰好出现一次。")
    item = index[0]
    condition_id, repeat_text = simulation_id.rsplit("_R", 1)
    side = condition_id.removeprefix("C20_")
    code = 0 if side == "ipsi" else 1
    require(item["condition_id"] == condition_id and int(item["repeat_id"]) == int(repeat_text)
            and int(item["condition_code"]) == code and item["event_type"] == "simulated_poisson",
            "试次表中的条件标签或重复号不一致。")
    conditions = [r for r in read_rows(data_dir / "conditions.csv") if r["condition_id"] == condition_id]
    require(len(conditions) == 1, "条件表缺少所选条件，或出现重复。")
    condition = conditions[0]
    require(condition["direction"] == side and float(condition["target_speed_deg_s"]) == 20
            and float(condition["target_onset_ms"]) == 100
            and float(condition["input_stop_exclusive_ms"]) == INPUT_STOP_MS, "条件表的方向或时间不一致。")
    with np.load(SPEC / "populations/mossy_fibers.npz", allow_pickle=False) as f:
        raw_ids = f["source_ids"]
    require(raw_ids.ndim == 1 and raw_ids.size > 0 and raw_ids.dtype.kind in "iu"
            and len(set(raw_ids)) == len(raw_ids), "模型 MF 编号应为非空、不重复的整数。")
    ids = [int(i) for i in raw_ids]
    mapping = read_rows(data_dir / "mf_mapping.csv")
    require([int(r["source_id"]) for r in mapping] == ids, "MF对应表与此网络的编号或顺序不同。")
    require([int(r["local_index_0"]) for r in mapping] == list(range(len(ids))), "MF本地行序不一致。")
    require(item["event_file"] == f"spikes/{simulation_id}.csv", "事件相对路径不一致。")
    event_file = data_dir / item["event_file"]
    digest = sha256(event_file)
    require(digest == item["sha256"], f"事件文件校验值不符，请检查 {event_file}")
    schedules = {i: [] for i in ids}
    with event_file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ["model_mf_id", "spike_time_ms"], "脉冲表列名不一致。")
        for line, row in enumerate(reader, 2):
            require(None not in row and all(v is not None for v in row.values()), f"第{line}行列数异常。")
            key, t = int(row["model_mf_id"]), float(row["spike_time_ms"])
            require(key in schedules and math.isfinite(t) and 0 <= t < INPUT_STOP_MS,
                    f"第{line}行 MF 编号或事件时间异常。")
            seq = schedules[key]
            require(not seq or t > seq[-1], f"第{line}行事件重复或逆序。")
            seq.append(t)
    counts = {str(k): len(v) for k, v in schedules.items()}
    total = sum(counts.values())
    require(total == int(item["n_events"]), "读取的事件总数与试次表不同。")
    metadata = dict(
        simulation_id=simulation_id, condition_id=condition_id, direction=side,
        repeat_id=int(repeat_text), event_file=str(event_file), event_sha256=digest,
        mapping_sha256=sha256(data_dir / "mf_mapping.csv"),
        input_stop_exclusive_ms=INPUT_STOP_MS, target_onset_ms=100.0,
        dt_ms=DT_MS, suggested_run_duration_ms=RUN_DURATION_MS,
        mf_count=len(ids), total_mf_events=total,
        empty_mf_count=sum(not v for v in schedules.values()), mf_event_counts=counts,
        event_origin="previously generated independent Poisson simulations, loaded without resampling",
        seed_rule="SeedSequence([20261224, condition_code, repeat_id, model_mf_id])",
    )
    return {"spike_times_ms": schedules, "metadata": metadata}


def compare_source_table(table, ids, expected):
    actual_local = np.asarray(table.source_index)
    import brainunit as u
    actual_times = np.asarray(table.time.to_decimal(u.ms))
    order = np.lexsort((actual_times, actual_local))
    lengths = [len(expected[int(k)]) for k in ids]
    np.testing.assert_array_equal(actual_local[order], np.repeat(np.arange(len(ids)), lengths))
    np.testing.assert_array_equal(actual_times[order],
                                  np.concatenate([np.asarray(expected[int(k)], dtype=float) for k in ids]))
    return len(actual_times)


@contextmanager
def build_stimulated_network(simulation_id, input_dir=DEFAULT_INPUT):
    """Keep upstream calibrated profile active while building AND running.

    Use with build_stimulated_network(id) as (network, stimulus).
    Run one simulation per fresh Python process, as in the upstream runner.
    """
    stimulus = load_stimulus(simulation_id, input_dir)
    from pursuit_runtime import activate
    bc, runtime = activate()
    from binned_source import BinnedEventSequence
    from junction import NativeJunction
    from cerebellar_reproduction import granular_layer as g
    from cerebellar_reproduction.validation import validate_export
    import intrinsic_v1, model_v1, sparse_kinetics, low_memory

    validate_export(SPEC)
    intrinsic_v1.install()
    sparse_kinetics.install(extended=True)
    low_memory.install()
    factory = partial(BinnedEventSequence.from_times, dt_ms=DT_MS,
                      duration_ms=RUN_DURATION_MS,
                      max_unique_sources=stimulus["metadata"]["mf_count"])
    start = perf_counter()
    # This protocol supplies the entire MF schedule, with no added devices.
    with model_v1.profile(split=False):
        network, info = g.build_granular_layer(
            SPEC, ROOT / "data/morphologies.hdf5", ROOT / "assets/braincell",
            full=True, fold_pf=True,
            mossy_spike_times_ms=stimulus["spike_times_ms"],
            event_sequence_factory=factory)
        require(info["population_counts"] == {
            "mossy_fibers": 117, "glomerulus": 2336,
            "granule_cell": 28615, "golgi_cell": 70},
            "全尺度网络规模发生变化，请重新核验协议。")
        require(network.connections.n_rows == 623575, "全尺度受体路由数异常。")
        junction = NativeJunction.install(
            network, network.populations[g.GOC].cell, SPEC,
            ROOT / "data/morphologies.hdf5", record_voltage=False)
        same_node = model_v1.attach_gap(network)
        populations = g._all_populations(SPEC)
        schedules = stimulus["spike_times_ms"]
        mf_rows = compare_source_table(network.populations[g.MF].model.events,
                                       populations[g.MF], schedules)
        relays = g._load_contacts(SPEC)["mossy_to_glomerulus"].cells
        glomeruli, n = np.unique(relays[:, 1], return_counts=True)
        require(np.array_equal(glomeruli, populations[g.GLOM]) and np.all(n == 1),
                "小球上游MF应唯一。")
        parent = {int(gl): int(mf) for mf, gl in relays}
        glom_times = {int(gl): schedules[parent[int(gl)]] for gl in populations[g.GLOM]}
        glom_rows = compare_source_table(network.populations[g.GLOM].model.events,
                                         populations[g.GLOM], glom_times)
        for kind, expected in [(g.MF, schedules), (g.GLOM, glom_times)]:
            device = network.populations[kind].model
            rows = np.asarray(device._rows.value)
            counts = np.asarray(device._counts.value)[0]
            for j, key in enumerate(populations[kind]):
                want = np.floor(np.asarray(expected[int(key)]) / DT_MS + 0.5).astype(int)
                actual = np.repeat(np.flatnonzero(counts[rows[j]]),
                                   counts[rows[j], np.flatnonzero(counts[rows[j]])])
                np.testing.assert_array_equal(actual, want)
        metadata = stimulus["metadata"]
        metadata.update(
            population_counts=info["population_counts"], verified_mf_event_rows=mf_rows,
            verified_glomerulus_event_rows=glom_rows, routes=int(network.connections.n_rows),
            native_junction={**junction.metadata(), "integration": "calibrated parallel_previous_peer"}, same_node_gap_terms=same_node,
            build_seconds=round(perf_counter() - start, 3),
            braincell_runtime=runtime, python=sys.version, numpy=np.__version__,
            git_head=repository_revision(), network_spec="data/full-v2/spec",
            network_manifest_sha256=sha256(SPEC / "manifest.json"),
            model_profile="calibrated_v1; split=False; no initializer or added background",
            model_defaults={**model_v1.DEFAULTS, "split": False},
            gap_update="calibrated parallel_previous_peer, including four same-node terms",
            dt_ms=DT_MS, fold_pf=True, temperature_celsius=32,
            event_mode="upstream BinnedEventSequence, original timestamps retained",
            source_bins_preserve_multiplicity=True,
            calibration_code_sha256={name: sha256(ROOT / "calibrated_v1" / name)
                                     for name in ("model_v1.py", "intrinsic_v1.py")},
            dynamics_run=False)
        print(f"已选择 {simulation_id}", flush=True)
        print(f"MF {len(schedules)}，事件 {mf_rows}；小球 {len(parent)}，事件 {glom_rows}。", flush=True)
        print("全尺度网络：28615 GrC、70 GoC；623575 受体路由。尚未运行动力学。", flush=True)
        yield network, stimulus


def main():
    parser = argparse.ArgumentParser(description="将已有 MF 模拟刺激装入上游全尺度校准网络。")
    parser.add_argument("--validate-only", action="store_true", help="仅读取并核验刺激文件，不构建网络。")
    parser.add_argument("simulation_id", nargs="?", help="例如 C20_contra_R001。省略时会提示输入。")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT, help="刺激目录，默认使用仓库内 data/stimuli/pursuit_20。")
    parser.add_argument("--report", type=Path, help="可选，保存本次装载的JSON核验报告。")
    args = parser.parse_args()
    sim = args.simulation_id
    if sim is None:
        sim = input("请输入刺激编号（如 C20_contra_R001）后回车\n> ").strip()
    try:
        if args.validate_only:
            stim = load_stimulus(sim, args.input_dir)
            net = None
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(stim["metadata"], ensure_ascii=False, indent=2)+"\n", encoding="utf8")
            print(json.dumps(stim["metadata"], ensure_ascii=False, indent=2))
            return None, stim
        with build_stimulated_network(sim, args.input_dir) as (net, stim):
            pass
        if args.report:
            require(args.report.suffix.lower() == ".json", "核验报告请使用.json文件名。")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(stim["metadata"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("此入口只核验装载；推进动力学请使用 run_pursuit.py。", flush=True)
        
        return net, stim
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    network, stimulus = main()

