#!/usr/bin/env python3
"""Load one pursuit stimulus, simulate, save GrC/GoC activity and plot figures."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
from contextlib import ExitStack
import shutil
import sys
from time import perf_counter

import numpy as np
from load_mf_stimulus import (ROOT, SPEC, DEFAULT_INPUT, RUN_DURATION_MS, DT_MS,
                              build_stimulated_network, load_stimulus, sha256)

KINDS = ("granule_cell", "golgi_cell")
SHORT = {"granule_cell": "grc", "golgi_cell": "goc"}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def csv_file(path, header, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(data)


def histogram_rate(times, ids, duration_ms, bin_ms=25.0):
    times = np.asarray(times, dtype=np.float64)
    edges = np.r_[np.arange(0.0, duration_ms, bin_ms), duration_ms]
    edges = np.unique(edges)
    # Group the final 0.025 ms integration tail into the preceding display bin.
    if len(edges) > 2 and edges[-1] - edges[-2] < bin_ms * 0.5:
        edges = np.delete(edges, -2)
    counts = np.histogram(times, bins=edges)[0]
    return (edges[:-1] + edges[1:]) / 2, counts / (len(ids) * np.diff(edges) / 1000)


def plot_results(directory):
    """Redraw figures from saved files without loading or simulating a network."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    status = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    t = np.load(directory / "time_ms.npy", mmap_mode="r")
    duration = status["simulation"]["duration_ms"]
    colors = {"granule_cell": "#157a9b", "golgi_cell": "#b04a22"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle(status["simulation_id"] + " | simulated cellular activity", fontsize=17, weight="bold")
    for row, kind in enumerate(KINDS):
        name = SHORT[kind]
        ids = np.load(directory / f"{name}_source_ids.npy")
        v = np.load(directory / f"{name}_soma_v_mV.npy", mmap_mode="r")
        spikes = np.genfromtxt(directory / f"{name}_spikes.csv", delimiter=",", names=True,
                              encoding="utf-8-sig", dtype=None)
        spikes = np.atleast_1d(spikes)
        st = spikes["spike_time_ms"]
        sk = spikes["cell_source_id"]
        ax = axes[row, 0]
        for column in range(min(3, len(ids))):
            ax.plot(t, v[:, column], lw=0.85, label=str(ids[column]))
        ax.set(title=f"{name.upper()} | first 3 cells by source ID", ylabel="Soma voltage (mV)")
        ax.legend(title="Source ID", frameon=False, fontsize=8)
        ax = axes[row, 1]
        if len(st):
            ax.scatter(st, np.searchsorted(ids, sk), s=3 if kind == KINDS[0] else 7,
                       c=colors[kind], marker="|", linewidths=0.8)
        ax.set(title=f"{name.upper()} | {len(ids)} cells", ylabel="Cell index (0-based)",
               ylim=(-0.5, len(ids) - 0.5))
        ax = axes[row, 2]
        centers, rate = histogram_rate(st, ids, duration)
        ax.plot(centers, rate, color=colors[kind], lw=1.5, marker="o" if len(rate) == 1 else None)
        ax.set(title=f"{name.upper()} | population mean, 25 ms bins", ylabel="Spikes/s/cell")
        for ax in axes[row]:
            ax.axvline(100, ls="--", color="#61717e", lw=1)
            if duration > 750:
                ax.axvline(750, ls=":", color="#61717e", lw=1)
            ax.set_xlim(0, duration)
            ax.set_xlabel("Simulation time (ms)")
            ax.grid(axis="y", alpha=0.15)
    fig.savefig(directory / "activity_overview.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    fig.suptitle(status["simulation_id"] + " | input and population rates", fontsize=16, weight="bold")
    for ax, name, title, color in zip(axes, ["mf", "grc", "goc"],
                                     ["MF input", "GrC response", "GoC response"],
                                     ["#4c6173", colors[KINDS[0]], colors[KINDS[1]]]):
        table = np.genfromtxt(directory / f"{name}_population_rate.csv", delimiter=",", names=True,
                              encoding="utf-8-sig")
        table = np.atleast_1d(table)
        ax.plot(table["bin_center_ms"], table["mean_rate_sp_s"], color=color,
                marker="o" if len(table) == 1 else None)
        ax.axvline(100, ls="--", color="#61717e", lw=1)
        if duration > 750:
            ax.axvline(750, ls=":", color="#61717e", lw=1)
        ax.set(ylabel="Spikes/s/cell", title=title, xlim=(0, duration))
        ax.grid(axis="y", alpha=0.15)
    axes[-1].set_xlabel("Simulation time (ms)")
    fig.savefig(directory / "population_rates.png", dpi=150)
    plt.close(fig)


def simulate(simulation_id, *, duration_ms=RUN_DURATION_MS, output=None, input_dir=DEFAULT_INPUT,
             chunk_steps=1):
    if not (math.isfinite(duration_ms) and duration_ms > 0 and
            np.isclose(duration_ms / DT_MS, round(duration_ms / DT_MS), rtol=0, atol=1e-7)):
        raise ValueError("duration-ms必须是正数，并为0.025毫秒的整数倍。")
    if chunk_steps < 1:
        raise ValueError("chunk-steps必须为正整数。")
    # The full-population voltage export is about 10.1 GB at full duration.
    required_bytes = int(round(duration_ms / DT_MS)) * (28615 + 70) * 8 + 100_000_000
    target_parent = Path(output).expanduser().resolve().parent if output is not None else ROOT
    while not target_parent.exists():
        target_parent = target_parent.parent
    if shutil.disk_usage(target_parent).free < required_bytes:
        raise ValueError(f"输出磁盘空间不足；本次至少需要约 {required_bytes / 1e9:.2f} GB。")
    # Validate selection before creating a results directory.
    load_stimulus(simulation_id, input_dir)
    if output is None:
        output = ROOT / "runs/pursuit" / (simulation_id + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    print("结果目录 " + str(output), flush=True)
    started = perf_counter()
    status = dict(simulation_id=simulation_id, status="building", output=str(output),
                  duration_ms=duration_ms, dt_ms=DT_MS, dynamics_run=False)
    write_json(output / "run_status.json", status)
    try:
        session = ExitStack()
        network, stimulus = session.enter_context(build_stimulated_network(simulation_id, input_dir))
        import braincell as bc
        import brainunit as u
        import jax
        import record
        all_ids = {}
        n_steps = int(round(duration_ms / DT_MS))
        time_array = np.lib.format.open_memmap(output / "time_ms.npy", mode="w+", dtype=np.float64, shape=(n_steps,))
        voltage = {}
        voltage_min, voltage_max = {}, {}
        spike_rows = {k: [] for k in KINDS}
        for kind in KINDS:
            with np.load(SPEC / f"populations/{kind}.npz", allow_pickle=False) as f:
                ids = np.sort(f["source_ids"])
            all_ids[kind] = ids
            np.save(output / f"{SHORT[kind]}_source_ids.npy", ids)
            voltage_min[kind] = np.full(len(ids), np.inf)
            voltage_max[kind] = np.full(len(ids), -np.inf)
            voltage[kind] = np.lib.format.open_memmap(
                output / f"{SHORT[kind]}_soma_v_mV.npy", mode="w+", dtype=np.float64,
                shape=(n_steps, len(ids)))
        status.update(status="running", dynamics_run=True, completed_steps=0, total_steps=n_steps,
                      event_mode="upstream_binned", note="Same compiled scan and delivery buffers continue between chunks.")
        write_json(output / "run_status.json", status)
        print(f"开始网络仿真，共{n_steps}步、{duration_ms}毫秒。首次初始化和编译可能较慢。", flush=True)
        simulation_start = perf_counter()
        durations = []
        scans = {}
        # Reuse the upstream recorder. Its flags include several crossing
        # definitions; bit 2 (-20 mV up-crossing) is the upstream study measure.
        probes = np.arange(len(all_ids[KINDS[0]]))
        for first in range(0, n_steps, chunk_steps):
            steps = min(chunk_steps, n_steps - first)
            part_started = perf_counter()
            if steps not in scans:
                scans[steps] = record.recording(network, DT_MS, steps, probes)
            calcium, signals = jax.block_until_ready(scans[steps](first))
            if not np.isfinite(np.asarray(calcium)).all():
                raise RuntimeError("GrC钙状态出现非有限值。")
            clock = np.arange(first + 1, first + steps + 1) * DT_MS
            time_array[first:first + steps] = clock
            for kind, signal in zip(KINDS, signals, strict=True):
                flags, values, bad = map(np.asarray, signal)
                if bad.any() or values.shape != (steps, len(all_ids[kind])) or not np.isfinite(values).all():
                    raise RuntimeError(kind + " 胞体电压维度或有限值异常。")
                voltage[kind][first:first + steps] = values
                voltage_min[kind] = np.minimum(voltage_min[kind], values.min(axis=0))
                voltage_max[kind] = np.maximum(voltage_max[kind], values.max(axis=0))
                tick, cell = np.nonzero(flags & 2)
                spike_rows[kind].extend(zip(all_ids[kind][cell].tolist(), clock[tick].tolist()))
            time_array.flush()
            for v in voltage.values():
                v.flush()
            durations.append(perf_counter() - part_started)
            status.update(completed_steps=first + steps, completed_time_ms=(first + steps) * DT_MS,
                          elapsed_seconds=round(perf_counter() - started, 3))
            write_json(output / "run_status.json", status)
            print(f"进度 {(first + steps) / n_steps:.1%} | 仿真 {(first + steps) * DT_MS:.2f}/{duration_ms:.2f} ms | 本段 {durations[-1]:.1f} s", flush=True)
        records = []
        for kind in KINDS:
            ids = all_ids[kind]
            rows = sorted(spike_rows[kind], key=lambda r: (r[1], r[0]))
            csv_file(output / f"{SHORT[kind]}_spikes.csv", ["cell_source_id", "spike_time_ms"], rows)
            count = {int(i): 0 for i in ids}
            for key, _ in rows:
                count[key] += 1
            records.extend([kind, int(key), count[int(key)], count[int(key)] / (duration_ms / 1000),
                            float(voltage_min[kind][j]), float(voltage_max[kind][j])]
                           for j, key in enumerate(ids))
        csv_file(output / "cell_summary.csv",
                 ["population", "cell_source_id", "spike_count", "mean_rate_sp_s", "min_soma_v_mV", "max_soma_v_mV"], records)
        example_columns = [time_array]
        example_names = ["simulation_time_ms"]
        for kind in KINDS:
            for j in range(min(3, len(all_ids[kind]))):
                example_columns.append(voltage[kind][:, j])
                example_names.append(f"{SHORT[kind]}_{all_ids[kind][j]}_soma_v_mV")
        csv_file(output / "example_voltages.csv", example_names, zip(*example_columns, strict=True))
        for name, times, ids in [
            ("mf", np.concatenate([np.asarray(t) for t in stimulus["spike_times_ms"].values()]), np.array(list(stimulus["spike_times_ms"]))),
            *[(SHORT[k], np.array([r[1] for r in spike_rows[k]]), all_ids[k]) for k in KINDS]]:
            centers, rate = histogram_rate(times, ids, duration_ms)
            csv_file(output / f"{name}_population_rate.csv", ["bin_center_ms", "mean_rate_sp_s"], zip(centers, rate))
        summary = dict(stimulus["metadata"])
        summary.update(
            status="completed", dynamics_run=True,
            simulation=dict(duration_ms=duration_ms, dt_ms=DT_MS, steps=n_steps, chunk_steps=chunk_steps,
                            chunks=len(durations), input_fully_covered=duration_ms >= RUN_DURATION_MS,
                            target_onset_ms=100, target_stop_ms=750, no_new_warmup=True,
                            event_mode="upstream BinnedEventSequence",
                            recording="all GrC/GoC somata after each integration step",
                            spike_definition="upward crossing of -20 mV, upstream recorder flag bit 2",
                            spike_timestamp="right endpoint of integration step",
                            population_rate_bin_ms=25, mean_rate_denominator_s=duration_ms / 1000,
                            chunk_wall_seconds=durations,
                            simulation_wall_seconds=perf_counter() - simulation_start),
            cell_spike_counts={k: len(v) for k, v in spike_rows.items()},

            elapsed_seconds=perf_counter() - started,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            packages={k: version(k) for k in ("numpy", "jax", "jaxlib", "brainstate", "brainunit", "matplotlib")},
            code_sha256={p.name: sha256(p) for p in [Path(__file__), ROOT / "load_mf_stimulus.py",
                                                    ROOT / "pursuit_runtime.py", ROOT / "junction.py",
                                                    ROOT.parent / "src/cerebellar_reproduction/granular_layer.py"]},
            limitations=["No learning or eye-movement output model.",
                         "Count-table multiplicity is retained; receptor payload>0 and Cdur can combine releases.",
                         "Existing nearest-step and receptor Cdur rules remain active."])
        write_json(output / "summary.json", summary)
        status.update(status="plotting")
        write_json(output / "run_status.json", status)
        plot_results(output)
        status.update(status="completed", elapsed_seconds=round(perf_counter() - started, 3))
        write_json(output / "run_status.json", status)
        print("运行完成，数据和图片已保存至 " + str(output), flush=True)
        return output
    except BaseException as exc:
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error_type=type(exc).__name__, error=str(exc))
        write_json(output / "run_status.json", status)
        raise
    finally:
        if "session" in locals():
            session.close()


def main():
    parser = argparse.ArgumentParser(description="选择MF刺激，运行全尺度校准网络，保存GrC/GoC活动并画图。")
    parser.add_argument("simulation_id", nargs="?", help="例如 C20_contra_R001，省略时提示输入。")
    parser.add_argument("--output", type=Path, help="结果目录，默认自动创建带时间戳的新目录。")
    parser.add_argument("--duration-ms", type=float, default=RUN_DURATION_MS,
                        help="默认1100.025毫秒。较短值仅用于调试，报告会标记输入未完整覆盖。")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--chunk-steps", type=int, default=1)
    parser.add_argument("--plot-only", type=Path, help="从已有结果目录重画图片，不运行网络。")
    args = parser.parse_args()
    if args.plot_only:
        plot_results(args.plot_only.resolve())
        print("图片已从已有数据重画，无需重新仿真。")
        return
    sim = args.simulation_id or input("请输入模拟编号（例如 C20_contra_R001）\n> ").strip()
    simulate(sim, duration_ms=args.duration_ms, output=args.output, input_dir=args.input_dir,
             chunk_steps=args.chunk_steps)


if __name__ == "__main__":
    main()
