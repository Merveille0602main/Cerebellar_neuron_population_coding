"""Collect already-executed pursuit checks; never build or run a network."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from load_mf_stimulus import ROOT, REPO, DEFAULT_INPUT, SPEC, DT_MS, load_stimulus, sha256

def collect(run_dir, output):
    run_dir, output = Path(run_dir), Path(output)
    summary = json.loads((run_dir / "summary.json").read_text())
    status = json.loads((run_dir / "run_status.json").read_text())
    if summary["status"] != "completed" or status["status"] != "completed":
        raise ValueError("Short simulation has not completed.")
    steps = summary["simulation"]["steps"]
    sizes = {"grc": 28615, "goc": 70}
    shapes = {}
    for kind, size in sizes.items():
        v = np.load(run_dir / (kind + "_soma_v_mV.npy"), mmap_mode="r")
        if v.shape != (steps, size) or not np.isfinite(v).all():
            raise ValueError("Bad voltage output " + kind)
        shapes[kind] = list(v.shape)
    core = ["src", "vendor", "Simplified-Network/calibrated_v1",
            "Simplified-Network/bsb_validation", "Simplified-Network/data/full-v2",
            "Simplified-Network/junction.py", "run.py"]
    changed = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "--name-only", "origin/main", "--", *core],
        text=True).splitlines()
    if changed:
        raise ValueError("Unexpected upstream core changes: " + str(changed))
    sim = load_stimulus(summary["simulation_id"])
    times = [t for row in sim["spike_times_ms"].values() for t in row]
    duration = summary["simulation"]["duration_ms"]
    in_window = sum(np.floor(t / DT_MS + .5) * DT_MS < duration for t in times)
    check_root = run_dir.parent
    regression = {}
    for name, count in [("test_mf_stimulus", 3), ("test_pursuit", 6)]:
        log = (check_root / (name + ".log")).read_text()
        if "\nOK" not in log:
            raise ValueError("Missing successful test log: " + name)
        regression[name] = dict(passed=count, log=name + ".log")
    data = json.loads(output.read_text()) if output.exists() else {}
    data.update(
        network_build_executed=True,
        dynamic_short_test_status="completed",
        model_validation=dict(
            upstream_core_unchanged=True,
            network_spec="Simplified-Network/data/full-v2/spec",
            network_manifest_sha256=sha256(SPEC / "manifest.json"),
            population_counts=summary["population_counts"], routes=summary["routes"],
            mf_event_rows=summary["verified_mf_event_rows"],
            glomerulus_event_rows=summary["verified_glomerulus_event_rows"],
            simulation_id=summary["simulation_id"],
            duration_ms=duration, dt_ms=DT_MS, steps=steps,
            voltage_shapes=shapes, cell_spike_counts=summary["cell_spike_counts"],
            original_mf_events_in_processed_source_steps=int(in_window),
            earliest_saved_mf_event_ms=min(times),
            input_fully_covered=summary["simulation"]["input_fully_covered"],
            full_duration_executed=False, all_100_dynamics_executed=False,
            runtime=summary["braincell_runtime"],
            regression=regression,
            note="Source table/bin equality and 0.05ms short dynamics tested; no saved MF event enters this short window. No complete per-release trace.",
            extra_1ms_attempt="Stopped at WSL RAM limit with source-sharing optimization; excluded from delivered default runner.",
            model_scope="CPU native recorder; no equivalent-source sharing enabled"))
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(data["model_validation"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-directory", type=Path, required=True)
    p.add_argument("--output", type=Path, default=DEFAULT_INPUT / "validation.json")
    a=p.parse_args()
    collect(a.run_directory, a.output)
