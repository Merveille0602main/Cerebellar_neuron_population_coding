"""Portable entry points for the released calibrated granular-layer experiments."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
NET = ROOT / "Simplified-Network"
CORE = NET / "bsb_validation"
ACC = CORE / "acceleration"
CAL = NET / "calibrated_v1"
XOR = CAL / "xor_readout_1219"
ARMS = ("control", "no_gap", "no_grc_gaba", "no_goc_inhibition")


def environment(platform):
    env = os.environ.copy()
    paths = [ROOT / "vendor/braincell", ROOT / "src", CAL, CORE, ACC, NET,
             NET / "validation_v2", ROOT / "Cerebellar_Temporal_Binding"]
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONNOUSERSITE="1",
               JAX_PLATFORMS=platform, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join(map(str, paths)))
    return env


def run(env, *args):
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, env=env, check=True)


def paired_run(options):
    if os.name != "posix":
        raise SystemExit("The CUDA runner uses Linux. Use Linux or WSL2.")
    output = options.output.expanduser().resolve()
    if output == ROOT or (ROOT in output.parents and not output.is_relative_to(NET / "runs")):
        raise SystemExit("Choose an output directory outside the repository or in Simplified-Network/runs.")
    root = output / options.arm
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")).resolve()
    if not (cuda / "bin/nvcc").is_file():
        raise SystemExit("Set CUDA_HOME to a toolkit that supports sm_120.")
    root.mkdir(parents=True, exist_ok=False)
    env = environment("cuda")
    lib = root / "tree_kernel.so"
    env.update(BSB_CABLE_LIBRARY=str(lib), XLA_PYTHON_CLIENT_PREALLOCATE="false")
    subprocess.run(["bash", str(ACC / "build.sh"), sys.executable, str(cuda), str(lib)],
                   cwd=ROOT, env=env, check=True)
    baseline = root / "baseline"
    run(env, ACC / "launch_hh.py", "--arm", options.arm, "--out", baseline)
    run(env, CAL / "run_calibrated.py", "--arm", options.arm,
        "--baseline", baseline, "--out", root / "calibrated")
    print(f"Completed paired runs in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Audit recorded experiments on CPU with NumPy")
    commands.add_parser("replay", help="Recalculate matching BSB and model statistics from spikes")
    commands.add_parser("smoke", help="Check real contacts, delays and schedules with BrainCell on CPU")
    commands.add_parser("test", help="Run the CPU regression tests, including BSB extracts")
    pair = commands.add_parser("pair", help="Run the full baseline and calibrated model on one RTX 5090")
    pair.add_argument("--arm", choices=ARMS, required=True)
    pair.add_argument("--output", type=Path, default=NET / "runs/new-pairs")
    args = parser.parse_args()
    cpu = environment("cpu")
    if args.command == "verify":
        run(cpu, ROOT / "tools/check_campaign.py")
        run(cpu, XOR / "verify.py")
    elif args.command == "replay":
        run(cpu, ROOT / "tools/replay.py")
    elif args.command == "test":
        run(cpu, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
            ROOT / "tests", NET / "test_junction.py", CAL / "test_pairing.py",
            CAL / "test_paired_metrics.py", CORE / "test_metrics.py", CORE / "test_monitor.py")
        # Isolate experiments with homonymous analysis modules.
        trials = NET / "grc_trial_v2"
        for suite in (XOR / "test_readout.py", trials / "port_lab/test_scoring.py",
                      trials / "hybrid_port/test_evidence.py"):
            run(cpu, suite)
    elif args.command == "smoke":
        run(cpu, CAL / "check_inputs.py")
    else:
        paired_run(args)


if __name__ == "__main__":
    main()
