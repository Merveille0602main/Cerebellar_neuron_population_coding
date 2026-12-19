#!/usr/bin/env bash
# Reproduce the isolated trial. Invoke from WSL with a CUDA 12.0-capability GPU.
# PYTHON and CUDA_ROOT refer to the active BrainCell environment and nvcc root.
set -euo pipefail
cd "$(dirname "$0")"
p="${PYTHON:-python}"
: "${CUDA_ROOT:?Set CUDA_ROOT to the CUDA toolkit root with bin/nvcc}"
work="${1:-$(mktemp -d /tmp/grc-paired.XXXXXXXX)}"
mkdir -p "$work"
work="$(realpath "$work")"
echo "Independent trial directory $work"
if [[ -e "$work/frozen" || -e "$work/raw" ]]; then
    echo "Choose a fresh trial directory to keep trajectories distinct." >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$work/jax" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.7
export BSB_CABLE_LIBRARY="$work/tree_kernel.so"
bash ../bsb_validation/acceleration/build.sh "$(command -v "$p")" "$CUDA_ROOT" "$BSB_CABLE_LIBRARY"
models=(taper27x12R5490 taper35x9R5177 taper45x4R7500 taper37x9R6169 taper41x6R5691)
"$p" -B simulate_trial.py --models ref cut21 taper13x6 --work "$work/raw"
"$p" -B compare.py --work "$work/raw" --output "$work"
"$p" -B screen.py --out "$work/screen"
"$p" -B check_screen.py --screen "$work/screen" --development "$work/raw" --out "$work/screen"
"$p" -B screen.py --variant impedance --out "$work/impedance"
"$p" -B fit.py "$work/impedance/screen.json"
JAX_PLATFORMS=cpu "$p" -B geometry.py --models "${models[@]}" --out "$work/geometry.json"
for m in "${models[@]}"; do
    "$p" -B network_trial.py --model "$m" --out "$work/wiring_$m.json"
done
for m in ref "${models[@]}"; do
    "$p" -B validate_gpu.py --models "$m" --work "$work/frozen"
    if [[ "$m" == ref ]]; then
        "$p" -B export_events.py --work "$work/frozen" --model ref --dest "$work"
        continue
    fi
    "$p" -B confirm.py --work "$work/frozen" --model "$m" --dest "$work/$m" --development "$work/raw"
    "$p" -B plot_trial.py --raw "$work/frozen" --cut "$work/raw/dev_0.025_cut21.npy" --model "$m" --out "$work/$m/step10.svg"
    "$p" -B export_events.py --work "$work/frozen" --model "$m" --dest "$work/$m"
done
"$p" -B benchmark.py --models "${models[0]}" "${models[1]}" --out "$work/benchmark.json"
"$p" -B benchmark.py --models "${models[3]}" "${models[4]}" "${models[2]}" --out "$work/benchmark_second.json"
"$p" -B summarize.py --root "$work"
"$p" -B example_traces.py --work "$work/frozen" --out "$work/example_traces.npz"
"$p" -B overview.py --root "$work"
echo "See each confirmation.json for pass or fail. Tests do not change the network defaults."
