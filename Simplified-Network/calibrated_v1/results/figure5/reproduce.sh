#!/usr/bin/env bash
# In WSL, start at the existing environment with .venv-braincell-0.2.0 and ../bsb-experimental-data.
# All outputs stay under this Figure 5 directory. Use the repository's pinned BrainCell.
set -euo pipefail
export F="$(cd "$(dirname "$0")" && pwd)"
export A="$(cd "$F/../../.." && pwd)"
export P="$A/grc_trial_v2/port_lab"
export PYTHON="$PWD/.venv-braincell-0.2.0/bin/python"
export CUDA_ROOT="$PWD/.venv-braincell-0.2.0/lib/python3.13/site-packages/nvidia/cu13"
export PYTHONPATH="$P:$A/grc_trial_v2:$A/bsb_validation:$A/bsb_validation/acceleration:$A/calibrated_v1"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_ARCH=sm_120
export W="$F/build" BSB_CABLE_LIBRARY="$F/build/tree_kernel.so" JAX_COMPILATION_CACHE_DIR="$F/build/xla"
mkdir -p "$W"
if [[ ! -f "$F/bsb_voltage.npz" ]]; then
    "$PYTHON" -Bu "$F/extract.py" "$PWD/../bsb-experimental-data"
fi
if [[ ! -f "$F/tonic_318.npz" || ! -f "$F/off_328.npz" ]]; then
    bash "$A/bsb_validation/acceleration/build.sh" "$PYTHON" "$CUDA_ROOT" "$BSB_CABLE_LIBRARY"
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$PYTHON" -Bu "$F/prepare.py" > "$W/trace.log"
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" bash "$P/build.sh" "$W/off.json" .025 "$W/off"
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" bash "$P/build.sh" "$P/results/local_first.json" .025 "$W/tonic"
    for arm in tonic off; do
        if [[ ! -f "$F/warm_$arm.npz" ]]; then
            "$PYTHON" -Bu "$F/warm.py" "$arm"
        fi
        "$PYTHON" -Bu "$F/run.py" "$arm"
    done
fi
# Plotting in the Windows Python environment is documented in README.md.
