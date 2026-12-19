#!/usr/bin/env bash
# Independent processes prevent model-profile and JAX cache cross-talk.
set -euo pipefail
cd "$(dirname "$0")"
p="$(command -v "${PYTHON:-python}")"
: "${CUDA_ROOT:?Set CUDA_ROOT to the nvcc toolkit root}"
work="${1:-$(mktemp -d "$HOME/pf-trial.XXXXXXXX")}"
mkdir -p "$work"
work="$(realpath "$work")"
for d in split ports boundary; do
    if [[ -e "$work/$d" ]]; then
        echo "Use a fresh directory for raw $d data." >&2
        exit 1
    fi
done
echo "Raw work directory $work"
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$work/xla" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.7
export BSB_CABLE_LIBRARY="$work/tree_kernel.so"
bash ../bsb_validation/acceleration/build.sh "$p" "$CUDA_ROOT" "$BSB_CABLE_LIBRARY"

# A short diagnostic with all 2935 readouts and the same 128 feedback cells.
for mode in paired core replay; do
    "$p" -u -B pf_split_run.py "$mode" --work "$work/split"
done
split_status=0
"$p" -B check_pf_split.py --work "$work/split" --dest "$work/split_audit" || split_status=$?
"$p" -B verify_pf_replay.py --path "$work/split_audit"
mkdir -p results/split_test
cp "$work/split_audit/"{summary.json,events.npz,voltage_samples.npz} results/split_test/

# Regenerates the trial-local result folders. Use a trial copy to keep old fits.
"$p" -u -B record_pf_ports.py --work "$work/ports"
"$p" -B pf_port_reference.py --raw "$work/ports" --braincell-cpu
"$p" -B pf_load_screen.py
"$p" -u -B pf_boundary_run.py --raw "$work/ports" --work "$work/boundary" --bank dev
if [[ "${PF_CHALLENGE:-0}" == 1 ]]; then
    "$p" -u -B pf_boundary_run.py --raw "$work/ports" --work "$work/boundary" --bank challenge
fi
"$p" -B check_pf_boundary.py --work "$work/boundary" --dest results/boundary_test
"$p" -B boundary_evidence.py --work "$work/boundary" --dest results/boundary_test
echo 'Review the resulting tables. Finishing this diagnostic does not authorize a model change.'
exit "$split_status"
