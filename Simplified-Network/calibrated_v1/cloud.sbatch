#!/usr/bin/env bash
#SBATCH --job-name=goc_cal_v1
#SBATCH --partition=gpu_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --output=logs/cal-v1-%A-%a.log
#SBATCH --error=logs/cal-v1-%A-%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$SLURM_JOB_PARTITION" = gpu_5090
root="$PWD"
tag=$1
run=$2
stage=$3
[[ "$tag" =~ ^calibrated_v1_[0-9a-z_]+$ ]]
[[ "$run" =~ ^calibrated-v1-[0-9a-z-]+$ ]]
[[ "$stage" =~ ^[0-9]+$ ]]
sim="$root/app/Simplified-Network"
d="$sim/$tag"
q="$sim/bsb_gates"
base="$root/results/bsb-2006764"
out="$root/results/$run"
arms=(control no_gap no_grc_gaba no_goc_inhibition)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
test -s "$base/$arm/summary.json"
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$out" "$out/build" "$out/cache"
exec 9>"$out/$arm.lock"
flock -n 9
if test -s "$out/version"; then
    test "$(cat "$out/version")" = "$tag"
else
    printf '%s\n' "$tag" >"$out/version"
fi
export CUDA_HOME=/data/apps/cuda/13.2
export PATH="$root/env/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$root/cupti/nvidia/cu13/lib:$CUDA_HOME/extras/CUPTI/lib64:$CUDA_HOME/lib64:/data/apps/cudnn/9.26.0.51_cuda13/lib:/data/apps/nccl/nccl-2.28.9-1/build/lib:${LD_LIBRARY_PATH:-}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache/mpl"
export JAX_COMPILATION_CACHE_DIR="$out/cache/jax"
export PYTHONPATH="$d:$q:$q/acceleration:$sim/validation_v2"
p="$root/env/bin/python"
resume=()
if test -s "$out/$arm/summary.json"; then
    if "$p" -c 'import sys,json; sys.exit(0 if json.load(open(sys.argv[1]))["phase"]=="complete" else 1)' "$out/$arm/summary.json"; then
        echo "Already complete $arm"
        exit 0
    fi
    resume=(--resume)
fi
date -Is
echo "$SLURM_JOB_ID $tag $run $arm"
gpu=$("$p" -c 'from four_gpu import visible_devices; c,=visible_devices();assert c["name"].endswith("RTX 5090");print(c["id"])')
export CUDA_VISIBLE_DEVICES="$gpu"
export BSB_CABLE_LIBRARY="$out/build/tree_$SLURM_JOB_ID.so"
bash "$q/acceleration/build.sh" "$p" "$CUDA_HOME" "$BSB_CABLE_LIBRARY"
"$p" -Bu "$d/run_calibrated.py" --arm "$arm" --out "$out/$arm" --baseline "$base/$arm" --stage-ms "$stage" "${resume[@]}"
"$p" -Bu "$d/paired_report.py" "$base" "$out" --arm "$arm"
date -Is
