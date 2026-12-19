#!/usr/bin/env bash
#SBATCH --job-name=rest_pair
#SBATCH --partition=gpu_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --output=logs/rest-pair-%A-%a.log
#SBATCH --error=logs/rest-pair-%A-%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$SLURM_JOB_PARTITION" = gpu_5090
root="$PWD"
sim="$root/app/Simplified-Network"
d="$sim/calibrated_v1_1218a"
q="$sim/bsb_gates"
s="$sim/pair_v1_1218a"
out="$root/results/rest-v1-1218a"
i=$SLURM_ARRAY_TASK_ID
arms=(no_grc_gaba no_goc_inhibition no_grc_gaba no_goc_inhibition)
versions=(baseline baseline calibrated calibrated)
arm=${arms[$i]}
version=${versions[$i]}
budget=$1
[[ "$budget" =~ ^[0-9]+$ ]]
(( budget<=720 && budget>0 ))
exec 9>"$out/$version-$arm.lock"
flock -n 9
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
(cd "$s" && sha256sum --quiet -c SHA256SUMS)
(cd "$out" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$out/build" "$out/cache" "$out/$version"
export CUDA_HOME=/data/apps/cuda/13.2
export PATH="$root/env/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$root/cupti/nvidia/cu13/lib:$CUDA_HOME/extras/CUPTI/lib64:$CUDA_HOME/lib64:/data/apps/cudnn/9.26.0.51_cuda13/lib:/data/apps/nccl/nccl-2.28.9-1/build/lib:${LD_LIBRARY_PATH:-}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache/mpl"
export JAX_COMPILATION_CACHE_DIR="$out/cache/jax"
export PYTHONPATH="$s:$d:$q:$q/acceleration:$sim/validation_v2"
p="$root/env/bin/python"
folder="$out/$version/$arm"
phase() {
    "$p" -B -c 'import sys,json; print(json.load(open(sys.argv[1]))["phase"])' "$folder/summary.json"
}
resume=()
if test -s "$folder/summary.json"; then
    if test "$(phase)" = complete; then echo "Already complete"; exit 0; fi
    test "$(phase)" = paused
    resume=(--resume)
fi
date -Is
echo "$SLURM_JOB_ID $version $arm"
gpu=$("$p" -c 'from four_gpu import visible_devices; c,=visible_devices();assert c["name"].endswith("RTX 5090");print(c["id"])')
export CUDA_VISIBLE_DEVICES="$gpu"
export BSB_CABLE_LIBRARY="$out/build/tree_$SLURM_JOB_ID.so"
bash "$q/acceleration/build.sh" "$p" "$CUDA_HOME" "$BSB_CABLE_LIBRARY"
"$p" -Bu "$out/rest_supplement.py" --arm "$arm" --version "$version" "${resume[@]}"
if test "$(phase)" = paused; then
    test -s "$folder/recent.zip" || test -s "$folder/quiet.zip"
    remaining=$((budget-(SECONDS+59)/60))
    if ((remaining<45)); then echo "Budget reached at a saved checkpoint"; exit 3; fi
    minimum=150
    if ((remaining<minimum));then minimum=$remaining;fi
    sbatch --parsable --array="$i" --time="$remaining" --time-min="$minimum" --kill-on-invalid-dep=yes \
        --dependency="afterok:${SLURM_ARRAY_JOB_ID}_$i" "$out/rest_supplement.sbatch" "$remaining"
else
    test "$(phase)" = complete
fi
date -Is
