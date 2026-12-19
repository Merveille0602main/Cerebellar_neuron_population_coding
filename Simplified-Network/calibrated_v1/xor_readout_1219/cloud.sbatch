#!/bin/bash
#SBATCH --job-name=gcl_xor
#SBATCH --partition=gpu_4090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/gcl-xor-%A-%a.log
#SBATCH --error=logs/gcl-xor-%A-%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
root=$PWD
sim="$root/app/Simplified-Network"
q="$sim/bsb_gates"
d="$sim/calibrated_v1_1218a"
arms=(control no_grc_gaba)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
out="$root/results/gcl-xor-$SLURM_ARRAY_JOB_ID"
src="$root/$1"
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
(cd "$src" && sha256sum --quiet -c forward.sha256)
mkdir -p "$out/cache" "$out/build"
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
date -Is
echo "$SLURM_JOB_ID $arm"
gpu=$("$p" -c 'from four_gpu import visible_devices; c,=visible_devices();assert "RTX 4090" in c["name"];print(c["id"])')
export CUDA_VISIBLE_DEVICES="$gpu"
export BSB_CABLE_LIBRARY="$out/build/tree_$SLURM_JOB_ID.so"
inc=$("$p" -B -c 'import jax; print(jax.ffi.include_dir())')
"$CUDA_HOME/bin/nvcc" -arch=sm_89 -std=c++17 -O3 --shared -Xcompiler -fPIC \
   --expt-relaxed-constexpr --extended-lambda -I"$inc" --cudart=static \
   "$q/acceleration/tree_kernel.cu" -o "$BSB_CABLE_LIBRARY"
"$p" -Bu "$src/forward.py" "$arm" "$out/$arm"
date -Is
