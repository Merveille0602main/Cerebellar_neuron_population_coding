#!/usr/bin/env bash
# Requires the pinned JAX, nvcc and calibrated_v1 sources. Each dt has its own binary.
set -euo pipefail
cd "$(dirname "$0")"
p="${PYTHON:-python}"
cuda="${CUDA_ROOT:?set CUDA_ROOT}"
target="${CUDA_ARCH:-sm_120}"
graph="$1"
dt="$2"
out="$3"
mkdir -p "$out"
"$p" -Bu emit_step.py "$graph" "$out" --dt "$dt"
inc="$("$p" -B -c "import jax; print(jax.ffi.include_dir())")"
"$cuda/bin/nvcc" -arch="$target" -std=c++17 -O3 --shared -Xcompiler -fPIC \
  --expt-relaxed-constexpr --extended-lambda -I"$inc" -I"$out" \
  -Xptxas=-v --cudart=static ionic.cu -o "$out/ionic.so" > "$out/nvcc.log" 2>&1 || { tail -40 "$out/nvcc.log"; exit 1; }
grep -E 'Used .* registers|spill stores' "$out/nvcc.log" | head -16
sha256sum "$out/ionic.so"
