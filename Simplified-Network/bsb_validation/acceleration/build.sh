#!/usr/bin/env bash
# Usage: bash build.sh /absolute/python /absolute/cuda/root [output]
set -eu
cd "$(dirname "$0")"
p="$1"
cuda="$2"
out="${3:-tree_kernel.so}"
inc=$("$p" -B -c "import jax;print(jax.ffi.include_dir())")
test -f "$inc/xla/ffi/api/ffi.h"
"$cuda/bin/nvcc" -arch=sm_120 -std=c++17 -O3 --shared -Xcompiler -fPIC \
    --expt-relaxed-constexpr --extended-lambda -I"$inc" \
    --cudart=static tree_kernel.cu -o "$out"
ls -lh "$out"
