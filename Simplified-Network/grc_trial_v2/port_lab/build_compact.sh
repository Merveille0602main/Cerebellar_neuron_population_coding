#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p="${PYTHON:-python}"
cuda="${CUDA_ROOT:?set CUDA_ROOT}"
target="${CUDA_ARCH:-sm_120}"
graph="$1"
out="$2"
"$p" -Bu emit_compact.py "$graph" "$out"
inc="$("$p" -B -c "import jax; print(jax.ffi.include_dir())")"
"$cuda/bin/nvcc" -arch="$target" -std=c++17 -O3 --shared -Xcompiler -fPIC \
 --expt-relaxed-constexpr --extended-lambda -I"$inc" -I"$out" -Xptxas=-v \
 --cudart=static compact.cu -o "$out/compact.so" >"$out/compact.log" 2>&1 || { tail -30 "$out/compact.log"; exit 1; }
grep -E 'Used .* registers|spill stores' "$out/compact.log"
sha256sum "$out/compact.so"
