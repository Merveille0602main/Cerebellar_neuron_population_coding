#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p="${PYTHON:-python}"
cuda="${CUDA_ROOT:?set CUDA_ROOT}"
target="${CUDA_ARCH:-sm_120}"
out="$1"
mkdir -p "$out"
inc="$("$p" -B -c "import jax; print(jax.ffi.include_dir())")"
"$cuda/bin/nvcc" -arch="$target" -std=c++17 -O3 --shared -Xcompiler -fPIC \
  --expt-relaxed-constexpr --extended-lambda -I"$inc" \
  -Xptxas=-v --cudart=static port.cu -o "$out/port.so" > "$out/port.log" 2>&1 || { tail -40 "$out/port.log"; exit 1; }
grep -E 'Used .* registers|spill stores' "$out/port.log"
sha256sum "$out/port.so"
