#!/usr/bin/env bash
# bash build.sh graph.json opt output [bin25 bin125]
set -euo pipefail
p="${PYTHON:-python}"
graph="$1"
opt="$2"
out="$3"
shift 3
inc="$("$p" -B -c "import jax; print(jax.ffi.include_dir())")"
if [[ "$#" -eq 0 ]]; then set -- bin25 bin125; fi
for name in "$@"
do
  "$p" -B emit_hybrid.py "$graph" "$opt/$name" "$out/$name"
  "$CUDA_ROOT/bin/nvcc" -arch="${CUDA_ARCH:-sm_120}" -std=c++17 -O3 --shared -Xcompiler -fPIC \
    --expt-relaxed-constexpr --extended-lambda -I"$inc" -I"$opt/$name" -I"$out/$name" \
    -Xptxas=-v --cudart=static hybrid.cu -o "$out/$name/hybrid.so" > "$out/$name/log" 2>&1 || { tail -40 "$out/$name/log"; exit 1; }
  grep -A3 'Function properties for .*update_pf' "$out/$name/log" | head -4
  sha256sum "$out/$name/hybrid.so"
done
