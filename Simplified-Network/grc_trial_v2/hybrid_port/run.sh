#!/usr/bin/env bash
# Invoke with one stage at a time. No cloud access, appointments or background processes.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
p="${PYTHON:-python}"
work="${WORK:?set WORK to your scratch directory}"
opt="${OPT:?set OPT to the path with the compiled port and kinetics}"
ref="${REF:?set REF to the directory with calibrated reference traces}"
out="${OUTPUT:-$work/evaluated}"
mkdir -p "$out" "$work/reference" "$work/lean" "$work/loop"
export PYTHON="$p" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$here:$here/../port_lab:$here/.."
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lab="$here/../port_lab/results"
common=(--root "$opt" --bin "$work/bin" --laws "$lab" --out "$out" --frozen "$here/frozen.json")
screen=("${common[@]}" --work "$work/lean" --ref "$ref" --independent "$work/reference")
case "${1:-}" in
    build)
        bash build.sh "$lab/local_first.json" "$opt" "$work/bin"
        ;;
    pilot)
        "$p" -Bu test_run.py --root "$opt" --bin "$work/bin" --laws "$lab" --ref "$ref" --out "$out" --work "$work/raw" \
             --policies off s1 s2 s3 m1 m2 m3 m4 f3 without withoutQ
        ;;
    novel_reference)
        "$p" -Bu independent.py --out "$work/reference" --banks novel --dt .025 .0125
        ;;
    archive)
        for dt in .025 .0125; do
            "$p" -Bu stream.py "${screen[@]}" --dt "$dt" --banks archive
        done
        ;;
    paired)
        for dt in .025 .0125; do
            "$p" -Bu stream.py "${screen[@]}" --dt "$dt" --banks challenge dev novel
        done
        ;;
    current)
        OMP_NUM_THREADS=3 "$p" -Bu audit_current.py --graph "$lab/local_first.json" --work "$work/current" \
             --laws "$lab/circuit/laws14.json" --raw "$work/lean/stress_archive_0.025" \
             --record "$out/stress_archive_0.025.json" --out "$out" --cells "$here/../results/pf_split_cells.csv"
        ;;
    loop)
        "$p" -Bu loop_check.py "${common[@]}" --work "$work/loop" --control "${CONTROL:?set CONTROL to paired.npz}"
        ;;
    quiet)
        for arm in port hybrid; do
            "$p" -Bu quiet_loop.py "${common[@]}" --work "$work/loop" --arm "$arm"
        done
        ;;
    time)
        "$p" -Bu profile_time.py "${common[@]}" --anatomy "$here/../results/pf_split_cells.csv"
        ;;
    execution)
        "$p" -Bu execution.py "${common[@]}" --anatomy "$here/../results/pf_split_cells.csv"
        ;;
    fast)
        for dt in .025 .0125; do
            "$p" -Bu stream.py "${screen[@]}" --dt "$dt" --banks challenge dev novel --name fast --fast --transient
            "$p" -Bu stream.py "${screen[@]}" --dt "$dt" --banks archive --name fast --fast --transient
        done
        "$p" -Bu stream.py "${screen[@]}" --dt .025 --banks long --name fast --fast --transient
        ;;
    fastloop)
        "$p" -Bu fast_loop.py --root "$opt" --bin "$work/bin" --laws "$lab" --out "$out" --work "$work/loop"
        ;;
    long)
        "$p" -Bu independent.py --out "$work/reference" --banks long --dt .025
        "$p" -Bu stream.py "${screen[@]}" --dt .025 --banks long
        ;;
    no_predictor)
        "$p" -Bu stream.py "${screen[@]}" --dt .025 --banks dev challenge archive novel \
             --keep 0 3 6 9 13 --ablate 3 --name nopredictor
        ;;
    *) printf '%s\n' 'Choose build, pilot, novel_reference, archive, paired, current, loop, quiet, time, execution, long, no_predictor, fast, or fastloop.' >&2
       exit 2;;
esac
