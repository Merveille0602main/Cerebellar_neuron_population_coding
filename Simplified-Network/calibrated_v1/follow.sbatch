#!/usr/bin/env bash
#SBATCH --job-name=cal1_pair
#SBATCH --partition=gpu_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --output=logs/cal-pair-%A-%a.log
#SBATCH --error=logs/cal-pair-%A-%a.err
# Independent processes and outputs. A continuation runs only after a clean stop.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
tag=$1
run=$2
study=$3
budget=$4
[[ "$tag" =~ ^calibrated_v1_[0-9a-z_]+$ && "$study" =~ ^pair_v1_[0-9a-z_]+$ ]]
[[ "$run" =~ ^calibrated-v1-[0-9a-z-]+$ && "$budget" =~ ^[0-9]+$ ]]
(( budget<=2160 && budget>0 ))
root="$PWD"
d="$root/app/Simplified-Network/$tag"
q="$root/app/Simplified-Network/bsb_gates"
s="$root/app/Simplified-Network/$study"
out="$root/results/$run"
base="$root/results/bsb-2006764"
p="$root/env/bin/python"
arms=(control no_gap no_grc_gaba no_goc_inhibition)
i=$SLURM_ARRAY_TASK_ID
arm=${arms[$i]}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$s:$d:$q:$q/acceleration:$root/app/Simplified-Network/validation_v2"
(cd "$s" && sha256sum --quiet -c SHA256SUMS)
test "$(cat "$out/version")" = "$tag"
(
    flock -x 8
    if test ! -f "$out/preflight.ok"; then
        "$p" -Bu "$s/paired_study.py" "$base" "$out" --check
        printf '%s\n' "$tag" > "$out/preflight.ok"
    fi
    test "$(cat "$out/preflight.ok")" = "$tag"
) 8>"$out/preflight.lock"
bash "$d/cloud.sbatch" "$tag" "$run" 0
phase=$("$p" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["phase"])' "$out/$arm/summary.json")
if test "$phase" = complete; then
    "$p" -Bu "$s/paired_study.py" "$base" "$out" --arm "$arm"
elif test "$phase" = paused; then
    # Bound total wall allocation per intervention. Never retry a failure.
    test -s "$out/$arm/recent.zip" || test -s "$out/$arm/warm.zip" || test -s "$out/$arm/quiet.zip"
    remaining=$((budget - (SECONDS+59)/60))
    if (( remaining<60 )); then echo "Reached wall budget at a saved checkpoint"; exit 3; fi
    minimum=360
    if (( remaining<minimum )); then minimum=$remaining; fi
    sbatch --parsable --array="$i" --time="$remaining" --time-min="$minimum" --kill-on-invalid-dep=yes \
        --dependency="afterok:${SLURM_ARRAY_JOB_ID}_$i" "$s/follow.sbatch" "$tag" "$run" "$study" "$remaining"
else
    echo "Unexpected stage: $phase"
    exit 4
fi
