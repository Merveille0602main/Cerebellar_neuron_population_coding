#!/usr/bin/env bash
#SBATCH --job-name=fv2_checked
#SBATCH --partition=gpu_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --output=logs/fv2-checked-%A-%a.log
#SBATCH --error=logs/fv2-checked-%A-%a.err
# Continuation of the frozen baseline only. Each arm is scheduled after
# its own prior allocation. Branches already finished are never restarted.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
i=$SLURM_ARRAY_TASK_ID
arms=(control no_gap no_grc_gaba no_goc_inhibition)
arm=${arms[$i]}
budget=$1
[[ "$budget" =~ ^[0-9]+$ ]]
(( budget>0 && budget<=660 ))
sim="$PWD/app/Simplified-Network"
q="$sim/bsb_gates"
d="$sim/calibrated_v1_1218a"
s="$sim/pair_v1_1218a"
base="$PWD/results/bsb-2006764"
out="$PWD/results/calibrated-v1-1218a"
p="$PWD/env/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$s:$d:$q:$q/acceleration:$sim/validation_v2"
exec 7>"$out/resume-$arm.lock"
flock -n 7
(cd "$s" && sha256sum --quiet -c SHA256SUMS)
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
cmp "$q/acceleration/run_hh.sbatch" "$base/src-$arm/acceleration/run_hh.sbatch"
phase() {
    "$p" -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["phase"])' "$base/$arm/summary.json"
}
if test "$(phase)" = paused; then
    "$p" -B - "$base/$arm" <<'PY'
import json,sys,zipfile
from pathlib import Path
root=Path(sys.argv[1])
meta=json.loads((root/'summary.json').read_text())
assert meta['phase']=='paused' and meta['arm']==root.name and meta['hashes']['startup']=='baseline'
assert json.loads((root/'prelude_check.json').read_text())['short_prelude_check']
for name in ('quiet','warm','recent'):
    with zipfile.ZipFile(root/(name+'.zip')) as z:
        info=json.loads(z.read('index.json'))
    assert all(meta[k]==v for k,v in info['identity'].items())
    stage=info['progress']['label']
    part=info['progress']['part']
    assert meta['sessions'][stage]['done_ms']==part['done_ms']
    assert len(info['members'])==1189
    if name=='recent':
        assert not meta['sessions'][stage].get('complete')
        print('verified',root.name,meta['job'],stage,part['done_ms'],flush=True)
PY
    export BSB_PARENT_JOB=2006764
    bash "$q/acceleration/run_hh.sbatch"
fi
case "$(phase)" in
    complete)
        exec 8>"$out/refresh-1218.lock"
        flock -x 8
        "$p" -Bu "$s/paired_study.py" "$base" "$out" --arm "$arm"
        ;;
    paused)
        remaining=$((budget-(SECONDS+59)/60))
        if ((remaining<60)); then echo "Budget exhausted at a verified writing boundary"; exit 3; fi
        minimum=180
        if ((remaining<minimum)); then minimum=$remaining; fi
        sbatch --parsable --array="$i" --time="$remaining" --time-min="$minimum" --kill-on-invalid-dep=yes \
            --dependency="afterok:${SLURM_ARRAY_JOB_ID}_$i" "$out/resume_checked.sbatch" "$remaining"
        ;;
    *) echo "Unexpected state, refusing concurrent or unclean restart"; exit 4 ;;
esac
