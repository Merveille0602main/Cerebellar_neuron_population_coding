"""Choose by development only, store a single policy before challenge testing."""
import json,hashlib
from pathlib import Path

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def choose(file):
    a=json.loads(file.read_text())
    if a['bank']!='dev' or a['dt_ms']!=.025 or a['cuts']!=[0,3,6,9,13] or len(a['cases'])!=25:
        raise ValueError('Expected only the five-cut nominal pilot')
    viable={}
    for key,p in a['policies'].items():
        g=[a['groups'][f'{key}_{k}'] for k in a['cuts']]
        if p[5]!=1 or not p[1] or not all(z['passed'] and z['shifted_detector_events']==0 for z in g):continue
        viable[key]=sum(z['mean_skip'] for z in g)/len(g)
    label=max(sorted(viable),key=viable.get)
    return dict(policies={label:a['policies'][label]},pilot_sha256=digest(file),
        rule='After viewing the nominal development screen, require strict pass and zero detector shifts on all five cuts. '
             'Among corrected quadratic policies choose largest mean skip fraction. Use the same physical thresholds on both grids.',
        passing=viable,columns=['explicit_anchors','prediction_slots','max_slope_mV_per_ms','max_curvature_mV_per_ms2','max_voltage_mV','mode'],
        test='Freeze before running challenge, archive or independent candidate trials. Original strict criteria unchanged. '
             'Check all 13 PF sites in addition to the true retained prefix, report all nonfinite states as failures.',
        independent_sha256=digest(Path(__file__).with_name('independent.py')),solver_sha256=digest(Path(__file__).with_name('hybrid.py')))
if __name__=='__main__':
    root=Path(__file__).parent
    data=choose(root/'results/pilot_dev_0.025.json')
    print(data)
    (root/'frozen.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
