"""Replace one misleading, legacy diagnostic label, preserving the raw value and hash."""
import json,hashlib
from pathlib import Path

ORIGINAL='9274eb1ba67761553ca5be59efa99fc07945c95c637bec8abd6d470952bda3ea'
OLD='global_batch_max_sodium_mass_error'
NEW='global_batch_max_abs_derived_I6'

def fix(f):
    raw=f.read_bytes()
    data=json.loads(raw)
    m=data.get('metadata',{})
    if OLD not in m:return False
    assert m['criteria']==ORIGINAL and NEW not in m
    m[NEW]=m.pop(OLD)
    m['diagnostic_name_correction']=dict(prior_label=OLD,new_label=NEW,
        reason='The generator exposes 12 independent Nav fields. The absolute complement is |I6|.',
        unchanged_value=m[NEW],original_report_sha256=hashlib.sha256(raw).hexdigest())
    f.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(f.name)
    return True

if __name__=='__main__':
    base=Path(__file__).resolve().parent/'results'
    for file in sorted(base.glob('stress_*_0.*.json')):fix(file)
