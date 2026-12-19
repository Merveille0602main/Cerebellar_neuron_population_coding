"""Cover the other nine anatomical endpoints, with a repeated PF13 control.

Use the same dev data, voltage basis and penalty as the original quadratic.
Only the retained active PF work items are advanced. For PF13 use the exact
frozen coefficients from the earlier run. This overlap guards the indexed code.
"""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json,argparse,gc
import rates
import variants
from packed import digest
from compact import Compact
from free_run import configure

EXTRA=[1,2,4,5,7,8,10,11,12]
BOTH=EXTRA+[13]


def get_laws(a,dt):
    f=a.out/f'extra_fit_{dt}.json'
    original=json.loads((a.frozen if dt==.025 else a.origin/'dev_quad_0.0125_fit.json').read_text())
    with patch.object(variants,'K',EXTRA),patch.object(variants,'CASES',['quad']):
        variants.run(SimpleNamespace(dt=dt,ports=a.raw,out=f))
    fit=json.loads(f.read_text())
    for field in ('dt','tau','train_sha256','input_sha256'):assert fit[field]==original[field]
    frozen=[r for r in original['variants'] if r['name']=='quad_13']
    assert len(frozen)==1
    fit['variants'].extend(frozen)
    assert [v['keep'] for v in fit['variants']]==BOTH
    f.write_text(json.dumps(fit,allow_nan=False)+'\n')
    return fit,digest(f)


def main(a):
    a.out.mkdir(exist_ok=True,parents=True)
    a.law='quad'
    a.endpoints=BOTH
    a.banks=['dev','challenge','archive']
    configure()
    with patch.object(rates,'Forward',Compact),patch.object(rates,'get_laws',get_laws):
        for dt in a.dt:
            rates.run(a,dt)
            f=a.out/f'quad_{dt}.json'
            d=json.loads(f.read_text())
            d['coefficients']='Dev only at each time step, voltage-only quadratic. PF13 reuses frozen coefficients for the overlap test.'
            d['scripts'].update({k:digest(Path(__file__).with_name(k)) for k in ('compact.py','compact.cu','expanded_rates.py')})
            f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
            gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','out','origin','raw','frozen'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    main(p.parse_args())
