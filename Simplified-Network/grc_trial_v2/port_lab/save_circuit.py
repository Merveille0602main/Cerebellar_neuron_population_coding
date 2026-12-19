"""Small lossless event archive for auditing counts without a GPU or raw voltages."""
from pathlib import Path
import argparse
import numpy as np
import json
from score_circuit import filehash,hits

ROUTES=('ascending_axon_to_golgi','parallel_fiber_to_golgi','terminal','payload')
IDENTITY=('grc','core','out','site_index','site_go','site_cv','site_branch','edge','dt','ms')


def main(a):
    data={}
    for key in ['control','exact','quad']:
        path=a.control if key=='control' else a.work/(key+'.npz')
        meta=json.loads((a.out/(('exact' if key=='control' else key)+'_run.json')).read_text())
        assert filehash(path)==meta['control_sha256' if key=='control' else 'candidate_sha256']
        with np.load(path,allow_pickle=False) as doc:
            for k in IDENTITY:
                if key=='control':data[k]=doc[k]
                else:np.testing.assert_array_equal(data[k],doc[k])
            for name in ROUTES:
                x=doc[name]
                assert x.dtype==np.uint8 and np.all(x<=1)
                data[key+'_'+name]=x
            for name in ('soma','golgi'):
                v=doc[name]
                assert np.isfinite(v).all()
                for level in (-20,0):data[f'{key}_{name}_{level}']=hits(v,level).astype(np.uint8)
    f=a.out/'spikes.npz'
    np.savez_compressed(f,**data)
    with np.load(f,allow_pickle=False) as replay:
        assert set(data)==set(replay.files)
        for k,v in data.items():np.testing.assert_array_equal(v,replay[k])
    (a.out/'spikes.json').write_text(json.dumps(dict(
        sha256=filehash(f),scope='One row per transition, zero-based step index. Event flag at the end of the '
            'step for crossings and the start of the step for receptor delivery. Columns follow the paired run. '
            'Negative 20 and 0 mV soma thresholds stored separately. No continuous voltage inference.',
        shape={k:x.shape for k,x in data.items()}),indent=2)+'\n')
    print(f,f.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('work','control','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
