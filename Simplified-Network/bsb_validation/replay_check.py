"""Audit a split GrC replay against a continuous calculation at one time."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import json
import numpy as np
from streams import write_result

HERE=Path(__file__).resolve().parent


def state_log(path):
    with ZipFile(path/'recent.zip') as fp:
        meta=json.loads(fp.read('index.json'))
        if meta['schema']!=1:raise ValueError('Unknown format')
        for i,(label,digest,repeated) in enumerate(meta['members']):
            if sha256(fp.read(str(i))).hexdigest()!=digest:raise ValueError('State hash mismatch')
            if label not in meta['layout']:raise ValueError('Missing layout')
        if set(fp.namelist())!=set(['index.json',*map(str,range(len(meta['members'])))]):
            raise ValueError('Unexpected fields')
    run=meta['progress']
    for ms,expected in run['voltage'].items():
        obs=path/(str(int(ms))+'.npy')
        if sha256(obs.read_bytes()).hexdigest()!=expected:raise ValueError('Voltage hash mismatch')
        x=np.load(obs,allow_pickle=False)
        if x.shape!=(4000,4,15) or not np.isfinite(x).all():raise ValueError('Invalid record')
    return meta


def check(resumed,fresh,arm,step):
    if resumed.resolve()==fresh.resolve():raise ValueError('Need distinct runs')
    a,b=[state_log(p/('states_'+arm)) for p in [resumed,fresh]]
    for f in ['identity','layout','members']:
        if a[f]!=b[f]:raise ValueError('Mismatch in '+f)
    for s in [a,b]:
        if s['progress']['through_ms']!=step:raise ValueError('Comparison time changed')
    if a['progress']['voltage']!=b['progress']['voltage']:raise ValueError('Different traces')
    if set(a['progress']['voltage'])!={str(t) for t in range(0,step,100) if t<200 or t>=4900}:
        raise ValueError('Missing traces')
    return dict(through_ms=step,arm=arm,state_arrays=len(a['members']),all_states_equal=True,
                recorded_blocks=sorted(map(int,a['progress']['voltage'])),all_saved_voltages_equal=True,
                identity=a['identity'],state_sha256=sha256(json.dumps(a['members']).encode()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('resumed',type=Path)
    p.add_argument('fresh',type=Path)
    p.add_argument('--arm',choices=['tonic_on','tonic_off'],default='tonic_on')
    p.add_argument('--step',type=int,default=300)
    p.add_argument('--out',type=Path,default=HERE/'results/mechanism/grc_replay_resume.json')
    a=p.parse_args()
    result=check(a.resumed,a.fresh,a.arm,a.step)
    write_result(a.out,result)
    print('states and voltages match',result['state_arrays'],result['through_ms'])
