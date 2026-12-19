"""Check the isolated baseline against full-v2 in a complete unstimulated prefix."""
from pathlib import Path
import argparse,json
import numpy as np
from protocol import DT,GOC,GRC,STEPS
from streams import write_result,read_model

HERE=Path(__file__).resolve().parent
DST=HERE/'results/mechanism/solo'


def prefix(root,stop):
    if stop%100 or not 300<=stop<=5200:raise ValueError('Invalid prefix')
    job=root/'no_goc_inhibition'
    meta=json.loads((job/'summary.json').read_text())
    if meta['sessions']['warm']['done_ms']<stop:raise ValueError('Short warm-up')
    if meta['model']['gap'] or meta['model']['muted']!=['golgi_to_golgi']:raise ValueError('Invalid ablation')
    source=read_model(job/'quiet')
    if len(source[GRC].ms):raise ValueError('GrC spike')
    trains=[list(np.rint(a/DT).astype(int)) for a in source[GOC].tracks()]
    for start in range(200,stop,100):
        with np.load(job/'warm'/f'block_{start:05d}.npz') as z:
            assert int(z['a'])==start and int(z['b'])==start+100
            if np.any(z['gr_mask']&2):raise ValueError('Granule input would invalidate pacemaker assay')
            ix=z['go_ix']
            keep=z['go_mask']&2>0
            for i,row in enumerate(trains):row.extend(z['go_at'][(ix==i)&keep])
    if any(row!=trains[0] for row in trains):raise ValueError('Nonidentical GoC histories')
    return np.array(trains[0])


def run(root,stop,out):
    observed=prefix(root,stop)
    candidate=DST/'pacemaker_baseline.json'
    archive=json.loads((DST/'pacemaker_neuron.json').read_text())['author']
    reference=np.asarray(archive['times_ms'])
    reference=reference[reference<=stop]
    data=dict(start_ms=0,stop_ms=stop,arm='no_goc_inhibition',n=70,
              full_v2_ms=observed*DT,author_ms=reference,all_id_times_identical=True,
              full_v2_events=int(len(observed)*70),author_events=int(len(reference)*70))
    if candidate.exists():
        y=np.rint(np.asarray(json.loads(candidate.read_text())['model']['times_ms'])/DT).astype(int)
        data['isolated_baseline_equal']=bool(np.array_equal(y[y<=stop*STEPS],observed))
    print(data)
    write_result(out,data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--stop',type=int,default=800)
    p.add_argument('--out',type=Path,default=DST/'pacemaker_prefix.json')
    args=p.parse_args()
    run(args.root,args.stop,args.out)
