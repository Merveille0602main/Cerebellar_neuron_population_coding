"""Verify the first 200 ms when a cluster slot ends before the initializer."""
import argparse, json
from pathlib import Path
import numpy as np
from compare_full import check_snapshots,compare


def quiet(a,b):
    ref,other=[json.loads((root/'summary.json').read_text()) for root in (a,b)]
    for key in ('device','arm','dt_ms','bits','solver','chunk_ms','braincell','jax','event_bits_mV'):
        if ref[key]!=other[key]:raise ValueError('Different run setting '+key)
    for k,v in ref['hashes'].items():
        if v!=other['hashes'][k]:raise ValueError('Source or network identity mismatch '+k)
    for k,v in ref['model'].items():
        if v!=other['model'][k]:raise ValueError('Different circuit '+k)
    with np.load(a/'members.npz') as x,np.load(b/'members.npz') as y:
        for key in x.files:np.testing.assert_array_equal(x[key],y[key])
    result={'label':'unstimulated initialization','end_ms':200,
            'candidate_version':other['hashes'],'version':ref['hashes'],
            'device':ref['device'],'jobs':[x['job'] for x in (ref,other)],
            'at_200ms':check_snapshots(a,b),'all_events_exact':True,'blocks':{}}
    for ms in (0,100):
        path=f'quiet/block_{ms:05d}.npz'
        d={}
        with np.load(a/path) as x,np.load(b/path) as y:
            for key in x.files:
                if key.endswith('_mV'):d[key]=compare(x[key],y[key])
                else:
                    if not np.array_equal(x[key],y[key]):result['all_events_exact']=False
                    if key.endswith('_mask'):
                        d[key]=[int(np.sum(z[key]&2>0)) for z in (x,y)]
        result['blocks'][str(ms)]=d
    timings=[s['sessions']['quiet']['times_s'][1] for s in (ref,other)]
    result['second_100ms_s']=timings
    result['speed_ratio']=timings[0]/timings[1]
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=quiet(args.reference,args.candidate)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result['all_events_exact'],result['second_100ms_s'],
          max(x['max_abs'] for x in result['at_200ms'].values()))
