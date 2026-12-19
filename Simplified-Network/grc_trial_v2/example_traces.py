"""Retain selected unrounded waveforms for independent error inspection."""
from pathlib import Path
import argparse
from compare import np,json
from summarize import MODELS


def run(work,out):
    wanted={'dev':['step10','rest','burst2_gaba+0'],'challenge':['long9'],
            'archive':['arc02_4075','arc09_3851']}
    probes=['soma','aa63','pf10','pf250','ca0','ca1','ca2','ca3']
    arrays=dict(columns=np.array(probes),models=np.array(('ref',*MODELS)))
    for bank,names in wanted.items():
        for dt in (.025,.0125):
            for m in ('ref',*MODELS):
                stem=f'{bank}_{dt}_{m}'
                meta=json.loads((work/(stem+'.json')).read_text())
                ix=[meta['labels'].index(s) for s in probes]
                v=np.load(work/(stem+'.npy'),mmap_mode='r')
                for name in names:
                    i,=[k for k,c in enumerate(meta['cases']) if c['name']==name]
                    arrays[stem+'_'+name]=np.ascontiguousarray(v[:,i,ix])
    np.savez_compressed(out,**arrays)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.work,a.out)
