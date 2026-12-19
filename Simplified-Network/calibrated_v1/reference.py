"""Export only the author's pre-input event ticks needed by the early comparison."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
solo=HERE.parent/'bsb_validation/results/mechanism/solo'


def build(dest):
    arrays={}
    for arm,tag in [('control','center'),('no_gap','none')]:
        with np.load(solo/f'brain-go-{tag}-center-200-shared.npz') as z:
            v=z['author']
            assert v.shape==(70,8001)
            ix,t=np.where((v[:,:-1]<-20.)&(v[:,1:]>=-20.))
            arrays[arm]=np.column_stack((ix,t+1)).astype(np.int32)
    arrays['no_grc_gaba']=arrays['control']
    p=np.array(json.loads((solo/'pacemaker_neuron.json').read_text())['author']['times_ms'])
    ticks=np.rint(p*40).astype(np.int32)
    arrays['no_goc_inhibition']=np.array([(i,j) for i in range(70) for j in ticks if j<=8000],np.int32)
    arrays['pacemaker']=ticks
    if [len(arrays[k]) for k in ('control','no_gap','no_grc_gaba','no_goc_inhibition')]!=[89,93,89,280]:
        raise ValueError('Reference event counts')
    np.savez_compressed(dest,**arrays)


if __name__=='__main__':build(HERE/'target.npz')
