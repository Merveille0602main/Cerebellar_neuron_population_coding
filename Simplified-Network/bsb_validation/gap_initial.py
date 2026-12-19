"""Explain a between-archive discrepancy with an explicit initialization test."""
from pathlib import Path
import argparse
import numpy as np
from neuron import h
import neuron
from historical_goc import DT,channels
from go_volley import cell,remove,PILOT
from nav_reset import NAMES
from streams import write_result
HERE=Path(__file__).resolve().parent


def trial(root,initial):
    m=cell(root)
    soma=m.soma[0](.5)
    v=h.Vector().record(soma._ref_v)
    h.finitialize(-65.)
    if initial is not None:
        assert len(initial)==13 and abs(initial.sum()-1)<1.e-12
        count=0
        suffix=channels()['Nav1_6']
        for s in m.all:
            for seg in s:
                if hasattr(seg,suffix):
                    mod=getattr(seg,suffix)
                    for k,x in zip(NAMES,initial):setattr(mod,k,float(x))
                    count+=1
        assert count==317
        h.fcurrent()
    for _ in range(1400):h.fadvance()
    r=np.asarray(v).copy()
    remove(m)
    return r


def run(root,out):
    with np.load(out/'nav_reset.npz') as z:steady=z['steady'][0]
    with np.load(root/'go_gap.npz') as z:a=z['no_gap'][PILOT,:1401]
    with np.load(out.parent.parent/'archive/gap_first_voltage.npz') as z:
        b=np.array([z['results_gap_knockout_go_'+str(i)] for i in PILOT])
    assert np.max(np.ptp(a[:,:1162],axis=0))==0 and np.max(np.ptp(b[:,:1038],axis=0))==0
    v={'oscillation_disabled':a[0],'fig4_disabled':b[0],'nav_original':trial(root,None),
       'nav_steady':trial(root,steady)}
    r=dict(neuron=neuron.__version__,dt_ms=DT,temperature_C=32.,voltage_ids=PILOT,nav_steady=steady,
           first_ms={},errors={})
    for k,y in v.items():
        r['first_ms'][k]=(np.flatnonzero((y[:-1]<-20.)&(y[1:]>=-20.))[0]+1)*DT
    for model in ['nav_original','nav_steady']:
        for target in ['oscillation_disabled','fig4_disabled']:
            stop=round(r['first_ms'][target]/DT)
            diff=abs(v[model]-v[target])
            r['errors'][model+'_vs_'+target]=dict(first20_mae_mV=diff[1:801].mean(),
                first20_max_mV=diff[1:801].max(),mae_to_author_crossing_mV=diff[1:stop+1].mean())
    print(r['first_ms'],r['errors'],flush=True)
    write_result(out/'gap_initial.json',r)
    np.savez_compressed(out/'gap_initial.npz',**v)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results/mechanism/solo')
    a=p.parse_args()
    run(a.root,a.out)
