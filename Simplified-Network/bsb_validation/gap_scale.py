"""Test the published 'x2.5' file against one explicit effective coupling hypothesis.

The same 1,041 contact endpoints are used with 2.5 times their conductance.
No additional contacts, altered positions or fitted strengths are inferred.
The 70 first discharges are the comparison, not an optimization objective.
"""
from pathlib import Path
import argparse,time
import numpy as np
import neuron
from neuron import h
from go_recurrent import inhibition,couple,cell,DT
from streams import write_result


def run(root,out,params):
    start=time.monotonic()
    with np.load(root/'go_contact.npz') as d:chem=dict(d)
    with np.load(root/'go_gap.npz') as d:physical=dict(d)
    pc=h.ParallelContext()
    cells=[cell(root) for _ in range(70)]
    assert len(list(h.allsec()))==70*227
    receptors=inhibition(cells,chem)
    gaps,sources=couple(pc,cells,physical,'center')
    for g,src in gaps:g.g=2500.
    print('cells',len(cells),'groups',len(receptors),'gap endpoints',len(gaps),'sources',sources,flush=True)
    soma=[h.Vector().record(m.soma[0](.5)._ref_v) for m in cells]
    pc.set_maxstep(1.)
    h.finitialize(-65.)
    for ms in range(1,36):
        for _ in range(40):h.fadvance()
        if ms in (1,20,28,30,35):
            if any(g.g!=2500. or abs(g.vgap-src.v)>1.e-8 for g,src in gaps):raise RuntimeError('Voltage transfer')
            print(ms,'ms elapsed',round(time.monotonic()-start,2),flush=True)
    v=np.array([np.array(a).copy() for a in soma])
    spikes=(v[:,:-1]<-20.)&(v[:,1:]>=-20.)
    assert spikes.any(1).all() and np.isfinite(v).all()
    first=np.argmax(spikes,axis=1)+1
    with np.load(params/'gap_first.npz') as d:
        standard=d['oscillations_4Hz']
        enhanced=d['results_gapx2.5_go']
    def metric(a,b):
        return dict(exact_ticks=(a==b).sum(),mae_ms=abs(a-b).mean()*DT,max_ms=abs(a-b).max()*DT,
                    signed_diff_ms=(a-b).mean()*DT,r=float(np.corrcoef(a,b)[0,1]))
    result=dict(neuron=neuron.__version__,n=70,physical_contacts=1041,chemical_contacts=181476,conductance_pS=2500.,
                duration_ms=35,dt_ms=DT,place='center',applied_to_all=True,model_first_ticks=first,
                reference_first_ticks=enhanced,model_vs_enhanced=metric(first,enhanced),
                model_vs_standard=metric(first,standard),standard_vs_enhanced=metric(standard,enhanced),
                elapsed_s=time.monotonic()-start)
    path=params/'gap_first_voltage.npz'
    if path.is_file():
        with np.load(path) as d:
            errs=[]
            for i in [0,14,28,42,56,69]:
                k='results_gapx2.5_go_'+str(i)
                if k in d:errs.append(v[i]-d[k])
        if errs:
            result['voltage_n']=len(errs)
            result['mae_20_mV']=float(abs(np.array(errs)[:,1:801]).mean())
            result['mae_35_mV']=float(abs(np.array(errs)[:,1:]).mean())
    print(result['model_vs_enhanced'],flush=True)
    write_result(out.with_suffix('.json'),result)
    np.savez_compressed(out.with_suffix('.npz'),model=v)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--params',type=Path,default=Path(__file__).resolve().parent/'results/archive')
    a=p.parse_args()
    run(a.root,a.out,a.params)
