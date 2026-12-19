"""Matched merged/split receptor histories for a single driven glomerular contact."""
from pathlib import Path
import numpy as np
import neuron
from neuron import h
from protocol import SEEDS,STEPS,DT,STIM,BG,BURST_MS,BURST_IDS,plan
from reference_clamp import PARAM
from streams import summary,write_result


def cases():
    data={}
    for s in SEEDS:
        bg=plan(s,False)
        for i in BURST_IDS:
            t=bg[i]/STEPS-STIM
            data[f'{s}/{i}']=t[(t>=-500)&(t<40)].tolist()
    for lead in (4,10,20,50):
        data[f'stress/{lead}']=[-float(lead)]
    data['none']=[]
    return data


def run(name,step,trials):
    kind,attrs=PARAM[name]
    hold=-70.
    section=h.Section(name='one_contact')
    section.L=20.
    section.diam=20.
    stim=h.SEClamp(section(.5))
    stim.dur1=600.
    stim.amp1=hold
    stim.rs=1.e-6
    events=np.asarray(BURST_MS)-STIM
    schedules={'burst':list(events)}
    for k,bg in trials.items():
        schedules[k+'/background']=bg
        schedules[k+'/merged']=sorted(list(events)+bg)
    conns={}
    recv={}
    traces={}
    for label in schedules:
        syn=getattr(h,'glia__dbbs_mod_collection__'+kind)(section(.5))
        for key,x in attrs.items():
            setattr(syn,key,x)
        recv[label]=syn
        nc=h.NetCon(None,syn)
        nc.delay=0.
        nc.weight[0]=1.
        conns[label]=nc
        traces[label]=h.Vector().record(syn._ref_ic)
    h.dt=step
    h.celsius=32.
    h.secondorder=0
    v=h.Vector().record(section(.5)._ref_v)
    h.finitialize(hold)
    for label,spikes in schedules.items():
        for t in spikes:conns[label].event(float(t+505))
    for _ in range(round(545/step)):h.fadvance()
    error=np.max(np.abs(np.asarray(v)-hold))
    if error>.001: raise ValueError(f'Insufficient clamp {error}')
    t=slice(round(505/step),round(545/step))
    result={}
    for label in trials:
        a=np.array(traces[label+'/merged'])[t]*1000
        b=(np.array(traces[label+'/background'])[t]+np.array(traces['burst'])[t])*1000
        if not np.isfinite(a+b).all():raise ValueError('Invalid trace')
        result[label]=dict(merged_charge_fC=float(a.sum()*step),split_charge_fC=float(b.sum()*step),
            merged_peak_pA=float(a.min()),split_peak_pA=float(b.min()),
            charge_change_pct=float(100*(b.sum()/a.sum()-1.)),peak_change_pct=float(100*(b.min()/a.min()-1.)))
    if abs(result['none']['charge_change_pct'])>1.e-8:raise ValueError('Mismatch without background')
    real=np.array([v['charge_change_pct'] for k,v in result.items() if k[0].isdigit()])
    return dict(trials=result,stimulated_MF_charge_change_pct=summary(real),
                range_pct=[float(real.min()),float(real.max())],hold_error_mV=float(error))


if __name__=='__main__':
    h.load_file('stdrun.hoc')
    h.cvode_active(0)
    trials=cases()
    report=dict(neuron=neuron.__version__,background_relative_ms=trials,hold_mV=-70,temperature_C=32,steps={})
    for dt in (DT,DT/2):
        report['steps'][dt]={}
        for k in ('gl_gr_ampa','gl_gr_nmda','gl_go_ampa','go_nmda'):
            r=run(k,dt,trials)
            print(dt,k,r['stimulated_MF_charge_change_pct'],r['range_pct'],
                  '4ms',r['trials']['stress/4']['charge_change_pct'],flush=True)
            report['steps'][dt][k]=r
    folder=Path(__file__).resolve().parent/'results/mechanism'
    write_result(folder/'mf_split_clamp.json',report)
