"""Eligibility and receptor-state checks for the 70 startup sites and 10 input seeds.

This is an isolated NEURON voltage clamp, not a network rate estimate.
"""
import json
from pathlib import Path
import numpy as np
import neuron
from neuron import h
from protocol import GOC,SEEDS,STEPS,DT,WARM,ids_for,direct_input
from reference_clamp import PARAM
from streams import write_result,summary
HERE=Path(__file__).resolve().parent


def run():
    h.load_file('stdrun.hoc')
    h.cvode_active(0)
    name,params=PARAM['aa_pf_ampa']
    sites=json.loads((HERE/'initial_sites.json').read_text())
    ids=ids_for(GOC)
    if not np.array_equal(ids,sites['ids']):raise ValueError('ID order')
    apical=np.isin(ids,sites['eligible_ids'])
    section=h.Section(name='pf_initial')
    section.diam=20.
    section.L=20.
    clamp=h.SEClamp(section(.5))
    clamp.amp1=-70.
    clamp.dur1=400.
    clamp.rs=1.e-6
    h.dt=DT
    h.celsius=32.
    h.secondorder=0
    cells=[]
    conns=[]
    for _ in ids:
        syn=getattr(h,'glia__dbbs_mod_collection__'+name)(section(.5))
        for k,v in params.items():setattr(syn,k,v)
        cells.append(syn)
        nc=h.NetCon(None,syn)
        nc.weight[0]=1.
        nc.delay=0.
        conns.append(nc)
    traces={k:[h.Vector().record(getattr(syn,'_ref_'+k)) for syn in cells]
            for k in ('ic','u_read','y_read','z_read')}
    v=h.Vector().record(section(.5)._ref_v)
    results={'neuron':neuron.__version__,'dt':DT,'hold_mV':-70,'n_eligible':int(apical.sum()),
             'input_ids':ids,'eligible':apical,'seeds':SEEDS,'by_seed':{}}
    times=[]
    for seed in SEEDS:
        trains=direct_input(seed,ids,WARM)
        h.finitialize(-70.)
        for i,t in enumerate(trains.values()):
            for tick in t:conns[i].event(5.+float(tick)/STEPS-WARM)
        for _ in range(round(305./DT)):h.fadvance()
        error=float(np.max(np.abs(np.asarray(v)+70.)))
        if error>.001:raise ValueError('Clamp error')
        arrays={k:np.stack([np.asarray(a) for a in vs]) for k,vs in traces.items()}
        if any(not np.isfinite(x).all() for x in arrays.values()):raise ValueError('Nonfinite receptor')
        resource=1.-arrays['y_read']-arrays['z_read']
        utilized=arrays['u_read']
        current=arrays['ic'][:,round(5/DT):-1]*1000
        count=np.array([len(t) for t in trains.values()])
        q=current.sum(1)*DT
        ok={}
        for policy,choose in [('all',np.ones(len(ids),bool)),('apical',apical)]:
            c=count[choose]
            r=resource[choose]
            ut=utilized[choose]
            ok[policy]=dict(events=int(c.sum()),n=int(choose.sum()),mean_per_GoC_charge_fC=float(q[choose].sum()/len(ids)),
                  total_charge_fC=float(q[choose].sum()),min_resource=float(np.min(r)),max_u=float(np.max(ut)),
                  n_negative_resources=int(np.sum(np.min(r,axis=1)<-1.e-10)),n_u_above_one=int(np.sum(ut.max(axis=1)>1.+1.e-10)),
                  max_abs_pA_before_background=float(np.abs(current[choose,-1]).max()))
        results['by_seed'][seed]=dict(**ok,holding_error_mV=error,counts=count,charge_fC=q)
        times.append(current.mean(0))
        print(seed,ok['all']['events'],ok['apical']['events'],ok['all']['n_negative_resources'],ok['apical']['n_negative_resources'],flush=True)
    for key in ('all','apical'):
        rows=[i[key] for i in results['by_seed'].values()]
        results[key]=dict(total_events=sum(x['events'] for x in rows),cell_trials=sum(x['n'] for x in rows),
              min_resource=min(x['min_resource'] for x in rows),max_u=max(x['max_u'] for x in rows),
              n_negative_resources=sum(x['n_negative_resources'] for x in rows),
              n_u_above_one=sum(x['n_u_above_one'] for x in rows),
              charge_fC_per_all_70=summary([x['mean_per_GoC_charge_fC'] for x in rows]),
              max_abs_pA_before_background=max(x['max_abs_pA_before_background'] for x in rows))
        print(key,results[key],flush=True)
    write_result(HERE/'results/mechanism/startup_assay.json',results)


if __name__=='__main__':run()
