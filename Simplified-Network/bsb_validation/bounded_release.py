"""Opt-in release sensitivity checks. No changes to the primary full-v2 variant."""
from pathlib import Path
import json
import numpy as np
import network
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
from braincell.mech import register_synapse
from cerebellar_reproduction import paper_synapses as syn
from protocol import SEEDS,DT,STEPS,WARM,GOC,ids_for,direct_input
from streams import summary,write_result
import sparse_kinetics

FOLDER=Path(__file__).resolve().parent/'results/mechanism'


class BoundedFacilitation:
    def _facilitate(self,u_decay):
        return jnp.clip(super()._facilitate(u_decay),0.,1.)


class TMFacilitation:
    def _facilitate(self,u_decay):
        first=self.U*(1.-jnp.exp(-5.))
        return u_decay+first*(1.-u_decay)


@register_synapse("CappedAMPAPF")
class CappedAMPAPF(BoundedFacilitation,syn.GoCAMPAPF2020):pass


@register_synapse("CappedAMPAAA")
class CappedAMPAAA(BoundedFacilitation,syn.GoCAMPA_AA2020):pass


@register_synapse("TMAMPAPF")
class TMAMPAPF(TMFacilitation,syn.GoCAMPAPF2020):pass


@register_synapse("TMAMPAAA")
class TMAMPAAA(TMFacilitation,syn.GoCAMPA_AA2020):pass


def run():
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    ref=json.loads((FOLDER/'startup_assay.json').read_text())
    ids=ids_for(GOC)
    protocols=[t-WARM*STEPS for seed in SEEDS for t in direct_input(seed,ids).values()]
    n=len(protocols)
    pulses={**{'single':[0.],'pair10':[0.,10.],'burst':[0.,4.,8.,14.,20.]},
            **{f'train_{hz}Hz':list(np.arange(0,100,1000/hz)) for hz in (20,50,100,200,250)}}
    protocols.extend([np.rint(np.array(t)*STEPS).astype(int) for t in pulses.values()])
    event=np.zeros((300*STEPS,len(protocols)),np.uint8)
    for j,t in enumerate(protocols):event[t,j]=1
    models={'legacy':syn.GoCAMPAPF2020,'capped':CappedAMPAPF,'first_matched_TM':TMAMPAPF}
    synapses=[c((len(protocols),),temperature_celsius=32.) for c in models.values()]
    for s in synapses:s.init_state()
    @bs.transform.jit
    def clamp(pulses):
        def step(acc,inputs):
            time,ev=inputs
            charge,lo,hi,mass,prob,peak=acc
            with bs.environ.context(t=time*u.ms,dt=DT*u.ms):
                v=-70.*u.mV
                state=[]
                for s in synapses:
                    s.apply_events(ev*u.uS,v)
                    s.pre_integral(v)
                    p=jnp.stack([s.C.value,s.O.value,s.D.value])
                    state.append(jnp.stack([-s.current(v).to_decimal(u.pA),1.-s.y.value-s.z.value,s.u_state.value,
                                             abs(p.sum(0)-1.),p.min(0)]))
                i,x,z,b,c=jnp.stack(state,axis=1)
                return (charge+i*DT,jnp.minimum(lo,x),jnp.maximum(hi,z),jnp.maximum(mass,b),
                        jnp.minimum(prob,c),jnp.minimum(peak,i)),None
        empty=jnp.zeros((len(synapses),pulses.shape[1]),dtype=jnp.float64)
        return bs.transform.scan(step,(empty,empty+1.,empty,empty,empty+1.,empty),
                     (jnp.arange(pulses.shape[0],dtype=jnp.float64)*DT,pulses))[0]
    z=np.stack([np.asarray(a) for a in clamp(jnp.asarray(event))])
    if not np.isfinite(z).all():raise FloatingPointError('Invalid receptor state')
    if z[3].max()>1e-9 or z[4].min()<-1e-10:raise ValueError('Invalid receptor probabilities')
    assert z[1,1:].min()>-1.e-12 and z[2,1:].max()<=1.+1.e-12
    np.testing.assert_allclose(z[0,:,n],z[0,0,n],atol=1e-9,rtol=0)
    truth=np.ravel([ref['by_seed'][str(seed)]['charge_fC'] for seed in SEEDS])
    out={'step_ms':DT,'startup_cell_trials':n,'same_bins_collapsed':int(sum(map(len,protocols))-event.sum(dtype=int))}
    for i,name in enumerate(models):
        q,x,hi,mass,prob,peak=z[:,i]
        out[name]=dict(negative_count=int((x[:n]<-1e-10).sum()),over_count=int((hi[:n]>1.+1e-10).sum()),
              min_resource=x[:n].min(),max_u=hi[:n].max(),max_probability_error=mass.max(),min_probability=prob.min(),
              charge_fC=summary(q[:n]),relative_to_legacy_mean=float(q[:n].mean()/z[0,0,:n].mean()),
              examples={k:dict(zip(('charge_fC','min_resource','max_utilization','mass_error','min_probability','peak_pA'),
                                   z[:,i,n+j])) for j,k in enumerate(pulses)})
        print(name,out[name]['negative_count'],out[name]['charge_fC'],out[name]['relative_to_legacy_mean'],flush=True)
    out['legacy_relative_to_NMODL_charge_abs_error']=summary(abs(z[0,0,:n]/truth-1.))
    print(out['legacy_relative_to_NMODL_charge_abs_error'],flush=True)
    write_result(FOLDER/'release_bounds.json',out)


if __name__=='__main__':run()
