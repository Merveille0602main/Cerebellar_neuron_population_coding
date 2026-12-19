"""Independent BrainCell/NEURON fixed-voltage comparisons for both receptor sets."""
from pathlib import Path
import sys,json
import numpy as np
from protocol import SIM
sys.path[:0]=[str(SIM.parent/'vendor/braincell'),str(SIM.parent/'src')]
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
from cerebellar_reproduction import paper_synapses as syn
import dbbs_candidate as cand
from streams import write_result
HERE=Path(__file__).resolve().parent
CHECKS=SIM/'runs/bsb_checks'
CANDIDATES={'gl_gr_ampa':cand.DBBS2GrCAMPA,'gl_gr_nmda':cand.DBBS2GrCNMDA,
            'gl_go_ampa':syn.GoCAMPA_MF2020,'go_nmda':cand.DBBS2GoCNMDA,
            'aa_pf_ampa':syn.GoCAMPA_AA2020,'go_gr_gaba':syn.GrCGABA2020,
            'go_go_explicit':cand.DBBS2GoCGABA,'go_go_default_g':cand.DBBS2GoCGABADefault,
            'old_gr_ampa':syn.GrCAMPA2020,'old_gr_nmda':syn.GrCNMDA2020,
            'old_go_nmda':syn.GoCNMDA2020,'full_v2_go_go':syn.GoCGABAAlpha1}


def groups(s):
    if hasattr(s,'probabilities'):return [s.probabilities]
    if hasattr(s,'alpha1_states'):
        return [s.alpha1_states]+([s.alpha6_states] if hasattr(s,'alpha6_states') else [])
    if hasattr(s,'C0'):return [(s.C0,s.C1,s.C2,s.D,s.O)]
    return [(s.C,s.O,s.D)]


def curves(dt,protocols):
    times=np.arange(round(155./dt))*dt
    values=np.zeros((len(times),len(protocols)))
    for k,seq in enumerate(protocols.values()):
        for t in seq:
            values[round((t+5.)/dt),k]=1.
    models={k:cls((len(protocols),),temperature_celsius=32.) for k,cls in CANDIDATES.items()}
    for s in models.values():s.init_state()

    @bs.transform.jit
    def run(t,events):
        def step(time_ms,pulse):
            with bs.environ.context(t=time_ms*u.ms,dt=dt*u.ms):
                y={}
                for name,s in models.items():
                    voltage=(-40. if hasattr(s,'alpha1_states') else -70.)*u.mV
                    s.apply_events(pulse*u.uS,voltage)
                    s.pre_integral(voltage)
                    y[name]=-s.current(voltage).to_decimal(u.pA)
                    arrays=[jnp.stack([a.value for a in g]) for g in groups(s)]
                    y[name+'_audit']=jnp.stack([jnp.min(jnp.concatenate(arrays)),
                        jnp.max(jnp.stack([abs(a.sum(0)-1).max() for a in arrays])),
                        (1-s.y.value-s.z.value).min(),s.u_state.value.max()])
                return y
        return bs.transform.for_loop(step,t,events)
    return {k:np.asarray(x) for k,x in run(jnp.array(times),jnp.array(values)).items()}


def compare(dt,source):
    protocols=source['protocols_ms']
    nrn=source['clamp'][str(dt)]
    data=curves(dt,protocols)
    out={}
    np.savez_compressed(CHECKS/f'braincell_{dt}.npz',**data)
    for k in CANDIDATES:
        audit=data[k+'_audit']
        block=data[k]
        if not np.isfinite(block).all() or not np.isfinite(audit).all():
            raise FloatingPointError(k)
        if audit[:,0].min()<-1e-9 or audit[:,1].max()>1e-8:
            raise ValueError('Receptor state failure '+k)
        y=dict(min_probability=float(audit[:,0].min()),max_mass_error=float(audit[:,1].max()),
               min_release_resource=float(audit[:,2].min()),max_utilization=float(audit[:,3].max()))
        for i,name in enumerate(protocols):
            x=block[round(5./dt):round(105./dt),i]
            peak=np.argmax(abs(x))
            item=dict(peak_pA=float(x[peak]),peak_state_ms=float((peak+1)*dt),charge_fC=float(x.sum()*dt))
            if k in nrn:
                ref=nrn[k][name]
                for field in ('peak_pA','charge_fC'):
                    item[field+'_rel_abs_error']=abs(item[field]/ref[field]-1.)
                item['peak_delay_minus_NEURON_ms']=item['peak_state_ms']-ref['peak_ms']
            y[name]=item
        out[k]=y
        a=y['single']
        print(dt,k,round(a['peak_pA'],4),round(a['charge_fC'],4),round(y['min_release_resource'],5),flush=True)
    return out


if __name__=='__main__':
    bs.environ.set(precision=64)
    ref=json.loads((HERE/'neuron_clamp.json').read_text())
    answer={str(dt):compare(dt,ref) for dt in (.025,.0125)}
    write_result(HERE/'braincell_clamp.json',answer)
