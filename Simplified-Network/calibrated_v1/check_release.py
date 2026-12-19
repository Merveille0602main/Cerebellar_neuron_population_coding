"""Run the deployed AA/PF types over the initializer draws and independent test trains."""
from pathlib import Path
import numpy as np
import model_v1 as model
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
import sparse_kinetics
from protocol import SEEDS,GOC,WARM,DT,STEPS,ids_for,direct_input
from streams import write_result

def run():
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    protocols=[t-WARM*STEPS for s in SEEDS for t in direct_input(s,ids_for(GOC)).values()]
    eligible=np.tile(np.isin(ids_for(GOC),model.SITES['eligible_ids']),len(SEEDS))
    control={'single':[0.],'pair10':[0.,10.],'triplet':[0,10,20],'irregular':[0,4,8,14,20,85,195]}
    for hz in [20,50,100,200,250,500]:
        control[str(hz)+'Hz']=np.arange(0.,200.,1000./hz)
    n=len(protocols)
    protocols.extend([np.rint(np.array(a)*STEPS).astype(int) for a in control.values()])
    drive=np.zeros((300*STEPS,len(protocols)),np.uint8)
    for i,y in enumerate(protocols):drive[y,i]=1
    kinds=[model.syn.GoCAMPAPF2020,model.CappedAMPAAA,model.CappedAMPAPF]
    synapses=[k((len(protocols),),temperature_celsius=32.) for k in kinds]
    for s in synapses:s.init_state()
    @bs.transform.jit
    def check(xs):
        def advance(carry,y):
            t,events=y
            lo,hi,pa,pe,q=carry
            stats=[]
            with bs.environ.context(t=t*u.ms,dt=DT*u.ms):
                for s in synapses:
                    v=-70.*u.mV
                    s.apply_events(events*u.uS,v)
                    s.pre_integral(v)
                    states=jnp.stack((s.C.value,s.O.value,s.D.value))
                    stats.append(jnp.stack((1.-s.z.value-s.y.value,s.u_state.value,
                        states.min(0),abs(states.sum(0)-1.),-s.current(v).to_decimal(u.pA))))
            x,w,a,b,i=jnp.stack(stats,axis=1)
            return (jnp.minimum(x,lo),jnp.maximum(w,hi),jnp.minimum(pa,a),jnp.maximum(pe,b),q+i*DT),None
        z=jnp.zeros((len(kinds),len(protocols)))
        return bs.transform.scan(advance,(z+1.,z,z+1.,z,z),(jnp.arange(len(xs))*DT,xs))[0]
    raw=np.stack(list(map(np.asarray,check(jnp.asarray(drive)))))
    if not np.isfinite(raw).all():raise FloatingPointError('Nonfinite release state')
    if raw[0,1:].min() < -1.e-12 or raw[1,1:].max()>1.+1.e-12:raise ValueError('Release bounds')
    if raw[2].min() < -1.e-10 or raw[3].max()>1.e-9:raise ValueError('Receptor mass')
    np.testing.assert_allclose(raw[4,:,n],raw[4,0,n],rtol=0.,atol=1.e-9)
    np.testing.assert_allclose(raw[:,1],raw[:,2],rtol=0.,atol=1.e-9)
    out=dict(step_ms=DT,draws=n,eligible_draws=int(eligible.sum()),merged_same_tick_events=int(sum(map(len,protocols))-drive.sum(dtype=int)))
    for i,k in enumerate(kinds):
        x,w,a,b,q=raw[:,i]
        failed=(x[:n]<-1.e-10)|(w[:n]>1.+1.e-10)
        rec=dict(violations=int(failed.sum()),eligible_violations=int(failed[eligible].sum()),lowest_available=x.min(),
                 max_utilization=w.max(),min_probability=a.min(),max_probability_error=b.max(),
                 mean_eligible_fC=q[:n][eligible].mean(),charge_fC=dict(zip(control,q[n:],strict=True)))
        out[k.__name__]=rec
        print(k.__name__,rec['violations'],rec['eligible_violations'],rec['max_utilization'],rec['mean_eligible_fC'])
    write_result(Path(__file__).parent/'results/release.json',out)

if __name__=='__main__':run()
