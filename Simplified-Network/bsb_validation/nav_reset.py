"""Evaluate GoC Nav1.6 reset and first backward Euler step against released NMODL."""
from pathlib import Path
import argparse
import numpy as np
from protocol import DT,STEPS
from streams import write_result

NAMES='C1 C2 C3 C4 C5 O B I1 I2 I3 I4 I5 I6'.split()
TICKS=30*STEPS
FOLDER=Path(__file__).resolve().parent/'results/mechanism/solo'


def reference(path):
    from neuron import h
    import neuron
    h.dt=DT
    h.celsius=32.
    h.secondorder=0
    s=h.Section()
    s.L=10.
    s.diam=10.
    suffix='glia__dbbs_mod_collection__Nav1_6__0'
    s.insert(suffix)
    mod=getattr(s(.5),suffix)
    mod.gbar=.14927733727426
    s.ena=60.
    clamp=h.SEClamp(s(.5))
    clamp.dur1=15.
    clamp.dur2=3.
    clamp.dur3=12.1
    clamp.amp1=-65.
    clamp.amp2=0.
    clamp.amp3=-75.
    clamp.rs=1.e-5
    h.finitialize(-65.)
    data=[]
    for i in range(TICKS+1):
        data.append([s(.5).v,*[getattr(mod,k) for k in NAMES]])
        if i!=TICKS:h.fadvance()
    data=np.asarray(data)
    np.savez_compressed(path,version=neuron.__version__,v=data[:,0],states=data[:,1:],labels=NAMES)
    print(neuron.__version__,np.sum(data[:2,1:],1),data[1,6],flush=True)


def measure(path,folder):
    import network,sparse_kinetics
    from network import u
    import brainstate as bs
    import jax.numpy as jnp
    import jax
    from braincell.channel import Nav1p6_MA2020_GoC as Channel
    bs.environ.set(precision=64)
    with np.load(path) as z:
        v,ref=z['v'],z['states']
        assert z['labels'].tolist()==NAMES
        version=z['version'].item()
    records={'V':v,'reference':ref}
    results=dict(neuron=version,dt_ms=DT,initial_reference_mass=float(ref[0].sum()),labels=NAMES,tests={})
    # Observe the real clamp voltage at the end of each cable step.
    for name,reset,clip in [('steady',True,True),('I6_clipped',False,True),('I6_linear',False,False)]:
        original=(Channel.reset_to_steady_state,Channel.clip_states)
        try:
            Channel.reset_to_steady_state=reset
            Channel.clip_states=clip
            ch=Channel((1,),temp=u.celsius2kelvin(32.))
            v0=jnp.array([-65.])*u.mV
            ch.init_state(v0,None)
            ch.reset_state(v0,None)
            if ch._dependent_state_name()!='I6':raise ValueError('Not the same scheme')
            def get():
                q=ch._kinetic_state_values()
                return jnp.stack([q[k][0] for k in NAMES])
            first=get()
            @bs.transform.jit
            def replay(voltage):
                with bs.environ.context(dt=DT*u.ms):
                    def step(x):
                        sparse_kinetics.integrate_channel(ch,x*u.mV,None)
                        return get()
                    return bs.transform.for_loop(step,voltage)
            x=np.vstack([np.asarray(first),np.asarray(jax.block_until_ready(replay(jnp.asarray(v[1:,None]))))])
            delta=abs(x[1:]-ref[1:])
            if not np.all(np.isfinite(delta)):raise FloatingPointError(name)
            results['tests'][name]=dict(first_step_max_abs=float(delta[0].max()),
                      max_abs=float(delta.max()),open_max_abs=float(delta[:,5].max()),
                      open_rms=float(np.sqrt(np.mean(delta[:,5]**2))),initial_open=float(x[0,5]),
                      first_open=float(x[1,5]),reference_first_open=float(ref[1,5]),min_state=float(x.min()),
                      max_mass_error=float(abs(x.sum(1)-1.).max()))
            records[name]=x
            print(name,results['tests'][name],flush=True)
        finally:Channel.reset_to_steady_state,Channel.clip_states=original
    folder.mkdir(exist_ok=True,parents=True)
    write_result(folder/'nav_reset.json',results)
    np.savez_compressed(folder/'nav_reset.npz',**records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['reference','measure'])
    p.add_argument('path',type=Path)
    p.add_argument('--out',type=Path,default=FOLDER)
    a=p.parse_args()
    if a.task=='reference':reference(a.path)
    else:measure(a.path,a.out)
