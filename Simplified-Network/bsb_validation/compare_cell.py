"""Compare accelerated and native current clamp including every GrC CV."""
from pathlib import Path
import argparse, json, sys
import numpy as np
R=Path(__file__).resolve().parents[2]
S=R/'Simplified-Network'
sys.path[:0]=[str(R/'vendor/braincell'),str(R/'src'),str(S/'assets/braincell')]
import braincell as bc
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
from braincell.filter import at
from cerebellar_reproduction.paper_granule_cell import PaperGranuleCell
import record, sparse_kinetics

def run(fast,bits,ms,extended=False):
    if fast:
        sparse_kinetics.install(extended=extended)
        if extended:
            import low_memory
            low_memory.install()
    bs.environ.set(precision=bits)
    net=bc.Network()
    c=PaperGranuleCell(temperature_celsius=32.,v_init_mV=-65.,pop_size=(1,),name=record.GRC,fold_pf=True).build().cell
    c.place(at("soma",.5),bc.mech.CurrentClamp(delay=2.*u.ms,durations=6.*u.ms,amplitudes=.05*u.nA))
    net.add_population(record.GRC,c)
    dt=.025
    size=200
    if fast:
        scan=record.recording(net,dt,size,np.array([0]))
        raw=[]
        ca=[]
        for first in range(0,ms*40,size):
            conc, ((code,v,bad),)=scan(jnp.int32(first))
            v=np.asarray(v)
            if np.any(bad):
                raise ValueError("Nonfinite voltage")
            if first==0:
                restore, count = record.checkpoint(net,scan,size)
                test=scan(jnp.int32(size))
                restore()
                again=scan(jnp.int32(size))
                for a,b in zip((*test[1][0],test[0]),(*again[1][0],again[0])):
                    np.testing.assert_array_equal(a,b)
                restore()
                print('Replay OK',count,flush=True)
            raw.append(v)
            ca.append(np.asarray(conc))
        y=np.concatenate(raw).ravel()
    else:
        c.soma.record('soma',bc.observe.state('v'))
        r=net.run(dt=dt*u.ms,duration=ms*u.ms)
        v=np.asarray(r.samples[record.GRC]['soma'].values.to_decimal(u.mV)).ravel()
        y=np.r_[v[1:],np.asarray(c.V.value.to_decimal(u.mV))[0,0]]
    cv=np.asarray(c.V.value.to_decimal(u.mV))
    ci=np.asarray(dict(c._family_ion_nodes())[('ion_channels','ca')].Ci.value.to_decimal(u.mM))
    return {'soma_mV':y,'all_final_mV':cv,'all_final_Ca_mM':ci}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bits',type=int,default=64)
    p.add_argument('--ms',type=int,default=25)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['fast','native','extended'],required=True)
    a=p.parse_args()
    x=run(a.mode!='native',a.bits,a.ms,extended=a.mode=='extended')
    print(a.mode,[(k,(float(v.min()),float(v.max()))) for k,v in x.items()])
    a.output.parent.mkdir(exist_ok=True,parents=True)
    np.savez(a.output,**x)
