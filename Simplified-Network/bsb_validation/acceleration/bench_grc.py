"""Test the ionic update cost and invariants on a fixed GrC-only batch.

An isolated bench cannot predict the speed of the full circuit. It is used
to screen optional implementations before allocating a whole GPU trial.
"""
import argparse,time
from pathlib import Path
import numpy as np
import network
from network import layer,bc,u
from protocol import SIM,GRC,GOC,DT
import brainstate as bs
import jax
import jax.numpy as jnp
import record,low_memory,sparse_kinetics,cable,painted
from streams import write_result


def run(n,mode,output):
    bs.environ.set(precision=64)
    start=time.monotonic()
    dev,=jax.devices()
    assert dev.platform=='gpu'
    sparse_kinetics.install(extended=True)
    low_memory.install()
    if mode!='baseline':
        painted.instrument()
        cable.install()
    if mode=='gates':
        import painted_hh
        painted_hh.instrument()
    cells,_=layer._make_cells(SIM/'assets/braincell',{GRC:np.arange(n),GOC:[0]},32.,-65.,fold_pf=True)
    net=bc.Network()
    c=cells[GRC]
    net.add_population(GRC,c)
    steps=96
    advance=record.recording(net,DT,steps,np.arange(n))
    rng=np.random.default_rng(611)
    # Deliberately vary the initial condition across cells. Off-equilibrium
    # voltages exercise fast and slow gates. Never used for rate statistics.
    c.V.value=jnp.asarray(rng.uniform(-72.,-40.,(n,1))+rng.uniform(-.6,.6,(n,64)))*u.mV
    print(mode,n,'prepared',round(time.monotonic()-start,1),flush=True)
    elapsed=[]
    flags=[]
    voltages=[]
    for i in range(6):
        now=time.monotonic()
        ca,out=jax.block_until_ready(advance(i*steps))
        elapsed.append(time.monotonic()-now)
        code,v,bad=map(np.asarray,out[0])
        if bad.any():raise FloatingPointError('Invalid voltage')
        flags.append(code)
        voltages.append(v)
        print(mode,i,round(elapsed[-1],4),flush=True)
    out=dict(mode=mode,device=dev.device_kind,dt_ms=DT,precision=64,n=n,steps_per_batch=steps,
             seconds=elapsed,median_step_ms=1000*np.median(elapsed[1:])/steps,
             peak_GiB=(dev.memory_stats() or {}).get('peak_bytes_in_use',0)/2**30)
    data=dict(flags=np.array(flags),soma=np.array(voltages),all_mV=np.asarray(c.V.value.to_decimal(u.mV)),
              ca=np.asarray(ca))
    p=output/'bench_baseline.npz'
    if mode!='baseline':
        with np.load(p) as ref:
            np.testing.assert_array_equal(ref['flags'],data['flags'])
            out['flags_exact']=True
            for k in ['soma','all_mV','ca']:
                out['error_'+k]=float(np.max(abs(ref[k]-data[k])))
                np.testing.assert_allclose(ref[k],data[k],atol=1.e-5 if k!='ca' else 1.e-8,rtol=0.)
    else:
        np.savez(p,**data)
    print(out,flush=True)
    write_result(output/f'bench_{mode}.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n',type=int,default=2048)
    p.add_argument('--mode',choices=['baseline','compact','gates'],required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run(args.n,args.mode,args.output)
