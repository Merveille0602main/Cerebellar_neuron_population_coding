"""Compare autonomous GoC events to the archived double block. No current fit."""
from pathlib import Path
import argparse, json, time
import numpy as np
import network
from network import bc,layer,u
import brainstate as bs
import jax
import jax.numpy as jnp
import sparse_kinetics
from dbbs_candidate import reference_nav_reset,add_ais_kv3
from protocol import SIM,GRC,GOC,DT,STEPS
from intrinsic_v1 import install

HERE=Path(__file__).resolve().parent


def run(a):
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    install(rates=not a.no_rates,kca=not a.no_kca,sparse_pool=not a.dense)
    ref=json.loads((HERE.parent/'bsb_validation/results/mechanism/solo/pacemaker_neuron.json').read_text())
    goal=np.array(ref['author']['times_ms'])
    start=time.monotonic()
    with reference_nav_reset():
        bank,m=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
        go=bank[GOC]
        add_ais_kv3(go,m[GOC])
        net=bc.Network()
        net.add_population(GOC,go)
        net.prepare_run(dt=DT*u.ms)
        assert go.n_cv==317
        @bs.transform.jit
        def scan(grid):
            def step(t):
                go._set_current_time(t*u.ms)
                net.update()
                return go.V.value[0,0].to_decimal(u.mV)
            return bs.transform.for_loop(step,grid)
        v=[np.array([-65.])]
        for t in range(0,a.ms,100):
            y=np.asarray(jax.block_until_ready(scan(jnp.array(np.arange(t*STEPS,(t+100)*STEPS)*DT))))
            if not np.isfinite(y).all(): raise ValueError('Nonfinite membrane voltage')
            v.append(y)
            z=np.concatenate(v)
            spikes=(np.flatnonzero((z[:-1]<-20.)&(z[1:]>=-20.))+1)*DT
            target=goal[goal<t+100]
            n=min(len(spikes),len(target))
            errors=spikes[:n]-target[:n]
            result=dict(simulated_ms=t+100,model_ms=spikes.tolist(),author_ms=target.tolist(),
                config=dict(rates=not a.no_rates,kca=not a.no_kca,sparse=not a.dense),
                last_error_ms=float(errors[-1]) if n else None,mae_ms=float(np.mean(abs(errors))) if n else None,
                wall_s=time.monotonic()-start,device=jax.devices()[0].device_kind)
            tmp=a.out.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            tmp.replace(a.out.with_suffix('.json'))
            print(t+100, len(spikes),spikes[-2:],result['last_error_ms'],round(result['wall_s'],1),flush=True)
        np.savez_compressed(a.out.with_suffix('.npz'),soma_mV=z)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ms',type=int,choices=range(100,5201,100),default=5200)
    p.add_argument('--out',type=Path,required=True)
    for flag in ('no-rates','no-kca','dense'):p.add_argument('--'+flag,action='store_true')
    run(p.parse_args())
