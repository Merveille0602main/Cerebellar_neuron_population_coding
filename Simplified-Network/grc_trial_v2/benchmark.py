"""Alternate synchronized, warm blocks on one GPU. Isolated cells only."""
import argparse
from pathlib import Path
import json
import time
from validate_gpu import (np,bs,u,jax,sparse_kinetics,low_memory,painted_hh,
                         active_support,st,thin,cable)
from reduced import bc,builder
from braincell.filter import at,branch_in
from protocol import GRC
import record


def make(m,n,size):
    start=time.perf_counter()
    gr=builder(m)(temperature_celsius=32.,fold_pf=True,name=GRC,pop_size=(n,)).build().cell
    gr.paint(branch_in('name',tuple(f'dendrite_{j}' for j in range(4))),
         bc.mech.Channel('IL',name='dendritic_tonic_GABA',
                         g_max=.00019*(u.siemens/u.cm**2),E=-70.*u.mV))
    amps=np.linspace(.004,.045,n).reshape(n,1)
    gr.place(at('soma',.5),bc.mech.CurrentClamp(delay=0.*u.ms,durations=np.array([100.])*u.ms,
                                                  amplitudes=amps*u.nA))
    net=bc.Network()
    net.add_population(GRC,gr)
    f=record.recording(net,.025,size,np.arange(min(n,16)))
    active_support(gr)
    print(m,'setup',round(time.perf_counter()-start,3),flush=True)
    def block(i):
        now=time.perf_counter()
        calcium,rows=jax.block_until_ready(f(i*size))
        elapsed=time.perf_counter()-now
        (bits,v,bad),=rows
        if np.any(np.asarray(bad)) or not np.all(np.isfinite(np.asarray(calcium))):
            raise ArithmeticError('non-finite')
        return elapsed
    initial=[block(i) for i in range(3)]
    print(m,'warmup',initial,flush=True)
    return block,initial


def run(models,n,out):
    size=128
    assert jax.default_backend()=='gpu' and len(set(models))==len(models)
    steps={}
    warm={}
    for m in models:
        steps[m],warm[m]=make(m,n,size)
    trials={m:[] for m in models}
    order=[]
    # Each template occurs in all positions in a cycle and the reverse cycle.
    for i in range(4*len(models)):
        offset=i//2%len(models)
        seq=models[offset:]+models[:offset]
        if i%2:seq=seq[::-1]
        order.append(seq)
        for m in seq:
            trials[m].append(steps[m](i+3))
        print(i,[round(trials[m][-1],4) for m in models],flush=True)
    base=np.asarray(trials['ref'])
    details={}
    for m,v in trials.items():
        t=np.array(v)
        details[m]=dict(n_cv=int(14+len(__import__('reduced').layout(m))),
            median_ms_per_step=float(1000.*np.median(t)/size),
            block_s=v,median_paired_speed_ratio=float(np.median(base/t)),
            paired_ratio_p10_p90=np.percentile(base/t,[10,90]).tolist(),
            ratio_of_medians=float(np.median(base)/np.median(t)))
    result=dict(scope='Isolated GrC under current injection. No synapses or GoC. No compilation in timings.',
        device=jax.devices()[0].device_kind,dt_ms=.025,n=n,bits=64,block_steps=size,
        warmup_s=warm,orders=order,timings=details)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--n',type=int,default=2048)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    painted_hh.cell_module.ind_exp_euler_step=painted_hh.step
    cable.register()
    st._solve_dhs_voltage_system=thin
    run(['ref']+a.models,a.n,a.out)
