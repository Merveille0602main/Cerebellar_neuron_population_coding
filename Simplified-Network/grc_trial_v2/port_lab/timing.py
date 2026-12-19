"""Alternating reference/packed measurements with matched GrC drives and device synchronization."""
from pathlib import Path
import time
import argparse
import json
import numpy as np
import validate_gpu as gpu
from trace_grc import refnet
from packed import digest
from boundary import HistoryPort
from forward_only import FixedRecording
from compact import Compact
from profile_check import check as verify_profile
from free_run import configure
from validate_gpu import jax,u,model_v1,st
import record
from reduced import bc
from braincell.filter import at


def construct(root,label,n,block,locations,fit):
    start=time.monotonic()
    net,gr=refnet(n)
    amps=np.linspace(.004,.045,n).reshape(n,1)
    gr.place(at('soma',.5),bc.mech.CurrentClamp(delay=0.*u.ms,durations=np.array([100.])*u.ms,
                                               amplitudes=amps*u.nA))
    if label!='ref':
        if label=='quad':
            load=HistoryPort(root/'port.so',gr,.025,fit,locations+1,locations)
            kernel=Compact(root/'bin25',.025,load).attach(gr)
        elif label in ('port','packed'):
            wrapper=FixedRecording(net,root,.025,last_pf=locations if label=='port' else None)
        else:raise ValueError(label)
    f=record.recording(net,.025,block,np.arange(min(n,16)))
    if label in ('port','packed'):
        support=wrapper.after_prepare()
    elif label=='quad':
        fields=verify_profile(gr)
        support=kernel.reset(gr)
        support['guard_fields']=fields
    else:
        fields=verify_profile(gr)
        gpu.active_support(gr)
        support={'kind':'active_support','guard_fields':fields}
    print(label,'setup seconds',time.monotonic()-start,flush=True)
    def run(i):
        tic=time.monotonic()
        ca,rows=jax.block_until_ready(f(i*block))
        elapsed=time.monotonic()-tic
        (bits,v,bad),=rows
        bad=bool(np.any(np.asarray(bad)) or not np.all(np.isfinite(np.asarray(ca))))
        if bad and label!='quad':raise ValueError(('Nonfinite',label,i))
        return (elapsed,np.asarray(bits),np.asarray(v),np.asarray(ca),bad)
    return run,support


def main(a):
    configure()
    st._solve_dhs_voltage_system=gpu.thin
    count=a.blocks
    assert count>=8 and count%4==0 and (count+3)*a.size*.025<=100.
    labels=a.labels
    assert labels[0]=='ref' and len(set(labels))==len(labels) and count%(2*len(labels))==0
    import csv
    with a.anatomy.open() as h:
        keep=np.array([int(r['exact_keep_PF']) for r in csv.DictReader(h)],dtype=np.int32)
    keep=keep[keep>=0]
    assert len(keep)==25680
    locations=np.random.default_rng(120431).choice(keep,size=a.n,replace=False)
    fit=json.loads(a.laws.read_text())
    assert [m['keep'] for m in fit['variants']]==list(range(14)) and fit['dt']==.025
    timings={k:[] for k in labels}
    warmup={k:[] for k in labels}
    runs={}
    checks={k:[] for k in labels[1:]}
    counts={k:np.zeros(a.n,np.int64) for k in labels}
    support={}
    order=[]
    def check(rows):
        _,b,x,c,_=rows['ref']
        for k in labels:
            _,d,y,e,bad=rows[k]
            if bad:
                checks[k].append(dict(invalid=True))
                continue
            counts[k]+=np.sum((d&2)!=0,axis=0,dtype=np.int64)
            if k=='ref':continue
            err=dict(bit_mismatch=int(np.count_nonzero(b!=d)),max_abs_probe_mV=float(np.max(abs(x-y))),
                     max_relative_ca_auc=float(np.max(abs(e/c-1.))))
            checks[k].append(err)
            if not np.isfinite(list(err.values())).all():raise ValueError(err)
    with model_v1.profile():
        w=[{} for _ in range(3)]
        for k in labels:
            runs[k],support[k]=construct(a.root,k,a.n,a.size,locations,fit)
            for i in range(3):
                w[i][k]=runs[k](i)
                warmup[k].append(w[i][k][0])
            print('warmup',k,warmup[k],flush=True)
        for row in w:check(row)
        measurement_begin=time.time_ns()
        print('measurement start',measurement_begin,flush=True)
        for i in range(count):
            start=i//2%len(labels)
            seq=labels[start:]+labels[:start]
            if i%2:seq=seq[::-1]
            order.append(seq)
            rows={}
            for k in seq:
                rows[k]=runs[k](i+3)
                timings[k].append(rows[k][0])
            check(rows)
            print(i,[round(rows[k][0],5) for k in labels],flush=True)
    measurement_end=time.time_ns()
    times={k:np.array(timings[k])*1000./a.size for k in labels}
    r=times['ref']
    summary={}
    for k,t in times.items():
        hits=counts[k]
        diff=hits-counts['ref']
        if any(x.get('invalid',False) for x in checks.get(k,[])):
            summary[k]=dict(valid=False,note='Nonfinite model. Raw timings are ineligible for any speed claim.')
            continue
        summary[k]=dict(valid=True,median_ms_per_step=float(np.median(t)),median_paired_speedup=float(np.median(r/t)),
            paired_p10_p90=np.percentile(r/t,[10,90]).tolist(),ratio_of_medians=float(np.median(r)/np.median(t)),
            bit_differences=sum(x['bit_mismatch'] for x in checks.get(k,[])),
            soma_total=int(hits.sum()),soma_unequal_cells=int(np.count_nonzero(diff)),
            absolute_soma_count_error=int(np.sum(abs(diff))))
    d=dict(scope='Isolated 64-CV GrCs with tonic drive and clamps only, no GoCs or event synapses. No build/JIT time in warm rates.',
        n=a.n,block_steps=a.size,dt_ms=.025,precision=64,device=jax.devices()[0].device_kind,
        measurement_epoch_ns=[measurement_begin,measurement_end],
        braincell=bc.__version__,jax=jax.__version__,raw_block_s=timings,order=order,
        warmup_s=warmup,checks=checks,summary=summary,support=support,benchmark=digest(__file__),
        endpoints=np.bincount(locations,minlength=14).tolist(),endpoint_seed=120431,
        endpoint_table=digest(a.anatomy),law_sha=digest(a.laws),
        binary=digest(a.root/'bin25/ionic.so'))
    print(d['summary'],flush=True)
    a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--laws',type=Path,required=True)
    p.add_argument('--anatomy',type=Path,required=True)
    p.add_argument('--labels',nargs='+',default=['ref','packed','port','quad'])
    p.add_argument('--n',type=int,default=2048)
    p.add_argument('--size',type=int,default=128)
    p.add_argument('--blocks',type=int,default=16)
    main(p.parse_args())
