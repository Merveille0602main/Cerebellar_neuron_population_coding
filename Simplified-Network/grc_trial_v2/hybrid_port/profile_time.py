"""FP64, single GPU, synchronized matched inputs in rotating order.

The first interval duplicates the previous injection test. After a washout,
the second measures sparse activation, not spontaneous network activity.
"""
from pathlib import Path
import argparse,json,time,csv
import numpy as np
from validate_gpu import jax,u,st,model_v1,thin,active_support
from trace_grc import refnet
from free_run import configure
from reduced import bc
from braincell.filter import at
import record
from forward_only import FixedRecording
from compact import Compact
from boundary import HistoryPort
from hybrid import attach,digest,fit_laws
from profile_check import check

def construct(label,a,keep,fit,policy,amps):
    t=time.perf_counter()
    n=len(keep)
    net,gr=refnet(n)
    durations=np.array([a.steps_per_stage*.025]*3)
    assert amps.shape==(n,3)
    gr.place(at('soma',.5),bc.mech.CurrentClamp(delay=0.*u.ms,durations=durations*u.ms,amplitudes=amps*u.nA))
    port=None
    if label=='hybrid':runner,port=attach(a.root,a.bin,fit,gr,keep,np.tile(policy,(n,1)))
    elif label=='quad':
        load=HistoryPort(a.root/'port.so',gr,.025,fit,keep+1,keep)
        runner=Compact(a.root/'bin25',.025,load).attach(gr)
    elif label=='port':
        wrapper=FixedRecording(net,a.root,.025,last_pf=keep)
    elif label!='ref':raise ValueError(label)
    scan=record.recording(net,.025,a.block,np.arange(16))
    if label=='ref':
        fields=check(gr)
        active_support(gr)
        support=dict(kind='active_support',guard_fields=fields)
    elif label=='port':support=wrapper.after_prepare()
    else:support=runner.reset(gr)
    print('prepare',label,round(time.perf_counter()-t,3),flush=True)
    def run(i):
        start=time.perf_counter()
        ca,rows=jax.block_until_ready(scan(i*a.block))
        seconds=time.perf_counter()-start
        (bits,v,bad),=rows
        invalid=bool(np.any(np.asarray(bad)) or not np.all(np.isfinite(np.asarray(ca))))
        if invalid and label!='quad':raise ArithmeticError(('Nonfinite',i,label))
        return seconds,np.asarray(bits),np.asarray(v),np.asarray(ca),invalid
    def usage():return np.asarray(port.usage.value) if port is not None else None
    return run,usage,support

def main(a):
    configure()
    st._solve_dhs_voltage_system=thin
    fit,hashes=fit_laws(a.laws,.025)
    cfg=json.loads(a.frozen.read_text())['policies']
    assert len(cfg)==1
    policy=next(iter(cfg.values()))
    labels=['ref','port','hybrid','quad']
    names=['active','recovery','sparse']
    warm=3
    n=a.n
    assert a.blocks%8==0 and a.blocks>=8 and n>=16
    stage=a.blocks+warm
    a.steps_per_stage=stage*a.block
    with a.anatomy.open() as f:hist=np.array([int(r['exact_keep_PF']) for r in csv.DictReader(f)],np.int32)
    hist=hist[hist>=0]
    assert len(hist)==25680
    keep=np.random.default_rng(120431).choice(hist,n,replace=False)
    amps=np.column_stack([np.linspace(.004,.045,n),np.zeros(n),np.zeros(n)])
    amps[np.random.default_rng(579519).permutation(n)[:n//10],2]=np.linspace(.009,.030,n//10)
    run,usage,support,bit={},{},{},{}
    counts={k:np.zeros((3,n),int) for k in labels}
    timing={k:np.zeros((3,stage)) for k in labels}
    ok={k:np.ones(3,bool) for k in labels}
    changes={k:np.zeros((3,4),np.int64) for k in labels}
    peak={k:np.zeros((3,2)) for k in labels}
    stats=[]
    order=[]
    def compare(r,j,rows):
        _,b,x,c,_=rows['ref']
        for k,(t,d,y,z,bad) in rows.items():
            timing[k][r,j]=t
            ok[k][r]&=not bad
            if bad:continue
            counts[k][r]+=np.sum((d&2)!=0,axis=0,dtype=np.int64)
            changes[k][r]+=[np.count_nonzero((b&flag)!=(d&flag)) for flag in (1,2,4,8)]
            peak[k][r]=np.maximum(peak[k][r],[abs(y-x).max(),abs(z/c-1.).max()])
    with model_v1.profile():
        pre=[{} for i in range(warm)]
        for k in labels:
            run[k],usage[k],support[k]=construct(k,a,keep,fit,policy,amps)
            for i in range(warm):
                pre[i][k]=run[k](i)
            print('warmed',k,flush=True)
        for i,rows in enumerate(pre):compare(0,i,rows)
        anchor=np.zeros(n)
        for r,name in enumerate(names):
            if r>0:
                for j in range(warm):compare(r,j,{k:run[k](r*stage+j) for k in labels})
            begin=usage['hybrid']().copy()
            stamp=time.time_ns()
            for i in range(a.blocks):
                j=i+warm
                first=(i//2)%len(labels)
                sequence=labels[first:]+labels[:first]
                if i%2:sequence=sequence[::-1]
                order.append([r,i,sequence])
                rows={k:run[k](r*stage+j) for k in sequence}
                compare(r,j,rows)
            stop=time.time_ns()
            end=usage['hybrid']().copy()
            saved=float(((50-keep)*(end-begin)).sum()/(n*50*a.blocks*a.block))
            metrics={}
            ref=timing['ref'][r,warm:]
            port=timing['port'][r,warm:]
            for k in labels:
                tm=timing[k][r,warm:]
                delta=counts[k][r]-counts['ref'][r]
                if not ok[k][r]:
                    metrics[k]=dict(valid=False)
                    continue
                metrics[k]=dict(valid=True,ms_per_step=float(np.median(tm)*1000/a.block),
                    speed_vs_ref=float(np.median(ref/tm)),speed_vs_port=float(np.median(port/tm)),
                    speed_vs_port_p10_p90=np.percentile(port/tm,[10.,90.]).tolist(),
                    soma=int(counts[k][r].sum()),count_changed=int(np.sum(delta!=0)),
                    absolute_count_error=int(np.abs(delta).sum()),different_bins=changes[k][r].tolist(),
                    max_probe_mV=float(peak[k][r,0]),max_dendrite_auc_relative=float(peak[k][r,1]))
            stats.append(dict(name=name,timing_ns=[stamp,stop],window_ms=float(a.steps_per_stage*.025),
                 skip_fraction=float((end-begin).mean()/(a.blocks*a.block)),
                 skipped_share_all_PF=saved,skip_fraction_warm_and_measured=float((end-anchor).mean()/a.steps_per_stage),
                 summary=metrics))
            print(name,'skipped',saved,'result',metrics,flush=True)
            anchor=end
    data=dict(scope='Rotating 4-way synchronized single GPU. Population under soma clamps, no event synapses or GoCs. '
              'Every stage has three excluded warm blocks followed by timed blocks. Counts include all blocks. '
              'Active 4 to 45 pA, zero current recovery, sparse one tenth of cells 9 to 30 pA. No reset between stages.',
         device=jax.devices()[0].device_kind,dt_ms=.025,n=n,braincell=bc.__version__,jax=jax.__version__,source=digest(__file__),
         support=support,fit=hashes,frozen=digest(a.frozen),wiring=digest(a.anatomy),warm=warm,stages=stats,labels=labels,
         nblocks=a.blocks,order=order,block=a.block,seconds={k:y.tolist() for k,y in timing.items()},
         bit_order=['native','-20','-10','+10'],endpoints=np.bincount(keep,minlength=14).tolist())
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/'speed.npz',keep=keep,amps=amps,**counts)
    data['counts_sha256']=digest(a.out/'speed.npz')
    (a.out/'speed.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('bin','root','out','laws','frozen','anatomy'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--n',type=int,default=2048)
    ap.add_argument('--blocks',type=int,default=16)
    ap.add_argument('--block',type=int,default=128)
    main(ap.parse_args())
