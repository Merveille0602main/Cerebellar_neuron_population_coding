"""Supplementary speed experiment. No changes to the trigger, equations, or timestep.

Try a 3-step XLA loop body matching the time history. For the mixed method
also allow the output state to reuse the oldest state buffer. The reused input
appears only as x2[t] in the pointwise extrapolation before writing y[t].
The newest two buffers remain live and are never aliased. Each arm starts
from an independent model instance.
"""
import argparse,csv,json,time
from unittest.mock import patch
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import jax
import brainstate as bs
from profile_time import configure,st,thin,fit_laws,model_v1,construct,digest
from boundary import HistoryPort
import brainunit as u
import jax.numpy as jnp

def no_polynomial(self,src,shape):
    # The controller uses only the positive direct admittance in mode 3.
    # No six-history update, no fitted electrical intercept.
    idx=np.arange(len(self.keep))
    cv=13+self.keep
    cap=(src.row_capacitance_uF*u.uF).to_decimal(u.pF)
    scale=self.dt/jnp.broadcast_to(cap,shape)[idx,src.dynamic_rows_np[cv]]
    return jnp.stack([self.use,scale*self.direct,jnp.zeros_like(self.direct)])

@contextmanager
def execution(label,tracker):
    oldscan=bs.transform.scan
    oldcall=jax.ffi.ffi_call
    def scan(fn,*args,**kw):
        if label.endswith('3') and fn.__module__=='record':
            kw['unroll']=3
            tracker['unroll']+=1
        return oldscan(fn,*args,**kw)
    def ffi(name,*args,**kw):
        if label in ('hybrid3','direct3') and name.startswith('grc_hybrid_'):
            kw['input_output_aliases']={4:0}
            tracker['reuse']+=1
        return oldcall(name,*args,**kw)
    param=no_polynomial if label=='direct3' else HistoryPort.parameters
    with patch.object(bs.transform,'scan',scan),patch.object(jax.ffi,'ffi_call',ffi),patch.object(HistoryPort,'parameters',param):
        yield

def main(a):
    configure()
    st._solve_dhs_voltage_system=thin
    fit,hashes=fit_laws(a.laws,.025)
    config=json.loads(a.frozen.read_text())
    assert digest(Path(__file__).with_name('hybrid.py'))==config['solver_sha256']
    policy=next(iter(config['policies'].values()))
    with a.anatomy.open() as f:hist=np.array([int(r['exact_keep_PF']) for r in csv.DictReader(f)],np.int32)
    hist=hist[hist>=0]
    n=a.n
    keep=np.random.default_rng(120431).choice(hist,n,replace=False)
    labels=['port1','hybrid1','port3','hybrid3','direct3']
    warm=3
    stage=a.blocks+warm
    assert a.blocks%(2*len(labels))==0 and a.block%3==0
    a.steps_per_stage=stage*a.block
    amps=np.column_stack([np.linspace(.004,.045,n),np.zeros(n),np.zeros(n)])
    amps[np.random.default_rng(579519).permutation(n)[:n//10],2]=np.linspace(.009,.030,n//10)
    support={}
    scans={}
    probes={}
    tracking={k:dict(unroll=0,reuse=0) for k in labels}
    counts={k:np.zeros((3,n),np.int64) for k in labels}
    times={k:np.zeros((3,stage)) for k in labels}
    mismatches={k:np.zeros((3,3)) for k in labels}
    skips={k:np.zeros(3) for k in ('hybrid1','hybrid3','direct3')}
    order=[]
    summary={}
    def step(k,i):
        with execution(k,tracking[k]):
            r=scans[k](i)
        if r[-1]:raise ValueError((k,i,'Nonfinite'))
        return r
    def compare(rows,r,i):
        for k,(s,b,v,c,_) in rows.items():
            times[k][r,i]=s
            counts[k][r]+=np.sum((b&2)!=0,axis=0,dtype=np.int64)
            _,b0,v0,c0,_=rows['hybrid1' if k=='direct3' else k[:-1]+'1']
            mismatches[k][r,0]+=np.count_nonzero(b!=b0)
            mismatches[k][r,1:]=np.maximum(mismatches[k][r,1:],[abs(v-v0).max(),abs(c-c0).max()])
    with model_v1.profile():
        pre=[{} for _ in range(warm)]
        for k in labels:
            with execution(k,tracking[k]):
                base='hybrid' if k=='direct3' else k[:-1]
                adjusted=policy[:5]+[3] if k=='direct3' else policy
                scans[k],probes[k],support[k]=construct(base,a,keep,fit,adjusted,amps)
            for i in range(warm):pre[i][k]=step(k,i)
            assert bool(tracking[k]['unroll'])==k.endswith('3')
            assert bool(tracking[k]['reuse'])==(k in ('hybrid3','direct3'))
            print('warmed',k,tracking[k],flush=True)
        for i,rows in enumerate(pre):compare(rows,0,i)
        for r,name in enumerate(('active','recovery','sparse')):
            if r:
                for i in range(warm):compare({k:step(k,r*stage+i) for k in labels},r,i)
            start={k:probes[k]().copy() for k in skips}
            for i in range(a.blocks):
                j=i+warm
                first=i//2%len(labels)
                seq=labels[first:]+labels[:first]
                if i%2:seq=seq[::-1]
                order.append(seq)
                compare({k:step(k,r*stage+j) for k in seq},r,j)
            for k in skips:
                skips[k][r]=float((probes[k]()-start[k]).mean()/(a.blocks*a.block))
            summary[name]={}
            for k in labels:
                t=times[k][r,warm:]
                ratio=times['port3'][r,warm:]/t
                sense=dict(ms_per_step=float(np.median(t)*1000/a.block),
                       relative_to_port1=float(np.median(times['port1'][r,warm:]/t)),
                       relative_to_port3=float(np.median(ratio)),
                       paired_port3_p10_p90=np.percentile(ratio,[10.,90.]).tolist(),
                       compared_with='hybrid1' if k=='direct3' else k[:-1]+'1',
                       paired_speed=float(np.median(times['hybrid1' if k=='direct3' else k[:-1]+'1'][r,warm:]/t)),
                       changed_bits=int(mismatches[k][r,0]),
                       v_max_mV=float(mismatches[k][r,1]),
                       ca_sum_max_mM=float(mismatches[k][r,2]),soma=int(counts[k][r].sum()),
                       unequal_count_cells=int(np.sum(counts[k][r]!=counts['port1'][r])))
                summary[name][k]=sense
            print(name,[(k,round(v['ms_per_step'],4),v['changed_bits'],v['unequal_count_cells'])
                        for k,v in summary[name].items()],flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(a.out/'execution.npz',keep=keep,amps=amps,**counts)
    report=dict(scope='Supplementary fixed-grid execution schedule trial with FP64 controls, '
                'unroll=3 and optional pointwise reuse of x2 as y. Not a new 14-cut validation.',
        n=a.n,dt=.025,block=a.block,blocks=a.blocks,warmup=warm,steps_per_stage=a.steps_per_stage,
        sha256=digest(a.out/'execution.npz'),device=jax.devices()[0].device_kind,support=support,
        code=digest(__file__),frozen=digest(a.frozen),summary=summary,order=order,trace_counts=tracking,
        seconds={k:v.tolist() for k,v in times.items()},usage={k:v.tolist() for k,v in skips.items()})
    (a.out/'execution.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('bin','root','out','laws','frozen','anatomy'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--n',type=int,default=2048)
    p.add_argument('--block',type=int,default=126)
    p.add_argument('--blocks',type=int,default=20)
    main(p.parse_args())
