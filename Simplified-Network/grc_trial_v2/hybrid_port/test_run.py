"""Run a matched-input scan. No teacher outputs enter either the trigger or the state update."""
from pathlib import Path
import argparse,csv,hashlib,time,json,gc
import numpy as np
from validate_gpu import setup,bank,u,jnp,jax,model_v1,bs,PROBES,LABELS,sha,st,thin
from free_run import configure
from hybrid import fit_laws,attach,configuration as cfg,digest
from check_pf_boundary import score_case, summarize, LABELS as ALL
from compare import read
HERE=Path(__file__).resolve().parent
DEV={
 'off':cfg(skips=0),
 's1':cfg(skips=1,slope=.3,curve=1.),
 's2':cfg(skips=2,slope=.3,curve=1.),
 's3':cfg(skips=3,slope=.3,curve=1.),
 'm1':cfg(skips=1,slope=1.,curve=4.),
 'm2':cfg(skips=2,slope=1.,curve=4.),
 'm3':cfg(skips=3,slope=1.,curve=4.),
 'm4':cfg(anchors=4,skips=4,slope=1.,curve=4.),
 'f3':cfg(skips=3,slope=3.,curve=20.),
 'without':cfg(skips=2,slope=1.,curve=4.,mode=2),
 'withoutQ':cfg(skips=2,slope=1.,curve=4.,mode=3)}
PROBE=np.asarray(PROBES)
assert LABELS==ALL[:-4]
def signal(a,dt,label):
    if label in ('dev','challenge','archive'):return bank(label)
    import independent
    return independent.bank(label)

def csvout(file,rows):
    with file.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def grade(a,dt,label,cs,locations,which,traces,metrics,policies,support,elapsed,hashes):
    ref,v=read(a.ref,f'{label}_{dt}_ref')
    assert ref['input_sha256']==sha(json.dumps(cs,sort_keys=True).encode()) and ref['labels']==ALL and ref['model']=='ref'
    assert ref['device']==jax.devices()[0].device_kind and ref['dt_ms']==dt
    assert traces.shape==(len(v),len(which),len(ALL))
    stem=f'{a.name}_{label}_{dt}'
    t=np.arange(len(v))*dt
    has_blank=cs[0]['kind']=='control'
    rows=[]
    summary={}
    for j,key in enumerate(policies):
        for l,k in enumerate(locations):
            i0=(j*len(locations)+l)*len(cs)
            section=[]
            # Slice out *all* detector sites as well as the local prefix.
            # The most conservative test includes PF through 13 even for an early cut.
            sizes={'full':13,'physical':k}
            for i,c in enumerate(cs):
                jx=i0+i
                x,y=np.array(v[:,i]),np.asarray(traces[:,jx])
                blank_x,blank_y=(v[:,0,0],traces[:,i0,0]) if has_blank else (None,None)
                def score(p):
                    sites=ALL[:8+p]
                    xx,yy=(np.column_stack((w[:,:len(sites)],w[:,-4:])) for w in (x,y))
                    return score_case(xx,yy,blank_x,blank_y,t,dt,c,sites)
                row=score(13)
                actual=row if k==13 else score(k)
                m={key:vals[jx].item() for key,vals in metrics.items()}
                ok=not m['bad'] and np.isfinite(m['axial_error_pA']) and m['axial_error_pA']<1e-6
                if not np.isfinite(m['axial_error_pA']):m['axial_error_pA']=None
                if not ok:
                    for q in [row] if k==13 else [row,actual]:
                        q.update(failed=(q['failed']+' dynamics').strip(),passed=False)
                out=dict(policy=key,keep=int(k),case_i=i,physical_pass=bool(actual['passed']),
                    physical_fail=actual['failed'],physical_count=bool(ok and actual['mismatch_sites']==0),
                    physical_matched=actual['matched_detector_events'],physical_shifted=actual['shifted_detector_events'],
                    **m,**row)
                section.append(out)
                rows.append(out)
            r=summarize(section)
            r.update(physical_pass=sum(o['physical_pass'] for o in section),
                n_count_ok=sum(o['physical_count'] for o in section),bad=sum(o['bad'] for o in section),
                failures=[o['case'] for o in section if not o['passed']],
                mean_skip=float(np.mean([o['skips'] for o in section]))/(len(t)-1),
                max_axial_error_pA=max((o['axial_error_pA'] or 0.) for o in section))
            summary[f'{key}_{k}']=r
            print(label,key,k,r['n_passed'],r['physical_pass'],r['n_count_ok'],'of',len(cs),
                'shifted',r['shifted_detector_events'],'err',round(r['maxima']['max_event_error_ms'] or 0.,7),
                'skip',round(r['mean_skip'],3),'bad',r['bad'],r['failures'][:4],flush=True)
    csvout(a.out/f'{stem}.csv',rows)
    np.savez_compressed(a.out/f'{stem}_counts.npz',**metrics,keep=which)
    obj=dict(bank=label,dt_ms=dt,cuts=locations,policies=policies,groups=summary,
        traces_sha256=sha(traces),reference=ref['traces_sha256'],inputs=ref['input_sha256'],
        steps=len(t)-1,seconds=elapsed,kernel=support,fits=hashes,device=ref['device'],
        cases=cs,sources={f:digest(HERE/f) for f in ('hybrid.py','hybrid.cu','test_run.py','emit_hybrid.py')})
    (a.out/f'{stem}.json').write_text(json.dumps(obj,allow_nan=False,indent=2,default=lambda x:x.item())+'\n')
    if a.publish:
        import shutil
        a.publish.mkdir(exist_ok=True,parents=True)
        for f in a.out.glob(stem+'*'):shutil.copyfile(f,a.publish/f.name)

def run(a,dt,label,locations,policies):
    fit,hashes=fit_laws(a.laws,dt)
    cs,ms=signal(a,dt,label)
    count=len(cs)
    which=np.tile(np.repeat(np.array(locations,np.int32),count),len(policies))
    options=np.repeat(np.array(list(policies.values())),len(locations)*count,axis=0)
    n=len(which)
    length=int(round(ms/dt))
    block=round(5./dt)
    assert length%block==0
    start=time.monotonic()
    print('scan',a.name,label,locations,dt,n,ms,list(policies),flush=True)
    with model_v1.profile():
        net,gr=setup('ref',cs*(n//count),dt,ms)
        kernel,port=attach(a.root,a.bin,fit,gr,which,options)
        net.prepare_run(dt=dt*u.ms)
        support=kernel.reset(gr)
        print('prepared',round(time.monotonic()-start,2),flush=True)
        ca=kernel.ca
        def readout():
            return jnp.concatenate([gr.V.value.to_decimal(u.mV)[:,PROBE],ca.value.to_decimal(u.mM)[:,1:5]],axis=-1)
        @bs.transform.jit
        def scan(ts):
            def advance(c,t):
                bad,err=c
                gr._set_current_time(t*u.ms)
                net.update()
                v=gr.V.value.to_decimal(u.mV)
                gates=kernel.x.value
                # A failure in any ionic state counts even if it is not yet visible at the soma.
                pf_bad=~jnp.all(jnp.isfinite(gates[410:].reshape(30,-1)),axis=0)
                hidden_pf=jnp.any(pf_bad[kernel.rev].reshape(50,n),axis=0)
                invalid=(~jnp.all(jnp.isfinite(v),axis=1))|(~jnp.all(jnp.isfinite(gates[:410]),axis=0))
                invalid|=hidden_pf|(~jnp.all(jnp.isfinite(port.history.value),axis=1))
                return (bad|invalid,jnp.maximum(err,jnp.abs(port.axial.value))),readout()
            c,observed=bs.transform.scan(advance,(jnp.zeros(n,bool),jnp.zeros(n,jnp.float64)),ts)
            return c,observed,port.usage.value
        path=a.work/f'{a.name}_{label}_{dt}.npy'
        # Disk layout in small column groups avoids a many-GB strided rescan.
        width=count if a.striped else n
        traces=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(n//width,length+1,width,len(ALL)))
        traces[:,0]=np.asarray(readout()).reshape(n//width,width,-1)
        bad=np.zeros(n,bool)
        error=np.zeros(n,float)
        durations=[]
        for t in range(0,length,block):
            grid=jnp.asarray((np.arange(block)+t)*dt,jnp.float64)
            tick=time.monotonic()
            (fail,ee),v,usage=jax.block_until_ready(scan(grid))
            durations.append(time.monotonic()-tick)
            traces[:,t+1:t+block+1]=np.asarray(v).reshape(block,n//width,width,-1).transpose(1,0,2,3)
            error=np.maximum(error,np.asarray(ee))
            bad|=np.asarray(fail)
            if t==0 or (t+block)%round(50./dt)==0 or t+block==length:
                print('through',round((t+block)*dt,1),'time',round(durations[-1],3),'bad',int(bad.sum()),
                      'max boundary',np.nanmax(error),'skipped',np.mean(np.asarray(usage))/(t+block),flush=True)
        traces.flush()
        assert abs(float(gr.current_time.to_decimal(u.ms))-ms)<1e-6
        metrics=dict(bad=bad,skips=np.asarray(usage),axial_error_pA=error)
        if a.striped:
            import copy
            for j,key in enumerate(policies):
                for l,k in enumerate(locations):
                    offset=j*len(locations)+l
                    sl=slice(offset*count,(offset+1)*count)
                    sub=copy.copy(a)
                    sub.name=f'{a.name}_{key}_k{k:02d}'
                    grade(sub,dt,label,cs,[k],which[sl],traces[offset],
                          {q:m[sl] for q,m in metrics.items()},{key:policies[key]},support,durations,hashes)
        else:grade(a,dt,label,cs,locations,which,traces[0],metrics,policies,support,durations,hashes)

def args():
    p=argparse.ArgumentParser()
    for name in ['root','bin','laws','ref','out','work']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--banks',nargs='+',default=['dev'])
    p.add_argument('--dt',nargs='+',type=float,default=[.025])
    p.add_argument('--keep',nargs='+',type=int,default=[0,3,6,9,13])
    p.add_argument('--policies',nargs='+',default=['off','s2','m2','m3'])
    p.add_argument('--frozen',type=Path)
    p.add_argument('--name',default='pilot')
    p.add_argument('--striped',action='store_true')
    p.add_argument('--publish',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.work.mkdir(exist_ok=True,parents=True)
    return a

if __name__=='__main__':
    a=args()
    policies=json.loads(a.frozen.read_text())['policies'] if a.frozen else {key:DEV[key] for key in a.policies}
    configure()
    st._solve_dhs_voltage_system=thin
    for dt in a.dt:
        for label in a.banks:
            run(a,dt,label,a.keep,policies)
            gc.collect()
