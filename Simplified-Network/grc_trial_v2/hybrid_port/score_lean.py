"""Use the project's unchanged single-case scorer, retain the event evidence separately."""
import argparse,csv,hashlib,json,os,mmap,re
from pathlib import Path
import numpy as np
from check_pf_boundary import score_case,summarize,LABELS
from compare import read,crossings

HERE=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def discard(path):
    if not hasattr(os,'posix_fadvise'):return
    with open(path,'rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)

def events(cell,wave):
    # Preserve all original monitored sites, including PF positions after any earlier physical cut.
    t,q=np.nonzero((wave[:-1,:-4]<-20.)&(wave[1:,:-4]>=-20.))
    return np.column_stack([np.full(len(t),cell),q,t+1]).astype(np.int32)

def grade(stem,dt,label,refs,cuts,batch,meta,out,*,order=None):
    ref,x=read(refs,f'{label}_{dt}_ref')
    assert ref['dt_ms']==dt and ref['labels']==LABELS and ref['model']=='ref'
    if 'inputs' in meta:assert meta['inputs']==ref['input_sha256']
    cs=ref['cases']
    t=np.arange(len(x))*dt
    has_blank=cs[0]['kind']=='control'
    if order is None:order=np.arange(len(cuts))
    out.mkdir(exist_ok=True,parents=True)
    tables={}
    rows=[]
    archive=dict(reference=np.concatenate([events(i,x[:,i]) for i in range(len(cs))]))
    assert np.all(np.isfinite(x[0])) and len(cs)==x.shape[1]
    blank=x[:,0,0] if has_blank else None
    for ig in order:
        k=cuts[ig]
        z=batch(ig)
        assert z.shape==x.shape and z.dtype==x.dtype==np.float64
        assert np.allclose(x[0],z[0],rtol=0.,atol=1e-14) and np.all(z[-1,:,-4:]>0.)
        checksum=sha(z)
        cols=[]
        e=[]
        for i,c in enumerate(cs):
            v,w=np.array(x[:,i]),np.array(z[:,i])
            r=score_case(v,w,blank,z[:,0,0] if has_blank else None,t,dt,c,LABELS[:-4])
            if r['passed'] or k==13:q=r
            else:
                a,b=(np.column_stack([m[:,:8+k],m[:,-4:]]) for m in [v,w])
                q=score_case(a,b,blank,z[:,0,0] if has_blank else None,t,dt,c,LABELS[:8+k])
            ok=not meta.get('invalid',{}).get(str(k),[False]*len(cs))[i]
            if not ok:r.update(passed=False,failed=r['failed']+' nonfinite_internal')
            row=dict(keep=k,case_i=i,physical_pass=bool(q['passed'] and ok),
                     physical_count=bool(ok and q['mismatch_sites']==0),**r)
            rows.append(row)
            cols.append(row)
            e.append(events(i,w))
        archive['k'+str(k)]=np.concatenate(e)
        d=summarize(cols)
        d.update(physical_pass=sum(int(y['physical_pass']) for y in cols),
                 physical_count=sum(int(y['physical_count']) for y in cols),trace_sha256=checksum,
                 failed=[y['case'] for y in cols if not y['passed']])
        tables[str(k)]=d
        print(stem,k,d['n_passed'],d['physical_pass'],'shifts',d['shifted_detector_events'],
              'err',d['maxima']['max_event_error_ms'],d['failed'][:3],flush=True)
        del z
    del x
    discard(refs/f'{label}_{dt}_ref.npy')
    f=out/(stem+'.csv')
    with f.open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    g=out/(stem+'.npz')
    np.savez_compressed(g,**archive)
    report=dict(bank=label,dt_ms=dt,cuts=cuts,nsteps=len(t)-1,groups=tables,metadata=meta,labels=LABELS[:-4],
        reference=ref['traces_sha256'],inputs=ref['input_sha256'],case_names=[c['name'] for c in cs],
        device=ref['device'],reference_kernel=ref['model'],code=digest(__file__),
        criterion=digest(Path(__import__('check_pf_boundary').__file__)),events_sha256=digest(g),
        columns=['case_index','probe_index','poststep_tick'],cases_sha256=digest(f))
    (out/(stem+'.json')).write_text(json.dumps(report,allow_nan=False,indent=2,default=lambda x:x.item())+'\n')
    return report

def recover(a):
    # Workload interruption was after the final synchronized scan and prior to scoring.
    # The run log records the complete batch's guard counters and maximum residual only.
    text=a.log.read_text()
    assert 'scan stress archive [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] 0.025 2100 300.0' in text
    stop=re.search(r'through 300.0 time ([.0-9]+) bad 0 max boundary ([.0-9e+-]+) skipped ([.0-9]+)',text)
    assert stop and float(stop[2])<1e-6
    m=np.load(a.file,mmap_mode='r')
    assert m.shape==(14,12001,150,25) and m.dtype==np.float64
    assert a.file.stat().st_size==m.offset+m.nbytes
    meta=dict(frozen=digest(a.frozen),policy=json.loads(a.frozen.read_text())['policies'],
            invalid={},max_boundary_pA=float(stop[2]),mean_skip=float(stop[3]),completed_steps=12000,
            provenance='First nominal archive run. Re-read the flushed voltages in cut order after the fully synchronized '
            'scan was closed for memory pressure. Only global skip and invalid counters were printed for this run.',
            excerpt=stop.group(0))
    def batch(j):
        if j:
            m._mmap.madvise(mmap.MADV_DONTNEED)
            discard(a.file)
        return m[j]
    grade('stress_archive_0.025',.025,'archive',a.ref,list(range(14)),batch,meta,a.out)
    del m
    discard(a.file)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['file','log','ref','out','frozen']:p.add_argument('--'+k,required=True,type=Path)
    recover(p.parse_args())
