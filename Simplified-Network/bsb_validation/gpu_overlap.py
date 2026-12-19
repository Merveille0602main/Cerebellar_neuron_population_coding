"""Check concurrent allocations from this experiment's own 15 s GPU traces.

Do not export hardware UUIDs. The machine-readable report contains time
bounds, counts, memory, utilization, Slurm job numbers and raw source hashes.
"""
from pathlib import Path
from datetime import datetime
import argparse,csv,hashlib,json
import numpy as np

JOBS={'control':(2007260,0),'no_gap':(2007258,1),
      'no_grc_gaba':(2007309,2),'no_goc_inhibition':(2006885,3)}
RESTARTED={**JOBS,'no_gap':(2007667,1),'no_goc_inhibition':(2007517,3)}


def read(file):
    ts=[]
    ids=set()
    memory=[]
    usage=[]
    with file.open() as f:
        for row in csv.reader(f):
            when,ident,mem,util=[s.strip() for s in row]
            if not ident.startswith('GPU-'):raise ValueError('Unrecognized hardware field')
            ids.add(ident)
            ts.append(datetime.strptime(when,'%Y/%m/%d %H:%M:%S.%f'))
            memory.append(int(mem))
            usage.append(float(util))
    t=np.array([(x-datetime(2000,1,1)).total_seconds() for x in ts])
    if len(t)<2 or np.any(np.diff(t)<=0) or np.diff(t).max()>30.1 or len(ids)!=1:
        raise ValueError('Incomplete or changing GPU trace')
    return next(iter(ids)),t,np.array(memory),np.array(usage),ts


def inspect(root,jobs=JOBS):
    result={}
    runs={}
    identifiers=set()
    for arm,(job,ix) in jobs.items():
        meta=json.loads((root/'results/bsb-2006764'/arm/'summary.json').read_text())
        if str(job) not in meta['prior_jobs']+[meta['job']] or meta['arm']!=arm:
            raise ValueError('Unexpected condition')
        if not meta['device'].endswith('RTX 5090'):raise ValueError('Wrong GPU type')
        path=root/'logs'/f'bsb-gpu-{job}-{ix}.csv'
        key,t,mem,util,wall=read(path)
        if key in identifiers:raise ValueError('Re-used device')
        identifiers.add(key)
        runs[arm]=(t,mem,util,wall)
        result[arm]=dict(job=job,index=ix,device=meta['device'],first=str(wall[0]),last=str(wall[-1]),
                         samples=len(t),max_gap_s=float(np.max(np.diff(t))),
                         log_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    begin=max(x[3][0] for x in runs.values())
    end=min(x[3][-1] for x in runs.values())
    length=(end-begin).total_seconds()
    if length<60:raise ValueError('Not enough overlap')
    epoch=(begin-datetime(2000,1,1)).total_seconds()
    # Full, non-overlapping 15 s windows. Each must have one or more samples
    # from each GPU. The high-utilization flag requires all its samples.
    n=int(length//15.)
    common=np.ones(n,bool)
    active=np.ones(n,bool)
    for arm,(t,m,u,wall) in runs.items():
        k=np.floor((t-epoch)/15.).astype(int)
        live=(k>=0)&(k<n)
        counts=np.bincount(k[live],minlength=n)
        common&=counts>0
        busy=live&(m>=1024)&(u>=90.)
        active&=np.bincount(k[busy],minlength=n)==counts
        result[arm].update(overlap_samples=int(live.sum()),max_device_memory_MiB=int(m[live].max()),
             median_device_memory_MiB=float(np.median(m[live])),median_gpu_percent=float(np.median(u[live])),
             samples_above_90_percent=int(np.count_nonzero(u[live]>=90)))
    return dict(zone='cluster local, UTC+08',start=str(begin),end=str(end),overlap_seconds=length,
        distinct_devices=len(identifiers),bin_seconds=15,whole_bins=n,all_sampled=int(common.sum()),
        all_sampled_high_utilization=int(np.sum(common&active)),conditions=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--restarted',action='store_true')
    a=p.parse_args()
    r=inspect(a.root,RESTARTED if a.restarted else JOBS)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(r['start'],r['end'],r['distinct_devices'],r['all_sampled'],r['all_sampled_high_utilization'])
