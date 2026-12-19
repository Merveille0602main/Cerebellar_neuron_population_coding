"""Common readout of original HDF5 extracts and our independent BrainCell trials."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json
import numpy as np
from protocol import (MF,GRC,GOC,DT,STEPS,SEED,SEEDS,ARMS,END,WARM,STIM,BG,
                      SENSORY_END,REST_INIT,REST_END,ids_for,plan,token,direct_input,probe_members)

N={p:len(ids_for(p)) for p in (MF,GRC,GOC)}
BITS={-20:2,-10:4,0:1,10:8}
KEYS={GRC:'gr',GOC:'go'}


@dataclass
class Events:
    ix: np.ndarray
    ms: np.ndarray
    n: int

    def __post_init__(self):
        if self.ix.shape!=self.ms.shape or self.ms.ndim!=1 or self.ix.dtype.kind not in 'ui':
            raise ValueError('Unequal ID and spike shapes')
        if not np.isfinite(self.ms).all() or np.any((self.ix<0)|(self.ix>=self.n)):
            raise ValueError('Invalid events')

    def window(self,start,end,open_left=True):
        mask=((self.ms>start) if open_left else (self.ms>=start))&(self.ms<end)
        return Events(self.ix[mask],self.ms[mask],self.n)

    def counts(self):
        return np.bincount(self.ix,minlength=self.n)

    def tracks(self):
        ix=np.lexsort((self.ms,self.ix))
        return np.split(self.ms[ix],np.cumsum(self.counts())[:-1])

    def first(self,onset):
        result=np.full(self.n,np.inf)
        np.minimum.at(result,self.ix,self.ms-onset)
        return result


def read_author(path):
    with path.open('rb') as h:
        md=hashlib.file_digest(h,'sha256').hexdigest()
    meta=json.loads(path.with_suffix('.json').read_text())
    if md!=meta['output_sha256']:
        raise ValueError(f'Damaged extract {path}')
    events={}
    with np.load(path,allow_pickle=False) as z:
        for pop in (MF,GRC,GOC):
            if pop+'_ids' not in z: continue
            np.testing.assert_array_equal(z[pop+'_ids'],ids_for(pop))
            events[pop]=Events(z[pop+'_index'],z[pop+'_ms'],N[pop])
    return events,meta


def from_plan(schedule):
    ids=ids_for(MF)
    if set(schedule)!=set(ids): raise ValueError("Missing MF IDs")
    trains=[schedule[i] for i in ids]
    return Events(np.repeat(np.arange(len(ids)),[len(t) for t in trains]),
                  np.concatenate(trains).astype(float)/STEPS,len(ids))


def read_model(folder,threshold=-20,verify_trace=False):
    return _read_model(folder,threshold,verify_trace,False)


def read_rest_prefix(folder):
    """Only for explicitly interim readouts. Use exactly the logged prefix."""
    if folder.name!='rest':raise ValueError('Requires the rest timeline')
    return _read_model(folder,-20,True,True)


def _read_model(folder,threshold,verify_trace,prefix):
    bit=BITS[threshold]
    meta=json.loads((folder.parent/'summary.json').read_text())
    summary=meta['sessions'][folder.name]
    if not prefix and not summary.get('complete'):
        raise RuntimeError(f'Incomplete session {folder}')
    if meta['dt_ms']!=DT or meta['bits']!=64:
        raise ValueError('Not the prespecified numerical condition')
    arm=meta['arm']
    if ARMS[arm]!=(bool(meta['model']['gap']),tuple(meta['model']['muted'])):
        raise ValueError('Incorrect ablation')
    if meta['model']['receptor_rows']!=623575:
        raise ValueError('Not full-v2')
    with np.load(folder.parent/'members.npz') as ids:
        for k in N:
            np.testing.assert_array_equal(ids[k],ids_for(k))
        probes=ids['probes']
        np.testing.assert_array_equal(probes,probe_members())
    start,stop=summary['from'],summary['to']
    stim=summary['stimulated']
    if folder.name not in ('quiet','warm'):
        if (start,stop)!=((WARM,SENSORY_END) if stim else (REST_INIT,REST_END)):
            raise ValueError('Unexpected duration')
        if folder.name!=('burst_'+str(summary['seed']) if stim else 'rest'):
            raise ValueError('Mislabeled protocol')
        inp=json.loads((folder/'input.json').read_text())
        p=plan(summary['seed'],stim,archived_rest=not stim)
        if inp['mf_hash']!=token(p) or inp['mf_ticks']!={str(i):a.tolist() for i,a in p.items()}:
            raise ValueError('Incorrect mossy-fiber input')
        direct=direct_input(summary['seed'],ids_for(GOC),WARM if stim else REST_INIT)
        if meta['model'].get('startup_policy')=='apical':
            sites=json.loads(Path(__file__).with_name('initial_sites.json').read_text())
            if (meta['model']['startup_enabled_ids']!=sites['eligible_ids'] or
                meta['model']['startup_branches']!=sites['drawn'] or meta['hashes']['startup']!='apical'):
                raise ValueError('Changed apical mask')
            for i in sites['basal_draw_ids']:direct[i]=np.empty(0,dtype=np.int32)
        if inp['init_hash']!=token(direct) or inp['direct_ticks']!={str(i):a.tolist() for i,a in direct.items()}:
            raise ValueError('Incorrect direct initialization')
        mf=from_plan(p)
    else:
        mf=Events(np.empty(0,int),np.empty(0),N[MF])
    sets={GRC:[],GOC:[]}
    previous={}
    counted=[0,0]
    files=sorted(folder.glob('block_*.npz'))
    if prefix:
        if not start<summary['done_ms']<=stop or summary['done_ms']%100:
            raise ValueError('Invalid prefix length')
        stop=summary['done_ms']
        # A synchronized extra block might have arrived after summary.json.
        files=[f for f in files if int(f.stem.split('_')[1])<stop]
        mf=mf.window(start,stop,False)
    if [file.name for file in files]!=[f'block_{t:05d}.npz' for t in range(start,stop,100)]:
        raise ValueError('Incomplete timeline')
    for t,file in zip(range(start,stop,100),files,strict=True):
        with np.load(file,allow_pickle=False) as z:
            a,b,every=map(int,(z['a'],z['b'],z['every']))
            if folder.name not in ('quiet','warm') and every!=1:
                raise ValueError('Unexpected decimation in a physiological record')
            if a!=t or b!=min(t+100,stop):
                raise ValueError('Noncontiguous record')
            for n,(pop,key) in enumerate(KEYS.items()):
                ticks,idx,mask=[z[key+'_'+suffix] for suffix in ('at','ix','mask')]
                if ticks.shape!=idx.shape or ticks.shape!=mask.shape or np.any((ticks<=a*STEPS)|(ticks>b*STEPS)):
                    raise ValueError('Invalid event time')
                if np.any(idx<0) or np.any(idx>=N[pop]) or np.any(mask>31) or np.any(mask==0):
                    raise ValueError('Invalid event fields')
                if np.any(np.diff(ticks.astype(np.int64)*N[pop]+idx)<=0):
                    raise ValueError('Duplicate or unordered event')
                counted[n]+=int(np.sum((mask&2)>0))
                keep=mask&bit>0
                sets[pop].append((idx[keep],ticks[keep]))
                if verify_trace and every==1:
                    v=z[key+'_mV'].astype(np.float64)
                    selected=probes if pop==GRC else np.arange(N[pop])
                    if v.shape!=((b-a)*STEPS,len(selected)) or not np.isfinite(v).all():
                        raise ValueError('Missing or invalid voltage')
                    # The saved trace is float32; near-threshold endpoint ties
                    # in it cannot independently resolve a float64 crossing.
                    prev=np.vstack([previous.get(pop,np.full(v.shape[1],np.nan)),v[:-1]])
                    previous[pop]=v[-1]
                    select=keep&np.isin(idx,selected)
                    reported=np.zeros_like(v,bool)
                    reported[ticks[select]-a*STEPS-1,np.searchsorted(selected,idx[select])]=True
                    certain=np.isfinite(prev)&(prev!=threshold)&(v!=threshold)
                    if np.any(certain&(reported!=((prev<threshold)&(v>=threshold)))):
                        raise ValueError(f'Voltage mismatch in {file}, {pop}')
    if counted!=summary['spikes_m20']:
        raise ValueError('Spikes do not match run log')
    result={MF:mf}
    for pop,blocks in sets.items():
        idx,at=map(np.concatenate,zip(*blocks))
        result[pop]=Events(idx,at.astype(float)/STEPS,N[pop])
    return result


def summary(y):
    a=np.asarray(y,dtype=float)
    return dict(mean=float(np.mean(a)),SD=float(np.std(a)),n=len(a)) if len(a) else dict(mean=None,SD=None,n=0)


def rates(events,start,end):
    r={}
    for pop,e in events.items():
        y=e.window(start,end).counts()
        x=y*(1000/(end-start))
        r[pop]=dict(**summary(x),total=int(y.sum()),silent=int((x==0).sum()),
                    median=float(np.median(x)),p95=float(np.quantile(x,.95)))
    return r


def write_result(out,data):
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(str(type(x)))
    txt=json.dumps(data,ensure_ascii=False,allow_nan=False,default=convert,indent=2)+'\n'
    temp=out.with_suffix('.tmp')
    temp.write_text(txt,encoding='utf8')
    temp.replace(out)
