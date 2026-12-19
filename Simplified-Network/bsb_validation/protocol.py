"""Paper and archive protocols. All input times are assigned before simulation."""
import hashlib
import json
from pathlib import Path
import numpy as np

SIM=Path(__file__).resolve().parents[1]
SPEC=SIM/'data/full-v2/spec'
GRC,GOC,MF,GL='granule_cell','golgi_cell','mossy_fibers','glomerulus'
BURST_IDS=(213,214,222,223)
INIT_IDS=(229,213,221,228,197,270,193,273)
BURST_MS=(6000.,6004.,6008.,6014.,6020.)
DT=.025
STEPS=40
WARM=5200
BG=5500
STIM=6000
END=9500
REST_INIT=200
REST_BG=4000
REST_END=8000
SENSORY_END=6500
SEED=318
# The 320 realization has two releases on the same MF in one grid interval.
# Preselect ten collision-free realizations from the inputs alone.
SEEDS=(318,319,321,322,323,324,325,326,327,328)
ARMS={'control':(True,()), 'no_gap':(False,()),
      'no_grc_gaba':(True,('golgi_to_granule',)), 'no_goc_inhibition':(False,('golgi_to_golgi',))}


def ids_for(pop, spec=SPEC):
    with np.load(spec/f'populations/{pop}.npz') as data:
        return np.sort(data['source_ids'].astype(np.int64))


def positions(pop,spec=SPEC):
    with np.load(spec/f'populations/{pop}.npz') as d:
        return d['positions_um'][np.argsort(d['source_ids'])]


def pairs(name,spec=SPEC):
    with np.load(spec/f'connectivity/{name}.npz') as d:
        return d['cell_pairs'].astype(np.int64)


def anatomy(spec=SPEC):
    gl=pairs('mossy_to_glomerulus',spec)
    aff=pairs('glomerulus_to_granule',spec)
    grc=ids_for(GRC,spec)
    points=positions(GRC,spec)
    inner=(points[:,0]>=10)&(points[:,0]<=290)&(points[:,2]>=10)&(points[:,2]<=190)
    activated=gl[np.isin(gl[:,0],BURST_IDS),1]
    post=aff[np.isin(aff[:,0],activated),1]
    drive=np.bincount(np.searchsorted(grc,post),minlength=len(grc))
    return activated,drive,inner


def poisson(seed,stream,ident,start,span,interval):
    # BSB 3.10.3 uses exponential draws until the end of the assigned
    # interval. Spawn independent, reproducible per-source random streams.
    state=np.random.SeedSequence([int(seed),int(stream),int(ident)]).generate_state(1)[0]
    rng=np.random.RandomState(state)
    t=float(start)
    while True:
        t+=float(rng.exponential())*interval
        if t>=start+span:
            return
        yield t


def plan(seed,stimulated,ids=None,*,archived_rest=False):
    if archived_rest and stimulated:raise ValueError('Burst in the oscillations protocol')
    init,bg,end=(REST_INIT,REST_BG,REST_END) if archived_rest else (WARM,BG,END)
    ids=ids_for(MF) if ids is None else ids
    runs={}
    for source in ids:
        i=int(source)
        ev=list(poisson(seed,0,i,init,60.,30.)) if i in INIT_IDS else []
        ev.extend(poisson(seed,1,i,bg,end-bg,250.))
        if stimulated and i in BURST_IDS:
            ev.extend(BURST_MS)
        ticks=np.floor(np.sort(ev)*STEPS+.5).astype(np.int32)
        ticks=ticks[ticks<(SENSORY_END if stimulated else end)*STEPS]
        if np.any(np.diff(ticks)<=0):
            raise ValueError(f'Duplicate MF bin at seed {seed} source {i}')
        runs[i]=ticks
    return runs


def token(schedule):
    return hashlib.sha256(json.dumps({k:v.tolist() for k,v in schedule.items()},sort_keys=True).encode()).hexdigest()


def direct_input(seed,ids,start=WARM):
    return {int(i):np.floor(np.array(list(poisson(seed,2,i,start,100.,5.)))*STEPS+.5).astype(np.int32)
            for i in ids}


def probe_members():
    grc=ids_for(GRC)
    _,drive,inner=anatomy()
    examples=[4144,20916,3096,17472,3141,14424,3089,20089,3068,31680,5987,6002,9272,17285,17372,
              24861,3764,3851,4075,3083,3114,3192,3074,3076,3109]
    return np.unique(np.concatenate([np.flatnonzero(np.isin(grc,examples)), *[
        np.flatnonzero(inner & (drive==d))[:10] for d in range(5)]]))


if __name__=='__main__':
    a,b,c=anatomy()
    print('gloms',len(a),'claws',np.bincount(b),'inner',np.bincount(b[c]))
    print('cells',[(k,len(ids_for(k))) for k in (MF,GL,GRC,GOC)])
    for seed in SEEDS:
        for stim in (False,True):
            try:
                p=plan(seed,stim)
                t=np.concatenate(list(p.values()))
                print(seed,stim,len(t),np.sum(t<BG*STEPS),token(p)[:12])
            except ValueError as exc:
                print(exc)
