"""Independent schedule and readout for an effective-coupling sensitivity test."""
from pathlib import Path
import hashlib,json
import numpy as np
from protocol import (DT,STEPS,MF,GOC,SEED,WARM,BURST_MS,BG,STIM,ids_for,plan,token,direct_input)

# All three counterfactuals use the enhanced file's targets. The authors'
# original knockout has other targets. See the paired analysis in RECURRENCE.md.
TARGETS=(240,241,274,186)
STOP=8000
RESUMED=6500
ARMS4={'increased':('control',2.5),'control':('control',1.),'disabled':('no_gap',0.)}


def schedule(seed=SEED):
    table=plan(seed,False)
    for source in TARGETS:
        if source not in table:raise ValueError('Enhanced MF outside network')
    for ident,row in table.items():
        if ident in TARGETS:
            row=np.sort(np.r_[row,np.rint(np.asarray(BURST_MS)*STEPS).astype(np.int32)])
        row=row[row<STOP*STEPS]
        if np.any(np.diff(row)<=0) or np.any(row<WARM*STEPS):raise ValueError('Duplicate bin or premature input')
        table[ident]=row
    return table


def identity(name,base_hash,script_hash):
    arm,g=ARMS4[name]
    return dict(parent_hashes=base_hash,source=script_hash,protocol='paired_figure4',dt_ms=DT,
        arm=arm,condition=name,effective_g_nS=g,seed=SEED,targets=list(TARGETS),
        input_digest=token(schedule()),direct_digest=token(direct_input(SEED,ids_for(GOC),WARM)),
        stop_ms=STOP)


def read_run(folder):
    from streams import Events
    r=json.loads((folder/'summary.json').read_text())
    m=r['identity']
    assert r['phase']=='complete' and r['done_ms']==STOP
    if m!=identity(m['condition'],m['parent_hashes'],m['source']):raise ValueError('Changed protocol')
    if folder.name!=m['condition']:raise ValueError('Wrong treatment')
    g=m['effective_g_nS']
    if (r['model']['gap'] or {}).get('conductance_nS_per_contact',0.)!=g:raise ValueError('Gap setting')
    if r['model']['receptor_rows']!=623575:raise ValueError('Not full-v2')
    if g and r['model']['gap']['physical_contacts']!=1041:raise ValueError('Changed contact count')
    expected={str(k):v.tolist() for k,v in schedule().items()}
    table=json.loads((folder/'input.json').read_text())
    if expected!=table['mf_ticks'] or table['direct_ticks']!={str(k):v.tolist() for k,v in direct_input(SEED,ids_for(GOC),WARM).items()}:
        raise ValueError('Input mismatch')
    at=[]
    ix=[]
    n=len(ids_for(GOC))
    with np.load(folder/'members.npz') as z:np.testing.assert_array_equal(z[GOC],ids_for(GOC))
    prev=None
    for t in range(WARM,STOP,100):
        p=folder/f'block_{t:05d}.npz'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r['digests'][str(t)]:
            raise ValueError(f'Block checksum {t}')
        with np.load(p) as z:
            ticks=z['go_at']
            idx=z['go_ix']
            mask=z['go_mask']
            assert int(z['a'])==t and int(z['b'])==t+100
            if np.any((ticks<=t*STEPS)|(ticks>(t+100)*STEPS)) or np.any((idx<0)|(idx>=n)):raise ValueError('Bad index')
            if np.any(np.diff(ticks.astype(np.int64)*n+idx)<=0) or np.any((mask<1)|(mask>31)):
                raise ValueError('Repeated spike or invalid flags')
            keep=mask&2>0
            v=z['go_mV']
            assert v.shape==(100*STEPS,n) and np.isfinite(v).all()
            before=np.vstack([np.full(n,np.nan) if prev is None else prev,v[:-1]])
            prev=v[-1]
            flags=np.zeros_like(v,dtype=bool)
            flags[ticks[keep]-t*STEPS-1,idx[keep]]=True
            if np.any((flags!=((before<-20.)&(v>=-20.)))&np.isfinite(before)&(before!=-20.)&(v!=-20.)):
                raise ValueError('Voltage does not agree with spike times')
            at.append(ticks[keep])
            ix.append(idx[keep])
    e=Events(np.concatenate(ix),np.concatenate(at)/STEPS,n)
    tracks=[a[((a>BG)&(a<STIM))|((a>RESUMED)&(a<STOP))] for a in e.tracks()]
    return tracks,r


def analyze(root,out):
    from rhythm import uniform_control,synchrony
    from streams import write_result
    reference=None
    for name in ARMS4:
        tracks,r=read_run(root/name)
        key=r['identity']['parent_hashes'],r['identity']['source']
        if reference is None:reference=key
        if key!=reference:raise ValueError('Inconsistent model or source')
        data={}
        results=dict(identity=r['identity'],spikes_used=sum(map(len,tracks)),n=len(tracks),duration_ms=2000)
        for label,rows in [('observed',tracks),('uniform',uniform_control(tracks,2000,706))]:
            results[label],series=synchrony(rows)
            data.update({label+'_'+k:v for k,v in series.items()})
        write_result(out/f'fig4_{name}.json',results)
        np.savez_compressed(out/f'fig4_{name}.npz',**data)
        print(name,results['observed']['coincidence5'],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results/figure4')
    a=p.parse_args()
    print('schedule',token(schedule()))
    if a.root:analyze(a.root,a.out)
