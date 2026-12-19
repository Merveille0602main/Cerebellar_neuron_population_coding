"""Paired no-burst sensitivity for the amplified baseline under disinhibition.

Primary endpoints are unchanged. Compare only conditions with an identical
prefix and the twenty prescribed MF stimulus events as the sole input delta.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from protocol import MF,GRC,GOC,DT,BURST_IDS,BURST_MS,STIM,SEED,STEPS,SENSORY_END,plan,token,anatomy
from streams import write_result


def assert_inputs(stimulus,sham):
    if set(stimulus)!=set(sham):raise ValueError('Different fibers')
    expected=np.rint(np.asarray(BURST_MS)*STEPS).astype(np.int32)
    n=0
    for source in stimulus:
        x=np.asarray(stimulus[source])
        y=np.asarray(sham[source])
        if np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0):raise ValueError('Input collision')
        if not np.array_equal(np.sort(np.r_[y,expected] if source in BURST_IDS else y),x):
            raise ValueError('Non-stimulus event changed')
        n+=len(x)-len(y)
    if n!=20:raise ValueError('Incorrect event difference')
    return n


def schedules(seed):
    original=plan(seed,True)
    alt={k:v[v<SENSORY_END*STEPS] for k,v in plan(seed,False).items()}
    assert_inputs(original,alt)
    return original,alt


def outcome(x,y):
    x=np.asarray(x)
    y=np.asarray(y)
    if x.shape!=y.shape or not len(x):raise ValueError('Different cells')
    recruited=(x>0)&(y==0)
    prevented=(x==0)&(y>0)
    return dict(n=len(x),stimulated=int((x>0).sum()),without_stimulus=int((y>0).sum()),
        additional=int(recruited.sum()),prevented=int(prevented.sum()),both=int(((x>0)&(y>0)).sum()),
        net_change=int(recruited.sum()-prevented.sum()),spike_count_change=int(x.sum()-y.sum()))


def response(data,n):
    tick=data['gr_at']
    use=(tick>STIM*STEPS)&(tick<(STIM+40)*STEPS)&((data['gr_mask']&2)>0)
    return np.bincount(data['gr_ix'][use],minlength=n)


def blocks(root,arm,job):
    p=job/arm
    r=json.loads((p/'summary.json').read_text())
    source=root/arm/f'burst_{SEED}'
    base=json.loads((root/arm/'summary.json').read_text())
    if not base['sessions'][source.name]['complete'] or r['phase']!='complete' or r['arm']!=arm:
        raise ValueError('Incomplete data')
    if not r['all_prefix_identical'] or r['hashes']!=base['hashes']:raise ValueError('Version or prefix mismatch')
    pos,neg=schedules(SEED)
    primary=json.loads((source/'input.json').read_text())
    if r['stim_digest']!=token(pos) or primary['mf_hash']!=token(pos) or r['sham_digest']!=token(neg):
        raise ValueError('Input audit')
    if r['init_digest']!=primary['init_hash']:raise ValueError('Different direct initialization')
    _,d,_=anatomy()
    masks={'all':np.ones(len(d),bool),'driven':d>0,'undriven':d==0}
    target=p/'block_06000.npz'
    if hashlib.sha256(target.read_bytes()).hexdigest()!=r['sham_sha256']:raise ValueError('Damaged control')
    with np.load(source/'block_06000.npz') as a,np.load(target) as b:
        for z in (a,b):
            if int(z['a'])!=STIM or int(z['b'])!=STIM+100:raise ValueError('Different observation period')
        x,y=response(a,len(d)),response(b,len(d))
    return {k:outcome(x[m],y[m]) for k,m in masks.items()},r


def analyze(primary,root):
    a,r=blocks(primary,'control',root)
    b,s=blocks(primary,'no_grc_gaba',root)
    for key in ['hashes','source','sham_digest','stim_digest','init_digest','seed']:
        if r[key]!=s[key]:raise ValueError('Unmatched intervention')
    report={'control':a,'no_grc_gaba':b,'seed':r['seed'],'hashes':r['hashes'],
            'net_change_contrast':{k:b[k]['net_change']-a[k]['net_change'] for k in a}}
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',type=Path,required=True)
    p.add_argument('--sham',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results/counterfactual.json')
    a=p.parse_args()
    z=analyze(a.primary,a.sham)
    write_result(a.out,z)
    print(z['net_change_contrast'])
