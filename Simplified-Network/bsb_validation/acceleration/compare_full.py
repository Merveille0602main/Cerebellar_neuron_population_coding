"""Compare an archived reference with an accelerated full-v2 prelude."""
import argparse,json,hashlib
from zipfile import ZipFile
from pathlib import Path
import numpy as np


def compare(x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise AssertionError('Shape, dtype or non-finite sample')
    err=x.astype(np.float64)-y.astype(np.float64)
    return dict(n=err.size,changed=int(np.count_nonzero(err)),max_abs=float(np.max(abs(err),initial=0)),
                rms=float(np.sqrt(np.mean(err**2))) if err.size else 0.)


def state(z,info,key):
    found=[(i,a,b) for i,(label,a,b) in enumerate(info['members']) if label==key]
    (i,digest,repeated),=found
    raw=z.read(str(i))
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('State digest mismatch')
    (shape,dtype),=info['layout'][key][2]
    a=np.frombuffer(raw,dtype=dtype)
    if repeated:return np.broadcast_to(a.reshape((1,*shape[1:])),shape)
    return a.reshape(shape)


def check_snapshots(a,b):
    with ZipFile(a/'quiet.zip') as az, ZipFile(b/'quiet.zip') as bz:
        ma,mb=[json.loads(z.read('index.json')) for z in (az,bz)]
        for m in (ma,mb):
            if m['progress']['label']!='quiet' or m['progress']['part']['done_ms']!=200:
                raise ValueError('Incorrect quiet endpoint')
        keys=[k for k in ma['layout'] if k.endswith('/V') or (k.endswith('/Ci') and '/ca' in k)]
        for k in ('pop/golgi_cell/V','pop/granule_cell/V','pop/granule_cell/ion_channels/ca/Ci'):
            if k not in keys:raise KeyError(k)
        out={}
        for k in keys:
            if ma['layout'][k]!=mb['layout'][k]:raise ValueError('Layout mismatch '+k)
            out[k]=compare(state(az,ma,k),state(bz,mb,k))
        return out


def run(a,b,checkpoints=True,until=300):
    if until<300 or until%100:raise ValueError('Compare at least 300 ms, in complete blocks')
    meta=[json.loads((p/'summary.json').read_text()) for p in (a,b)]
    r,c=meta
    for k in ('device','arm','dt_ms','bits','solver','chunk_ms','braincell','jax','event_bits_mV'):
        if r[k]!=c[k]:raise ValueError('Versions differ '+k)
    if r['arm']!='control' or r['bits']!=64 or r['dt_ms']!=.025 or c['hashes'].get('startup','baseline')!='baseline':
        raise ValueError('Wrong condition')
    for k,v in r['hashes'].items():
        if v!=c['hashes'][k]:raise ValueError('Source or network identity mismatch '+k)
    for k,v in r['model'].items():
        if v!=c['model'][k]:raise ValueError('Different circuit '+k)
    with np.load(a/'members.npz') as x,np.load(b/'members.npz') as y:
        if sorted(x.files)!=sorted(y.files):raise AssertionError('Missing IDs')
        for k in x.files:np.testing.assert_array_equal(x[k],y[k])
    if (a/'rest/input.json').read_bytes()!=(b/'rest/input.json').read_bytes():raise ValueError('Different schedules')
    if any(m['sessions']['rest']['done_ms']<until for m in meta):raise ValueError('Incomplete data')
    out={'candidate_version':c['hashes'],'version':r['hashes'],'until_ms':until,
         'jobs':[m['prior_jobs']+[m['job']] for m in meta],'device':c['device'],
         'peak_GiB':[m['allocator_peak_GiB'] for m in meta],'blocks':{},'all_events_exact':True}
    elapsed=[]
    for ms in range(0,until,100):
        section='quiet' if ms<200 else 'rest'
        key=f'{section}/block_{ms:05d}.npz'
        ix=ms//100-(2 if ms>=200 else 0)
        clocks=[m['sessions'][section]['times_s'][ix] for m in meta]
        if ms>0:elapsed.append(clocks)
        v={'wall_s':clocks}
        with np.load(a/key) as x,np.load(b/key) as y:
            for k in ('a','b','every'):np.testing.assert_array_equal(x[k],y[k])
            for cell in ('gr','go'):
                fields=['at','ix','mask']
                ident=all(np.array_equal(x[cell+'_'+k],y[cell+'_'+k]) for k in fields)
                out['all_events_exact'] &= ident
                row={'all_threshold_events_exact':ident,'voltage_mV':compare(x[cell+'_mV'],y[cell+'_mV'])}
                row['total_events']={str(th):[int(((z[cell+'_mask']&bit)!=0).sum()) for z in (x,y)]
                                     for bit,th in [(1,0),(2,-20),(4,-10),(8,10),(16,'mismatch')]}
                v[cell]=row
        out['blocks'][str(ms)]=v
    out['steady_s_per_100ms']=np.mean(elapsed,axis=0).tolist()
    out['speed_ratio']=out['steady_s_per_100ms'][0]/out['steady_s_per_100ms'][1]
    if checkpoints:out['at_200ms']=check_snapshots(a,b)
    out['max_mV']=max(v[k]['voltage_mV']['max_abs'] for v in out['blocks'].values() for k in ('gr','go'))
    # Engineering gate for a short prelude only, not biological equivalence.
    close=out['all_events_exact'] and out['max_mV']<1.e-3
    if checkpoints:
        close &= all(v['max_abs']<(1.e-5 if k.endswith('/V') else 1.e-8) for k,v in out['at_200ms'].items())
    out['short_prelude_check']=close
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--skip-state',action='store_true')
    p.add_argument('--until',type=int,default=300)
    args=p.parse_args()
    result=run(args.reference,args.candidate,not args.skip_state,args.until)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print({k:result[k] for k in ('all_events_exact','max_mV','steady_s_per_100ms','speed_ratio','short_prelude_check')})
    if not result['short_prelude_check']:raise SystemExit(1)
