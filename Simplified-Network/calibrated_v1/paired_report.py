"""Strict paired analysis of control and calibrated full-v2. No prefix treated as complete."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from protocol import SEEDS,ARMS,DT,GRC,GOC,STEPS,STIM,REST_BG,REST_END,anatomy,ids_for,positions
from streams import read_model,write_result
HERE=Path(__file__).resolve().parent


def meta(path):
    # On a resumed allocation the frozen writer briefly republishes the
    # session counters before repopulating model metadata. Never infer it.
    for _ in range(90):
        result=json.loads((path/'summary.json').read_text())
        if 'model' in result:return result
        if result.get('phase')!='building':raise ValueError('Missing model metadata')
        time.sleep(10)
    raise TimeoutError('Network build not yet published: '+str(path))


def validate(left,right):
    a,b=meta(left),meta(right)
    if left.resolve()==right.resolve():raise ValueError('Self comparison')
    for k in ('arm','seed_list','bits','dt_ms','chunk_ms','device','solver','jax','braincell','background_ms','event_bits_mV'):
        if a[k]!=b[k]:raise ValueError('Mismatch '+k)
    for k in ('source','runtime','spec','accelerator','gate_support','kinetics'):
        if a['hashes'][k]!=b['hashes'][k]:raise ValueError('Mismatch '+k)
    if 'calibration' in a['hashes'] or not b['hashes'].get('calibration'):
        raise ValueError('Expected untouched baseline and calibrated counterpart')
    for k in ('neurons','n_cv','receptor_rows','contacts','muted','startup_branches'):
        if a['model'][k]!=b['model'][k]:raise ValueError('Model mismatch '+k)
    if list(SEEDS)!=a['seed_list'] or DT!=a['dt_ms'] or a['bits']!=64:raise ValueError('Wrong run')
    if len(b['model']['startup_enabled_ids'])!=36:raise ValueError('Bad receiver eligibility')
    with np.load(left/'members.npz') as x,np.load(right/'members.npz') as y:
        if set(x.files)!=set(y.files):raise ValueError('Membership fields')
        for k in x.files:np.testing.assert_array_equal(x[k],y[k])
    return a,b


def events(root,name):
    meta(root)
    return read_model(root/name,threshold=-20,verify_trace=True)


def ticks(z):
    return np.column_stack((z.ix,np.rint(z.ms*STEPS).astype(int)))


def score(t,ref):
    rows=[np.sort(t[t[:,0]==i,1]) for i in range(70)]
    targets=[np.sort(ref[ref[:,0]==i,1]) for i in range(70)]
    errors=[(x[0]-y[0])*DT for x,y in zip(rows,targets) if len(x) and len(y)]
    paired=sum(len(np.intersect1d(x,y)) for x,y in zip(rows,targets))
    return dict(events=len(t),target_events=len(ref),same_tick=paired,
        same_count=sum(len(x)==len(y) for x,y in zip(rows,targets)),first_matched=len(errors),
        first_mae_ms=float(np.mean(np.abs(errors))) if errors else None,
        first_max_ms=float(np.max(np.abs(errors))) if errors else None)


def early(left,right,reference):
    a,b=validate(left,right)
    arm=a['arm']
    with np.load(reference) as z:target=z[arm]
    data={'arm':arm,'ms':200,'stage':'autonomous startup','calibration':b['hashes']['calibration']}
    for name,path in [('baseline',left),('calibrated',right)]:
        y=events(path,'quiet')
        if y[GRC].ms.size:raise RuntimeError('Unexpected granule spike before drive')
        data[name]=score(ticks(y[GOC]),target)
    write_result(right/'early.json',data)
    print('Paired 200ms',data,flush=True)
    return data


def rate(z,start,stop):
    return z.window(start,stop).counts()*(1000./(stop-start))


def rest(z):
    out={}
    for k in (GRC,GOC):
        f=rate(z[k],REST_BG,REST_END)
        w=z[k].window(REST_BG,REST_END)
        hist=np.histogram(w.ms,bins=np.arange(REST_BG,REST_END+1))[0]
        power=abs(np.fft.rfft((hist-hist.mean())*np.hanning(len(hist))))**2
        freq=np.fft.rfftfreq(len(hist),.001)
        theta=(freq>=4)&(freq<=12)
        out[k]=dict(mean_Hz=f.mean(),sd_Hz=f.std(),silent=int((f==0).sum()),
                    peak_4_12_Hz=freq[theta][np.argmax(power[theta])] if power[theta].sum()>0 else None,
                    fraction_4_12_of_1_100=power[theta].sum()/power[(freq>=1)&(freq<=100)].sum() if power[(freq>=1)&(freq<=100)].sum()>0 else None)
    return out


def burst(z):
    _,drive,inner=anatomy()
    d={}
    for k in (GRC,GOC):
        w=z[k].window(STIM,STIM+40)
        n=w.counts()
        lat=np.full(len(n),np.inf)
        np.minimum.at(lat,w.ix,w.ms-STIM)
        d[k]=dict(active=int((n>0).sum()),spikes=int(n.sum()),latency_ms=float(np.mean(lat[n>0])) if n.any() else None,
                  background_Hz=rate(z[k],STIM-500,STIM).mean())
        if k==GRC:
            d[k]['by_claws']={str(i):dict(n=int(m.sum()),active=int((n[m]>0).sum()),mean_count=n[m].mean())
                               for i in range(5) for m in [inner&(drive==i)]}
    return d


def compare_arm(left,right,require_all=False):
    a,b=validate(left,right)
    result={'arm':a['arm'],'baseline_hashes':a['hashes'],'calibrated_hashes':b['hashes'],
            'trials':{},'complete':False,'runs':[a['phase'],b['phase']]}
    if not all(x['sessions'].get('quiet',{}).get('complete') for x in (a,b)):
        if require_all:raise ValueError('Incomplete startup')
        return result
    result['early']=early(left,right,HERE/'target.npz')
    for session in ['rest','warm']+['burst_'+str(s) for s in SEEDS]:
        if session=='rest' and a['arm'] not in ('control','no_gap'):continue
        if not all(x['sessions'].get(session,{}).get('complete') for x in (a,b)):
            if require_all: raise ValueError('Incomplete '+session)
            continue
        if session!='warm':
            x,y=[(root/session/'input.json').read_bytes() for root in (left,right)]
            if x!=y:raise ValueError('External stimuli differ: '+session)
            result.setdefault('input_sha256',{})[session]=hashlib.sha256(x).hexdigest()
        x,y=[events(root,session) for root in (left,right)]
        if session=='warm':
            result['warm_200_2300']=[dict(spikes=int(z[GOC].window(200,2300).ms.size),
                silent=int((z[GOC].window(200,2300).counts()==0).sum())) for z in (x,y)]
            if a['arm']=='no_goc_inhibition':
                with np.load(HERE/'target.npz') as ref:goal=ref['pacemaker']*DT
                result['autonomy']=[]
                for root,z in zip((left,right),(x,y)):
                    tracks=[np.r_[s,t] for s,t in zip(events(root,'quiet')[GOC].tracks(),z[GOC].tracks())]
                    for track in tracks[1:]:np.testing.assert_array_equal(track,tracks[0])
                    n=min(len(tracks[0]),len(goal))
                    result['autonomy'].append(dict(count=len(tracks[0]),n=n,mae_ms=np.mean(abs(tracks[0][:n]-goal[:n])) if n else None))
        elif session=='rest':
            result['rest']={'baseline':rest(x),'calibrated':rest(y)}
        else:
            one,two=burst(x),burst(y)
            item=dict(baseline=one,calibrated=two)
            for k in (GRC,GOC):
                l,r=[z[k].window(STIM,STIM+40) for z in (x,y)]
                lc,rc=l.counts(),r.counts()
                both=(lc>0)&(rc>0)
                diff=[]
                for w in [l,r]:
                    first=np.full(w.n,np.inf)
                    np.minimum.at(first,w.ix,w.ms)
                    diff.append(first[both])
                item[k]=dict(delta_active=int((rc>0).sum()-(lc>0).sum()),delta_spikes=int(rc.sum()-lc.sum()),
                     same_count=int((lc==rc).sum()),active_both=int(both.sum()),
                     mean_paired_latency_delta_ms=float(np.mean(diff[1]-diff[0])) if both.any() else None)
            result['trials'][session]=item
    result['complete']=all(x['phase']=='complete' for x in (a,b)) and len(result['trials'])==len(SEEDS)
    if require_all and not result['complete']:raise ValueError('Incomplete arm')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('calibrated',type=Path)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--require-all',action='store_true')
    args=p.parse_args()
    out=args.calibrated/args.arm
    value=compare_arm(args.baseline/args.arm,out,args.require_all)
    write_result(out/'paired.json',value)
    print('paired complete',value['complete'],'trials',len(value['trials']))
