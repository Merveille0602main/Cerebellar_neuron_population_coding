"""Recompute calibration evidence directly from saved traces. No reference changes."""
from pathlib import Path
import argparse
import numpy as np
import json,hashlib,sys

D=Path(__file__).resolve().parent
Q=D.parent/'bsb_validation'
R=D/'results'
SOLO=Q/'results/mechanism/solo'
sys.path.insert(0,str(Q))
from protocol import GOC,DT,SEEDS,ARMS,plan,token,ids_for,pairs,BURST_IDS
from paired_report import score,events,ticks
from go_trace import compare
from streams import write_result


def audit_stages():
    records={}
    for p in [D/'SHA256SUMS',D/'study.sha256']:
        for row in p.read_text().splitlines():
            digest,name=row.split()
            src=D/name if (D/name).exists() else Q/name
            if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Release mismatch: '+name)
    root=D.parent/'evidence/bsb-2006764'
    with np.load(D/'target.npz') as ref:
        for arm in ARMS:
            z=events(root/arm,'quiet')
            records[arm]=score(ticks(z[GOC]),ref[arm])
    schedule={}
    for seed in SEEDS:
        burst=plan(seed,True)
        bg=plan(seed,False)
        for m,t in burst.items():
            timestamps=bg[m][bg[m]<6500*40]
            if m in BURST_IDS:timestamps=np.sort(np.r_[timestamps,[240000,240160,240320,240560,240800]])
            np.testing.assert_array_equal(t,timestamps)
        schedule[seed]=token(burst)
    if len(set(schedule.values()))!=10:raise ValueError('Unexpected schedules')
    mfgl=pairs('mossy_to_glomerulus')
    target=mfgl[np.isin(mfgl[:,0],BURST_IDS),1]
    extra={k:int(np.isin(pairs('glomerulus_to_'+k)[:,0],target).sum()) for k in ['granule','golgi']}
    return dict(reference_startup=records,sensory_hashes=schedule,stimulated_glomeruli=len(target),
                stimulated_contacts=extra,extra_receiver_rows=sum(extra.values())*2)


def pace():
    z=json.loads((R/'pace1.json').read_text())
    if z['simulated_ms']!=5200:raise ValueError('Partial pacemaker trial')
    with np.load(R/'pace1.npz') as f:v=f['soma_mV']
    if len(v)!=208001 or not np.isfinite(v).all():raise ValueError('Incomplete autonomous sweep')
    spikes=(1+np.flatnonzero((v[:-1]<-20)&(v[1:]>=-20)))*DT
    np.testing.assert_array_equal(spikes,z['model_ms'])
    nrn=json.loads((SOLO/'pacemaker_neuron.json').read_text())
    result={}
    for name,x in [('baseline','baseline'),('initial_corrections','corrected'),
                   ('calibrated',None),('independent_NEURON','neuron')]:
        y=np.array(json.loads((SOLO/f'pacemaker_{x}.json').read_text())['model']['times_ms']) if x else spikes
        d=dict(count=len(y),last10_isi_ms=np.diff(y)[-10:].mean())
        for tag,ref in [('author',nrn['author']),('neuron',nrn['model'])]:
            a=np.array(ref['times_ms'])
            n=min(len(a),len(y))
            delta=y[:n]-a[:n]
            d[tag]=dict(n=n,mae_ms=abs(delta).mean(),max_ms=abs(delta).max(),
                        same_tick=int((abs(delta)<1e-7).sum()),last_ms=delta[-1])
        result[name]=d
    return result


def recurrent(name,control):
    with np.load(SOLO/f'coupled_{control}_200.npz') as z:
        ref=z['author']
        nrn=z['model']
    with np.load(R/(name+'.npz')) as z:v=z['v']
    if v.shape!=(70,8001):raise ValueError('Invalid shape')
    out={}
    for src,x in [('author',ref),('NEURON',nrn)]:
        obs=compare(v,x)
        for key in ['first_self','first_author']:obs.pop(key)
        def spike(a):return np.flatnonzero((a[:-1]<-20)&(a[1:]>=-20))+1
        d=[]
        for i in range(70):
            a,b=spike(v[i]),spike(x[i])
            if len(a)==len(b):d.extend((a[1:]-b[1:])*DT)
        if d:
            amt=np.array(d)
            obs['subsequent_same_count_cells']=dict(n=len(d),signed_mean_ms=amt.mean(),
                mae_ms=abs(amt).mean(),maximum_ms=abs(amt).max(),same_tick=int((amt==0).sum()))
        out[src]=obs
    return out


def clamp():
    data={}
    folder=D.parent/'evidence/bsb_checks'
    for dt in ('0.025','0.0125'):
        result={}
        with np.load(folder/f'nrn_{dt}.npz') as a,np.load(folder/f'braincell_{dt}.npz') as b:
            for j,kind in enumerate(('single','pair10','burst','triplet')):
                current=a['go_go_default_g_'+kind+'_i'][1:]*1000.
                test=b['go_go_default_g'][:,j]
                result[kind]=[np.sqrt(np.mean((current-np.r_[np.zeros(k),test[:len(test)-k]])**2)) for k in (0,1,2)]
        data[dt]=result
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    data=dict(input_checks=audit_stages(),pacemaker=pace(),go_go_clamp_RMSE_pA_delays_0_1_2_steps=clamp())
    for tag,gap in [('recurrent1','center'),('no_gap','none'),('phase','center'),('phase_no_gap','none')]:
        if (R/(tag+'.npz')).is_file():
            data[tag]=recurrent(tag,gap)
            obs=data[tag]['author']
            print(tag,obs['model_events'],obs['same_tick'],obs['identical_counts'],obs.get('subsequent_same_count_cells'))
    print('Autonomous',data['pacemaker']['calibrated'])
    print('Additional receiver states on existing sites',data['input_checks']['extra_receiver_rows'])
    if args.save:write_result(R/'audit.json',data)
