"""Identify candidate GoC to GoC conductances before external drive.

In the released no-gap run all 70 cells have the same voltage up to their
first discharge. Reconstruct one transmitter cell, read its axonal events,
then stimulate the anatomical postsynaptic sites on individual targets.
This is an open-loop test of the first volley. It cannot establish what
happens in the recurrent network after a second presynaptic spike.
"""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,time
import neuron
from neuron import h
import numpy as np
from historical_goc import load,section_types,setup,channels,DT
from streams import write_result

PILOT=[0,14,28,42,56,69]
GMAX={'native':918.807,'explicit':3200.}
GABA='glia__dbbs_mod_collection__GABA__0'
PARAMS=dict(U=.42,tau_facil=0.,tau_rec=38.7,tau_1=1.,Erev=-65.)
DELAY=1.


def cell(root):
    m,groups=load('asc',root/'GolgiCell.swc')
    detail=setup(groups,section_types(root/'golgi_cell_models.py'),True,channels())
    assert sum(s['nseg'] for s in detail.values())==317
    h.celsius=32.
    h.dt=DT
    h.secondorder=0
    h.CVode().active(0)
    return m


def remove(m):
    for sec in list(m.all):h.delete_section(sec=sec)


def transmitter(root):
    m=cell(root)
    events=[]
    for sec in [m.soma[0]]+list(m.axon):
        nc=h.NetCon(sec(.5)._ref_v,None,sec=sec)
        nc.threshold=-20.
        v=h.Vector()
        nc.record(v)
        events.append((nc,v))
    h.finitialize(-65.)
    for _ in range(40*40):h.fadvance()
    ticks=np.array([int(round(v[0]/DT)) if len(v) else -1 for _,v in events])
    assert ticks[0]==1161 and len(ticks)==76 and max(len(v) for _,v in events)==1
    remove(m)
    return ticks


def receiver(root,data,ticks,idx,gmax,place,group=True,mode='axon'):
    m=cell(root)
    r=data['links'][:,1]==idx
    dend,x=data['dend'][r],data['post_x'][r]
    if place=='center':x=np.full(len(x),.5)
    if mode=='axon':
        pre=ticks[1+data['axon'][r]]
    elif mode=='soma':
        pre=np.full(len(x),ticks[0])
    else:raise ValueError(mode)
    bins=np.array([m.dend[d].nseg for d in dend])
    if np.any((x<0)|(x>1)):raise ValueError('Unexpected arc length')
    seg=np.minimum(bins-1,(bins*x).astype(int))
    targets=[(int(a),int(b),int(c)) for a,b,c in zip(dend,seg,pre) if c>=0]
    clusters=Counter(targets).items() if group else [(t,1) for t in targets]
    syns=[]
    for (d,j,t),n in clusters:
        sec=m.dend[d]
        syn=getattr(h,GABA)(sec((j+.5)/sec.nseg))
        for k,v in PARAMS.items():setattr(syn,k,v)
        if gmax=='explicit':syn.gmaxA1=GMAX[gmax]
        assert syn.gmaxA1==GMAX[gmax]
        syn.gmax_factor=float(n)
        nc=h.NetCon(None,syn)
        nc.weight[0]=1.
        syns.append((syn,nc,t*DT+DELAY,n))
    v=h.Vector().record(m.soma[0](.5)._ref_v)
    ax=[h.Vector().record(s(.5)._ref_v) for s in m.axon]
    h.finitialize(-65.)
    for syn,nc,arrival,n in syns:
        assert syn.gmax_factor==n
        nc.event(arrival)
    for _ in range(90*40):h.fadvance()
    z=np.array(v).copy()
    assert z.shape==(3601,) and np.isfinite(z).all()
    first=[]
    for trace in ax:
        w=np.array(trace)
        up=np.flatnonzero((w[:-1]<-20)&(w[1:]>=-20))+1
        first.append(int(up[0]) if len(up) else -1)
    observed=data['voltages'][idx]
    err=z-observed
    a=err[1200:]
    meta=dict(id=idx,incoming=len(pre),activated=len(targets),receptors=len(syns),
              axon_first_tick_changes=int((np.array(first)!=ticks[1:]).sum()),
              first_delivery_ms=min((t for _,_,t,_ in syns),default=None),
              mae_30_90_mV=abs(a).mean(),rmse_30_90_mV=np.sqrt((a*a).mean()),
              max_30_90_mV=abs(a).max(),mae_first20_mV=abs(err[1:801]).mean(),
              end_mV=z[-1],observed_end_mV=observed[-1])
    remove(m)
    return meta,z


def process(root,out,ids,verify=False,mode='axon'):
    datafile=root/'go_contact.npz'
    with np.load(datafile) as z:data=dict(z)
    assert data['voltages'].shape==(70,3601) and len(data['links'])==181476
    ticks=transmitter(root)
    print('soma, axon ticks',ticks[0],np.unique(ticks[1:],return_counts=True),flush=True)
    key=hashlib.sha256(datafile.read_bytes()+Path(__file__).read_bytes()+neuron.__version__.encode()).hexdigest()
    cache=root/('volley_'+mode+'_'+key[:16])
    cache.mkdir(exist_ok=True)
    results=dict(neuron=neuron.__version__,temperature_C=32.,step_ms=DT,transmission_ms=DELAY,mode=mode,
                 fingerprint=key,params=PARAMS,conductance_pS=GMAX,ids=ids,pilot=PILOT,first_ticks=ticks,
                 conditions={})
    series={'ids':np.asarray(ids),'reference':data['voltages'][ids]}
    for place in ['center','arc']:
        for g in GMAX:results['conditions'][place+'_'+g]=[]
    for idx in ids:
        for condition,rows in results['conditions'].items():
            place,g=condition.split('_')
            path=cache/f'{idx}_{condition}.npz'
            if path.exists():
                with np.load(path) as d:
                    z=d['v']
                    meta=json.loads(str(d['meta']))
            else:
                t=time.monotonic()
                meta,z=receiver(root,data,ticks,idx,g,place,mode=mode)
                np.savez_compressed(path,v=z,meta=json.dumps(meta))
                print(idx,condition,'MAE',round(float(meta['mae_30_90_mV']),7),
                      'axon changes',meta['axon_first_tick_changes'],'seconds',round(time.monotonic()-t,2),flush=True)
            if verify and idx==0 and condition=='center_native':
                detail,plain=receiver(root,data,ticks,idx,g,place,group=False,mode=mode)
                diff=float(abs(plain-z).max())
                print('grouped vs one receptor per contact',diff,flush=True)
                assert diff<1.e-7
                results['uncompressed_check']=dict(id=idx,condition=condition,
                    contacts=detail['receptors'],groups=meta['receptors'],max_mV=diff)
            rows.append(meta)
            series.setdefault(condition,[]).append(z)
    results['scores']={}
    for condition,rows in results['conditions'].items():
        a=np.array(series[condition])[:,1200:]
        b=series['reference'][:,1200:]
        ids_other=np.flatnonzero(~np.isin(ids,PILOT))
        stats={}
        for name,ii in [('all',np.arange(len(ids))),('other',ids_other)]:
            if len(ii)==0:continue
            u,v=a[ii],b[ii]
            gap=u-v
            uc=u-u.mean(axis=0)
            vc=v-v.mean(axis=0)
            denom=np.sqrt((uc**2).sum()*(vc**2).sum())
            stats[name]=dict(n=len(ii),mae_mV=abs(gap).mean(),rmse_mV=np.sqrt((gap**2).mean()),
                             max_mV=abs(gap).max(),spatial_r=float((uc*vc).sum()/denom) if denom>0 else None,
                             spatial_rmse_mV=np.sqrt(((uc-vc)**2).mean()))
        results['scores'][condition]=stats
    print(results['scores'],flush=True)
    write_result(out.with_suffix('.json'),results)
    np.savez_compressed(out.with_suffix('.npz'),**{k:np.asarray(v) for k,v in series.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--all',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--mode',choices=['axon','soma'],default='axon')
    a=p.parse_args()
    process(a.root,a.out,list(range(70)) if a.all else PILOT,a.verify,a.mode)
