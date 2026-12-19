"""Whole-connection GoC GABA challenge with real postsynaptic locations.

Synchronous prescribed terminal arrivals isolate postsynaptic integration.
These trials neither identify the historical environment nor refit the graph.
"""
from pathlib import Path
import argparse
import time
import numpy as np
from protocol import GOC,GRC,SPEC,SIM,DT,STEPS
import network
from network import layer,bc,u,BinnedEventSequence,LocsetMask
import brainstate as bs
import jax
import dbbs_candidate,sparse_kinetics
from streams import write_result,summary

T=100.
STOP=170.
RECEPTORS=('GoCGABAAlpha1','DBBS2GoCGABA','DBBS2GoCGABADefault')


def select():
    with np.load(SPEC/'connectivity/golgi_to_golgi.npz') as f:
        links=f['cell_pairs']
        ends=f['compartment_pairs']
    m=links[:,0]!=links[:,1]
    cells,mult=np.unique(links[m],axis=0,return_counts=True)
    choices={}
    for p in (5,50,95):
        ix=np.argmin(abs(mult-np.percentile(mult,p)))
        pair=cells[ix]
        match=np.all(links==pair,axis=1)
        choices[f'q{p}']=(pair,ends[match])
    cells_self,n=np.unique(links[~m],axis=0,return_counts=True)
    pair=cells_self[np.argmin(abs(n-np.median(n)))]
    choices['self']=(pair,ends[np.all(links==pair,axis=1)])
    return choices,ends,links


def run(out,backend):
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    dev=jax.devices()[0]
    if dev.platform!=backend:raise RuntimeError(dev)
    start=time.perf_counter()
    selected,ends,links=select()
    cases=[('control','quiet','empty')]
    for k in RECEPTORS:
        for name in ('q5','q50','q95','self','one','branches'):
            for drive in ('single','pair10'):
                cases.append((k,name,drive))
    cells,morph=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:range(len(cases))},32.,-65.,fold_pf=True)
    go=cells[GOC]
    mapping=layer.build_morphology_mapping(SIM/'data/morphologies.hdf5','GolgiCell',morph[GOC])
    branch,pos=layer._locations(mapping,ends[:,1])
    use=links[:,0]!=links[:,1]
    partners=np.unique(links[use],axis=0)
    shared=np.unique(np.column_stack((links[use],branch[use])),axis=0)
    _,n=np.unique(shared[:,:2],axis=0,return_counts=True)
    result={'dt_ms':DT,'temperature_C':32,'device':dev.device_kind,'events_ms':[T,T+10],
            'partners_distinct':len(partners),'contacts_distinct_cells':int(use.sum()),
            'target_branches_per_pair':summary(n),'targets':{},'conditions':{}}
    table={}
    for name,(pair,points) in selected.items():
        b,x=layer._locations(mapping,points[:,1])
        table[name]=(b,x)
        result['targets'][name]=dict(ids=pair,contacts=len(points),post_branches=len(np.unique(b)),
            distinct_pre_compartments=len(np.unique(points[:,0])),distinct_post_compartments=len(np.unique(points[:,1])))
    b,x=table['q50']
    table['one']=(b[:1],x[:1])
    ub,ii=np.unique(b,return_index=True)
    table['branches']=(ub,x[ii])
    result['targets']['one']={'from':'q50','contacts':1}
    result['targets']['branches']={'from':'q50','contacts':len(ub)}
    net=bc.Network()
    source=BinnedEventSequence.from_times([np.array([T])*u.ms,np.array([T,T+10])*u.ms],dt_ms=DT,duration_ms=STOP)
    net.add_population('arrival',source)
    net.add_population(GOC,go)
    go.soma.record('soma_v',bc.observe.state('v'))
    inds={}
    for k in RECEPTORS:
        indexes=np.array([i for i,q in enumerate(cases) if q[0]==k])
        locs=[LocsetMask.from_columns(*table[cases[j][1]]) for j in indexes]
        go[indexes].place(locs,bc.mech.Synapse(k,name=k,temperature_celsius=32.))
    for k in RECEPTORS:
        ends=go.synapses[k]
        ii=np.asarray(ends.population_index)
        pre=np.array([int(cases[j][2]=='pair10') for j in ii])
        net.connect('arrive_'+k,source=source[pre],synapse=ends,delay=0.*u.ms)
        go.record(k,bc.observe.synapse(name=k).state('g'))
        inds[k]=ii
    print('ready',dev.device_kind,len(cases),time.perf_counter()-start,result['targets'],flush=True)
    r=net.run(dt=DT*u.ms,duration=STOP*u.ms)
    t=np.asarray(r.time.to_decimal(u.ms))
    assert len(t)==round(STOP*STEPS)
    y=np.asarray(r.samples[GOC]['soma_v'].values.to_decimal(u.mV)).reshape(len(t),len(cases))
    if not np.isfinite(y).all():raise ValueError('Invalid somatic voltage')
    np.testing.assert_allclose(y[t<T]-y[t<T,:1],0.,rtol=0.,atol=1.e-7)
    gtot=np.zeros_like(y)
    for k,ix in inds.items():
        g=np.asarray(r.samples[GOC][k].values.to_decimal(u.nS)).reshape(len(t),len(ix))
        if not np.isfinite(g).all():raise ValueError('Invalid conductance')
        for j in np.unique(ix):
            if (ix==j).sum()!=len(table[cases[j][1]][0]):raise ValueError('Lost contact')
            gtot[:,j]=g[:,ix==j].sum(axis=1)
    names=[]
    for j,(k,name,event) in enumerate(cases):
        lab='/'.join([k,name,event])
        names.append(lab)
        v=y[:,j]
        spikes=t[1:][(v[:-1]<-20)&(v[1:]>=-20)]
        first=spikes[spikes>T]
        if j==0:base=first
        # Only compare within the subthreshold interval before either trace spikes.
        stop=min(T+10.,min(first,default=STOP),min(base,default=STOP))
        ok=(t>=T)&(t<stop)&(v<-40.)&(y[:,0]<-40.)
        dv=(v-y[:,0])[ok]
        early=(t>=T)&(t<T+10)
        result['conditions'][lab]=dict(terminal_arrivals=event,pre_mV=float(v[int(T*STEPS)-1]),
            first_after_ms=first[0]-T if len(first) else None,post_spikes_ms=first-T,
            n_pre=int((spikes<T).sum()),
            peak_0_10_nS=float(gtot[early,j].max()),peak_nS=float(gtot[:,j].max()),
            integral_nS_ms=float(gtot[:,j].sum()*DT),
            subthreshold_min_delta_mV=float(dv.min()) if len(dv) else None,
            subthreshold_max_delta_mV=float(dv.max()) if len(dv) else None,
            subthreshold_samples=int(ok.sum()))
    result['wall_s']=time.perf_counter()-start
    write_result(out.with_suffix('.json'),result)
    np.savez_compressed(out.with_suffix('.npz'),time_ms=t,names=np.array(names),soma_mV=y,sum_nS=gtot)
    print('done',result['wall_s'],result['target_branches_per_pair'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','gpu'],default='cpu')
    a=p.parse_args()
    run(a.out,a.backend)
