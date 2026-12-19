"""Test the inferred GoC model beyond the first 200 ms used for identification.

The early 1.2 s of the standard sensory archive contains no ongoing MF,
granule or direct inputs. Read the reference once with the analysis environment.
Simulate without access to reference voltages until the run is over.
"""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
from protocol import DT,STEPS,GOC,GRC,MF,SIM,ids_for
from streams import read_author,write_result

END=1200
REF=SIM/'runs/bsb_reference/events'


def prepare(cache,out):
    import h5py
    from author_data import descriptor
    source='sensory_burst_control'
    ev,meta=read_author(REF/(source+'.npz'))
    desc=descriptor(7235095,source+'.hdf5')
    file=cache/desc['key']
    if not meta['whole_hash_verified'] or desc['checksum']!=meta['published_checksum']:
        raise ValueError('Missing source validation')
    with file.open('rb') as fp:
        if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=desc['checksum']:raise ValueError('Changed source')
    cfg=next(iter(meta['config']['simulations'].values()))
    if (cfg['resolution']!=DT or 'gap_goc' not in cfg['connection_models']
        or 'golgi_to_golgi' not in cfg['connection_models']):raise ValueError('Wrong reference network')
    for k in ('initial','initial_mf','background'):
        if cfg['devices'][k]['parameters']['start']<=END:raise ValueError('Stimulated initial segment')
    for k in (GRC,MF):
        if np.any(ev[k].ms<=END):raise ValueError('Unexpected upstream event')
    with h5py.File(file,'r') as h:
        target=[]
        for i in ids_for(GOC):
            data=h['recorders/soma_voltages'][str(i)]
            if int(data.attrs['cell_id'])!=i:raise ValueError('Wrong neuron')
            target.append(np.asarray(data[:END*STEPS+1]).reshape(-1))
    v=np.stack(target)
    if v.shape!=(70,END*STEPS+1) or not np.isfinite(v).all():raise ValueError('Incomplete traces')
    for a,b in zip(train_ticks(v),ev[GOC].tracks(),strict=True):
        np.testing.assert_array_equal(a,np.rint(b[b<END+DT/2]/DT).astype(int))
    np.savez_compressed(out,voltages=v,md5=desc['checksum'],source=source)
    print('verified',v.shape,sum(map(len,train_ticks(v))),flush=True)


def train_ticks(v):
    return [np.flatnonzero((x[:-1]<-20)&(x[1:]>=-20))+1 for x in v]


def nearby(x,y,tolerance):
    # Maximum-cardinality chronological matching. Count each event once.
    i=j=n=0
    while i<len(x) and j<len(y):
        if x[i]<y[j]-tolerance:i+=1
        elif y[j]<x[i]-tolerance:j+=1
        else:
            i+=1
            j+=1
            n+=1
    return n


def window(v,ref,a,b):
    i,j=a*STEPS,b*STEPS
    x=train_ticks(v[:,i:j+1])
    y=train_ticks(ref[:,i:j+1])
    m=np.array(list(map(len,x)))
    n=np.array(list(map(len,y)))
    if len(x)!=70 or len(y)!=70:raise ValueError('Cell mismatch')
    diff=abs(v[:,i+1:j+1]-ref[:,i+1:j+1])
    out={'model':int(m.sum()),'reference':int(n.sum()),'cells_equal_counts':int((m==n).sum()),
         'cell_rate_Hz':[float(z.mean()*1000/(b-a)) for z in (m,n)],
         'cell_SD_Hz':[float(z.std()*1000/(b-a)) for z in (m,n)],
         'cell_counts':[m.tolist(),n.tolist()],'MAE_mV':diff.mean(),'q99_mV':np.quantile(diff,.99),
         'max_mV':diff.max(),'matches_ms':{}}
    for tolerance in [0,.025,.1,.25,1,5]:
        count=sum(nearby(s,t,round(tolerance*STEPS)) for s,t in zip(x,y,strict=True))
        out['matches_ms'][str(tolerance)]=dict(count=count,f1=2*count/(int(m.sum()+n.sum())) if m.sum()+n.sum() else None)
    return out


def run(root,target,out):
    import neuron
    from neuron import h
    from go_recurrent import inhibition,couple,cell
    start=time.monotonic()
    with np.load(root/'go_contact.npz') as z:chem={k:z[k] for k in ('links','axon','dend')}
    with np.load(root/'go_gap.npz') as z:physical={k:z[k] for k in ('members','gap_dend','gap_x')}
    pc=h.ParallelContext()
    if pc.nhost()!=1:raise ValueError('Expected single process')
    cells=[cell(root) for _ in range(70)]
    if len(list(h.allsec()))!=70*227:raise ValueError('Morphology')
    syns=inhibition(cells,chem)
    gaps,ng=couple(pc,cells,physical,'center')
    if len(syns)!=49182 or len(gaps)!=2082:raise ValueError('Contact grouping')
    soma=[h.Vector().record(m.soma[0](.5)._ref_v) for m in cells]
    pc.set_maxstep(1.)
    h.finitialize(-65.)
    if abs(h.dt-DT)>1.e-12 or abs(h.celsius-32.)>1.e-12:raise ValueError('Time or temperature')
    for ms in range(1,END+1):
        for _ in range(STEPS):h.fadvance()
        if ms==1 or ms%100==0:
            if max(abs(g.vgap-src.v) for g,src in gaps)>1.e-8:raise RuntimeError('Coupling transfer')
            print('quiet GoC',ms,'ms',round(time.monotonic()-start,2),'s',flush=True)
    v=np.stack([np.array(s) for s in soma])
    if not np.isfinite(v).all():raise FloatingPointError('Nonfinite soma')
    with np.load(target) as z:
        ref=z['voltages']
        source=str(z['source'])
        md5=str(z['md5'])
    if v.shape!=ref.shape or v.shape!=(70,END*STEPS+1):raise ValueError('Voltage shape')
    np.savez_compressed(out.with_suffix('.npz'),model=v,reference=ref)
    study=dict(md5=md5,source=source,temperature_C=h.celsius,dt_ms=h.dt,method='NEURON closed loop',
        neuron=neuron.__version__,gap_sources=ng,n_cells=70,chemical_contacts=181476,elapsed_s=time.monotonic()-start,
        sha256={k.name:hashlib.sha256(k.read_bytes()).hexdigest() for k in
        [Path(__file__),Path(__file__).with_name('go_recurrent.py'),root/'go_gap.npz',root/'go_contact.npz',target]},
        windows={f'{a}_{b}':window(v,ref,a,b) for a,b in
                 [(0,200),(200,400),(400,600),(600,800),(800,1000),(1000,1200),(200,1200),(0,1200)]})
    write_result(out.with_suffix('.json'),study)
    print(study['windows']['200_1200']['matches_ms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path)
    p.add_argument('--root',type=Path)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.cache:prepare(a.cache,a.target)
    else:
        if not (a.root and a.out):p.error('Need an existing target and output location')
        run(a.root,a.target,a.out)
