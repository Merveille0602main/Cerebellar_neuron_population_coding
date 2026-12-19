"""Sensitivity to soma-to-axon timing in the tracked GrC replay.

Use the existing NEURON first-volley measurement, independent of the GrC
responses. Each GoC/axon source has a distinct key. No delay is selected
from the observed performances of the GrCs. This wrapper is process-local.
"""
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import grc_replay as base
import replay_panel as panel
from protocol import GOC,GRC,SPEC,DT,STEPS,WARM,ids_for

HERE=Path(__file__).resolve().parent
RAW=base.inputs
ID=base.identity


def template(chem,volley,source):
    data=json.loads(volley.read_text())
    with chem.open('rb') as f:
        h=hashlib.file_digest(f,'sha256')
    h.update(source.read_bytes())
    h.update(data['neuron'].encode())
    if h.hexdigest()!=data['fingerprint']:raise ValueError('Wrong axon template')
    if (data['step_ms']!=DT or data['transmission_ms']!=base.SHIFT or data['mode']!='axon'
        or data['temperature_C']!=32.):raise ValueError('Parameters')
    t=np.array(data['first_ticks'],int)
    if t.shape!=(76,) or t[0]!=1161 or np.any(t<=0):raise ValueError('Invalid first volley')
    latency=t[1:]-t[0]+round(STEPS*base.SHIFT)
    if np.any(latency<=0):raise ValueError('Noncausal delay')
    with np.load(chem) as fh:
        c=fh['compartment_pairs'][:,0]
        idx=fh['axon']
    unique,ix=np.unique(c,return_index=True)
    branch=idx[ix]
    np.testing.assert_array_equal(idx,branch[np.searchsorted(unique,c)])
    np.testing.assert_array_equal(np.unique(branch),np.arange(75))
    with np.load(SPEC/'connectivity/golgi_to_granule.npz') as z:
        pre,post=z['cell_pairs'].T
        a,b=z['compartment_pairs'].T
    np.testing.assert_array_equal(unique,np.unique(a))
    mapped=branch[np.searchsorted(unique,a)]
    if np.any(mapped<0) or np.any(mapped>=75):raise ValueError('Missing presynaptic branch')
    return dict(source=pre,target=post,axon=mapped,dend=b,latency=latency,
                hashes={p.name:base.digest(p) for p in (chem,volley,source,Path(__file__),
                 SPEC/'connectivity/golgi_to_granule.npz',Path(panel.__file__))})


def install(info):
    delay=info['latency']
    def reroute(ev,rec,ids):
        sites,old=RAW(ev,rec,ids)
        events={k:v for k,v in old.items() if k[0]!='go'}
        soma=dict(zip(ids_for(GOC),ev[GOC].tracks(),strict=True))
        adjusted=[]
        for (mf,b,go,post),cid in zip(sites,ids,strict=True):
            keep=info['target']==cid
            np.testing.assert_array_equal(info['source'][keep],go)
            np.testing.assert_array_equal(info['dend'][keep],post)
            seg=info['axon'][keep]
            code=go.astype(np.int64)*75+seg
            for cell,ax,k in zip(go,seg,code,strict=True):
                if divmod(int(k),75)!=(cell,ax):raise ValueError('Source label')
                x=np.asarray(soma[cell])
                ticks=np.floor(x*STEPS+.5).astype(np.int64)+delay[ax]
                if not np.allclose(x*STEPS,np.rint(x*STEPS),atol=1.e-3,rtol=0):
                    raise ValueError('Unaligned source')
                ticks=ticks[(ticks>=0)&(ticks<base.END*STEPS)]
                if np.any(np.diff(ticks)<=0):raise ValueError('Event collision')
                label=('go',int(k))
                if label in events:np.testing.assert_array_equal(events[label],ticks)
                events[label]=ticks
            adjusted.append((mf,b,code,post))
        return adjusted,events
    def identify(report,meta,voltage):
        report['axon_template']=dict(source_key='75 * GoC_ID + zero_based_axon_index',
            protocol='1 ms plus isolated axon minus soma first crossing',hashes=info['hashes'])
        report['nominal_delay_after_goc_soma_ms']={k:int(delay[int(k.split('_')[1])%75])*DT
                for k in report['events_by_source'] if k.startswith('go_')}
        return ID(report,meta,voltage)
    base.inputs=reroute
    base.identity=identify


def run(args):
    info=template(args.chem,args.volley,args.source)
    install(info)
    if args.phase=='check':
        panel.cohort()
        _,_,rec=panel.load(base.FILE)
        ids=rec[GRC+'_ids']
        dst=np.isin(info['target'],ids)
        lat=info['latency'][info['axon'][dst]]*DT
        print('terminals',len(lat),'range',lat.min(),lat.max(),'mean',lat.mean(),flush=True)
        return
    if not args.root:raise ValueError('Missing output directory')
    if args.phase in ('warm','first'):
        stop=WARM if args.phase=='warm' else base.END
        base.run(base.FILE,args.tonic,args.root/args.phase,True,stop)
    else:
        panel.simulate(SimpleNamespace(warm=args.root/'warm',original=args.root/'first',
                      out=args.root/'panel',tonic=args.tonic,check=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['check','warm','first','panel'])
    p.add_argument('--tonic',action='store_true')
    p.add_argument('--chem',type=Path,required=True)
    p.add_argument('--volley',type=Path,default=HERE/'results/mechanism/solo/volley_axon.json')
    p.add_argument('--source',type=Path,default=HERE/'go_volley.py')
    p.add_argument('--root',type=Path)
    run(p.parse_args())
