"""Multi-target regression using an induced subgraph around a real feedback loop.

A numerical test, not a new network model. Extra GrCs are all the postsynaptic
partners of the original four glomeruli. Contacts outside the motif are absent.
"""
from pathlib import Path
import argparse,hashlib,os
import network
from network import layer,u
from protocol import MF,GL,GRC,GOC,SEED,DT,pairs
import brainstate as bs
import jax
import numpy as np
import low_memory,sparse_kinetics,record,snapshot,equal_inputs,painted
from streams import write_result


def expand():
    old=layer._pilot_populations
    def expanded(contacts):
        ids=old(contacts)
        gl=contacts['glomerulus_to_granule'].cells
        ids[GRC]=np.unique(gl[np.isin(gl[:,0],ids[GL]),1])
        return ids
    layer._pilot_populations=expanded


def main(mode,folder,report_path,hh=False):
    folder.mkdir(exist_ok=True,parents=True)
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    compact=mode!='original'
    if compact:
        equal_inputs.instrument()
        painted.instrument()
        if hh:
            import painted_hh
            painted_hh.instrument()
    expand()
    net,ids,meta=network.make('no_gap',mini=True)
    network.load_input(net,ids,SEED,True,mini=True)
    mf={int(k):np.array([20+4*i,180+17*i,340+5*i])*DT*u.ms for i,k in enumerate(ids[MF])}
    parents={int(g):int(i) for i,g in pairs('mossy_to_glomerulus')}
    net.populations[MF].model.set_times(list(mf.values()))
    net.populations[GL].model.set_times([mf[parents[int(i)]] for i in ids[GL]])
    scan=record.recording(net,DT,200,np.arange(len(ids[GRC])))
    if compact:
        used=[k.rsplit('/',1)[-1] for k,x in net._source_layouts.items() if x['shared']]
        if not {'GrCAMPA2020','GrCNMDA2020','GoCGABAAlpha1'}.issubset(used):
            raise RuntimeError('Missing shared source group')
    print(mode,meta['neurons'],flush=True)
    data={}
    def step(t):
        ca,out=jax.block_until_ready(scan(t))
        data[f'{t}/Ca']=np.asarray(ca)
        for k,(flags,V,err) in zip((GRC,GOC),out,strict=True):
            if np.any(np.asarray(err)):raise ValueError('Nonfinite voltages')
            data[f'{t}/{k}/flags']=np.asarray(flags)
            data[f'{t}/{k}/V']=np.asarray(V)
            data[f'{t}/{k}/all']=np.asarray(net.populations[k].cell.V.value.to_decimal(u.mV))
        print('step',t,flush=True)
    step(0)
    active=snapshot.labeled(net,scan,200)
    identity={'kind':'expanded','steps':200,'compact':compact,'ids':{k:v.tolist() for k,v in ids.items()}}
    if hh:identity['hh']=True
    snap=folder/'after200.zip'
    if mode=='save':
        snapshot.dump(snap,active,identity,{'tick':200})
        (folder/'hash_seed.txt').write_text(os.environ.get('PYTHONHASHSEED','random'))
    if mode=='load':
        jax.block_until_ready(scan(200))
        if snapshot.restore(snap,active,identity)!={'tick':200}:raise ValueError('Wrong checkpoint')
    step(200)
    step(400)
    if mode=='original':
        np.savez(folder/'reference.npz',**data)
        return
    digests=np.array([hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
                      for x in jax.tree_util.tree_leaves([v.value for v in active.values()])])
    if mode=='save':
        np.savez(folder/'compact.npz',**data,final_state=digests)
        return
    metrics={}
    with np.load(folder/'compact.npz') as compressed,np.load(folder/'reference.npz') as reference:
        np.testing.assert_array_equal(digests,compressed['final_state'])
        for k,x in data.items():
            np.testing.assert_array_equal(x,compressed[k])
            if k.endswith('flags'):np.testing.assert_array_equal(x,reference[k])
            else:np.testing.assert_allclose(x,reference[k],rtol=0.,atol=1.e-7)
            metrics[k]=float(np.max(np.abs(x.astype(float)-reference[k].astype(float))))
    result=dict(device=str(jax.devices()[0]),duration_ms=600*DT,precision=64,dt_ms=DT,
                populations=meta['neurons'],shared=net._source_layouts,
                painted=net._painted_layout,states=len(active),restored_final_leaves=len(digests),
                hash_seeds=[(folder/'hash_seed.txt').read_text(),os.environ.get('PYTHONHASHSEED','random')],
                same_after_resume=True,exact_spike_masks=True,maximum_abs=metrics)
    if hh:result['gate_support']=net._gate_layout
    write_result(report_path,result)
    print('passed',len(active),len(digests),max(metrics.values()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['original','save','load'])
    p.add_argument('folder',type=Path)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--hh',action='store_true')
    args=p.parse_args()
    main(args.mode,args.folder,args.report,args.hh)
