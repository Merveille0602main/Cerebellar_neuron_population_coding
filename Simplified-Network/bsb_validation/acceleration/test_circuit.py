"""Numerical parity on a closed loop with a real three-contact electrical template."""
import argparse,time
from pathlib import Path
import numpy as np
import network
from network import bc,u
import jax
import brainstate as bs
import record,sparse_kinetics,low_memory
from protocol import DT,GRC,GOC,SPEC,SIM,SEED
from junction import mapped_contacts
from braincell.filter import LocsetMask


def couple(net):
    c=net.populations[GOC].cell
    ends,members,branch,x=mapped_contacts(c.morphology,SPEC,SIM/'data/morphologies.hdf5')
    pairs=members[members[:,0]!=members[:,1]]
    which,n=np.unique(pairs,axis=0,return_counts=True)
    pair=which[n==3][0]
    chosen=(members==pair).all(axis=1)
    a,b=[bc.mech.JunctionEndpoint(c,LocsetMask.from_columns(branch[chosen,i],x[chosen,i]),
                                  np.full(int(chosen.sum()),i)) for i in range(2)]
    net.connect_junction('test_gap',endpoint=a,junction=bc.mech.Junction(params={'g':1.*u.nS},partner=b))
    print('test junction',pair,int(chosen.sum()),flush=True)


def run(use_fast,gap,grouped=False,compact=False):
    bs.environ.set(precision=64)
    start=time.perf_counter()
    sparse_kinetics.install(extended=True)
    low_memory.install()
    if use_fast:
        import cable
        cable.install()
    if grouped:
        import equal_inputs
        equal_inputs.instrument()
    if compact:
        import painted
        painted.instrument()
    net,ids,meta=network.make('no_gap',mini=True)
    if gap:couple(net)
    network.load_input(net,ids,SEED,True,mini=True)
    scan=record.recording(net,DT,200,np.array([0]))
    data=[]
    for i in range(3):
        now=time.perf_counter()
        z=jax.block_until_ready(scan(i*200))
        data.append(z)
        print('step',i,'time',time.perf_counter()-now,flush=True)
    if grouped or compact:
        import snapshot
        states=snapshot.labeled(net,scan,0)
        if grouped and not any('_source_state' in k for k in states):raise AssertionError('No shared states in checkpoint')
        if compact and not any('_painted/' in k for k in states):raise AssertionError('No active states in checkpoint')
        print('labeled states',len(states),flush=True)
    out={}
    for i,pop in enumerate((GRC,GOC)):
        out[pop]=np.concatenate([np.asarray(s[1][i][1]) for s in data])
        out[pop+'_flags']=np.concatenate([np.asarray(s[1][i][0]) for s in data])
        out[pop+'_all_final']=np.asarray(net.populations[pop].cell.V.value.to_decimal(u.mV))
        if any(np.any(np.asarray(s[1][i][2])) for s in data):raise ValueError('Nonfinite membrane')
    out['ca']=np.stack([np.asarray(s[0]) for s in data])
    print('total',time.perf_counter()-start,flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gap',action='store_true')
    p.add_argument('--native-tree',action='store_true')
    p.add_argument('--grouped',action='store_true')
    p.add_argument('--compact',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    np.savez(args.output,**run(not args.native_tree,args.gap,args.grouped,args.compact))
