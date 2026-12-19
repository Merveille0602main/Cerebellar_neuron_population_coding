"""Save, then start a separate interpreter and prove identical continuation."""
import argparse,json,os
from pathlib import Path
import numpy as np
import network
import brainstate as bs
import jax
import sparse_kinetics, low_memory, snapshot, record
from protocol import DT,SEED

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['save','load'])
    p.add_argument('root',type=Path)
    a=p.parse_args()
    a.root.mkdir(exist_ok=True,parents=True)
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    net,ids,meta=network.make('no_gap',mini=True)
    network.load_input(net,ids,SEED,True,mini=True)
    scan=record.recording(net,DT,200,np.array([0]))
    # Advance to a nontrivial ring cursor, with ongoing spike release.
    jax.block_until_ready(scan(0))
    states=snapshot.labeled(net,scan,200)
    print('labeled',len(states),flush=True)
    identity={'seed':SEED,'dt':DT,'mode':'miniature'}
    file=a.root/'restart.zip'
    if a.mode=='save':
        print('saved',snapshot.dump(file,states,identity,{'tick':200},np.arange(4.)[None,:]),flush=True)
        (a.root/'hash_seed.txt').write_text(os.environ.get('PYTHONHASHSEED','random'))
    else:
        jax.block_until_ready(scan(200))
        cc=np.zeros((1,4))
        data=snapshot.restore(file,states,identity,cc)
        np.testing.assert_array_equal(cc,np.arange(4.)[None,:])
        assert data=={'tick':200}
    arrays={}
    for t in (200,400):
        for i,x in enumerate(jax.tree_util.tree_leaves(scan(t))):
            arrays[f'block_{t}_{i}']=np.asarray(x)
    for i,x in enumerate(jax.tree_util.tree_leaves([s.value for s in states.values()])):
        arrays[f'state_{i}']=np.asarray(x)
    if a.mode=='save':
        np.savez(a.root/'continuation.npz',**arrays)
    else:
        with np.load(a.root/'continuation.npz') as expected:
            assert set(expected)==set(arrays)
            for k,x in arrays.items():np.testing.assert_array_equal(x,expected[k],err_msg=k)
        print('MATCH',len(arrays),'arrays',flush=True)
        info=dict(script='check_restart.py',platform=jax.devices()[0].platform+' double precision',
                  interpreter_hash_seeds=[(a.root/'hash_seed.txt').read_text(),os.environ.get('PYTHONHASHSEED','random')],
                  states=len(states),checkpoint_bytes=file.stat().st_size,tick=200,tested_steps_after_resume=400,
                  identical_continuation_and_state_arrays=len(arrays))
        (a.root/'restart_check.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
