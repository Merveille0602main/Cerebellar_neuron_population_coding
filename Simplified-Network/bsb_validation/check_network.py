"""Replay and verify a live miniature closed-loop circuit on CPU."""
import argparse
import numpy as np
from network import make,load_input
import brainunit as u
import brainstate
import jax.numpy as jnp
from protocol import GRC,GOC,SEED,DT
import sparse_kinetics, record

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--native',action='store_true')
    p.add_argument('--mode',choices=['dense-stream','sparse-run','sparse-stream','dense-run'])
    p.add_argument('--variant',choices=['full-v2','explicit','mod_default'],default='full-v2')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    brainstate.environ.set(precision=64)
    mode=a.mode or ('dense-run' if a.native else 'sparse-stream')
    if mode.startswith('sparse'):
        sparse_kinetics.install(extended=a.extended)
        if a.extended:
            import low_memory
            low_memory.install()
    if a.variant=='full-v2':
        net,ids,meta=make('no_gap',mini=True)
    else:
        from dbbs_candidate import variant
        with variant(goc_gaba=a.variant):
            net,ids,meta=make('no_gap',mini=True)
    print(meta,flush=True)
    load_input(net,ids,SEED,True,mini=True)
    out={}
    if mode.endswith('-run'):
        r=net.run(dt=DT*u.ms,duration=15.*u.ms)
        for key in (GRC,GOC):
            v=np.asarray(r.samples[key]['soma_v'].values.to_decimal(u.mV)).reshape(600,len(ids[key]))
            out[key]=np.r_[v[1:],np.asarray(net.populations[key].cell.V.value.to_decimal(u.mV))[:,0][None]]
            for name, row in r.samples[key].items():
                if name!='soma_v':
                    out['g_'+name]=np.asarray(row.values.to_decimal(u.nS))
    else:
        scan=record.recording(net,DT,200,np.array([0]))
        a0=scan(jnp.int32(0))
        restore,n=record.checkpoint(net,scan,200)
        a1=scan(jnp.int32(200))
        restore()
        a1b=scan(jnp.int32(200))
        for (x1,v1,b1),(x2,v2,b2) in zip(a1[1],a1b[1]):
            np.testing.assert_array_equal(x1,x2)
            np.testing.assert_array_equal(v1,v2)
            np.testing.assert_array_equal(b1,b2)
        print('replayed',n,'states',flush=True)
        a2=scan(jnp.int32(400))
        for i,k in enumerate((GRC,GOC)):
            out[k]=np.vstack([np.asarray(z[1][i][1]) for z in (a0,a1,a2)])
            code=np.vstack([np.asarray(z[1][i][0]) for z in (a0,a1,a2)])
            for bit,h in [(1,0),(2,-20),(4,-10),(8,10)]:
                voltage=out[k]
                np.testing.assert_array_equal(code[1:]&bit>0,(voltage[:-1]<h)&(voltage[1:]>=h))
    print({k:(v.min(),v.max()) for k,v in out.items()})
    np.savez(a.output,**out)
