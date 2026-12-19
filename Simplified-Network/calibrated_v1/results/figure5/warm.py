"""Identical, unstimulated cells up to 5200 ms. Save all live states of one."""
import os, time, sys
from pathlib import Path
import numpy as np
import trace_grc as t
from prepare import unblocked_cell
import cable, record, packed
from protocol import DT, STEPS, WARM, GRC
W=Path(os.environ['W'])
out=Path(__file__).resolve().parent

def run(arm):
    t.init()
    cable.install()
    start=time.monotonic()
    with t.model_v1.profile(tonic=arm=='tonic'):
        net,gr=(t.refnet if arm=='tonic' else unblocked_cell)(1)
        solver=packed.Forward(W/arm,DT).attach(gr)
        step=record.recording(net,DT,4000,np.array([0]))
        metadata=solver.reset(gr)
        for k in range(0,WARM*STEPS,4000):
            ca,((flags,v,bad),)=t.jax.block_until_ready(step(k))
            assert np.all(np.isfinite(ca)) and not np.any(bad)
            if k%40000==0:
                print(arm,k//40,round(time.monotonic()-start,1),float(v[-1,0]),flush=True)
        v=gr.V.value.to_decimal(t.u.mV)
        assert np.ptp(np.asarray(v)[0,1:5])<1e-8
        np.savez(out/('warm_'+arm+'.npz'),v=v,x=solver.x.value,a=solver.a.value,b=solver.b.value,
                 ca=solver.values('ca.Ci'),hash=metadata['header_sha256'],dt=DT,tick=WARM*STEPS)
        print(arm,'ready',float(v[0,0]),time.monotonic()-start,flush=True)
if __name__=='__main__':
    run(sys.argv[1])
