"""Use the same calibrated mixed-port algorithm with a three-step scan.

This entry point never patches global JAX functions. The fixed CUDA kernel
reads the oldest state at the exact element subsequently written by the same
thread, and no thread ever reads another element from the oldest snapshot.
The three-state mathematical recurrence and the logical step remain unchanged.
"""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import brainstate as bs
import brainunit as u
import numpy as np
from packed import digest
from hybrid import Hybrid,Adaptive,fit_laws,attach

def reuse_oldest(kernel):
    if type(kernel) is not Hybrid or type(kernel.boundary) is not Adaptive:
        raise TypeError('Expected a fresh fixed hybrid port')
    if kernel.host is None or getattr(kernel,'reused',False):raise ValueError('Run reset once first')
    n=len(kernel.boundary.keep)
    if not all(a.value.shape==(1910,n) and a.value.dtype==jnp.float64 for a in (kernel.x,kernel.x1,kernel.x2)):
        raise ValueError('Unexpected FP64 snapshots')
    tag='grc_hybrid_'+digest(kernel.bindir/'hybrid.so')[:22]
    buf=jax.ShapeDtypeStruct((1910,n),jnp.float64)
    site=jax.ShapeDtypeStruct((64,n),jnp.float64)
    kernel.call=jax.ffi.ffi_call(tag,(buf,site,site),vmap_method='sequential',input_output_aliases={4:0})
    kernel.reused=True
    return dict(scan_unroll=3,ffi_alias='oldest_snapshot_to_next_state',source=digest(__file__))

def scan(advance,initial,times):
    """Only call from a BrainState tracing scope. Every logical step still runs."""
    return bs.transform.scan(advance,initial,times,unroll=3)

class MixedRecording:
    """Fixed calibrated population only. No independent distal drives or distal outputs.

    Attach after wiring and before prepare_run. Then use scan in your jitted
    function, with the same body and time grid used by the original operator.
    """
    def __init__(self,net,opt,compiled,laws,dt_ms,last_pf):
        from protocol import GRC
        gr=net.populations[GRC].cell
        keep=np.asarray(last_pf)
        if keep.shape!=(gr.pop_size[0],) or keep.dtype.kind not in 'iu' or keep.min()<0 or keep.max()>13:
            raise ValueError('One integer last contact per GrC, 0..13')
        frozen=json.loads(Path(__file__).with_name('frozen.json').read_text())
        assert frozen['solver_sha256']==digest(Path(__file__).with_name('hybrid.py'))
        fit,self.hashes=fit_laws(Path(laws),dt_ms)
        policy=next(iter(frozen['policies'].values()))
        self.kernel,self.port=attach(opt,compiled,fit,gr,keep,np.tile(policy,(len(keep),1)))
        self.net,self.gr,self.dt=net,gr,dt_ms

    def after_prepare(self):
        record=self.kernel.reset(self.gr)
        record.update(reuse_oldest(self.kernel))
        return dict(record,law_hashes=self.hashes)

    def prepare(self):
        self.net.prepare_run(dt=self.dt*u.ms)
        return self.after_prepare()
