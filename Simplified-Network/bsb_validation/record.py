"""Streaming observables for fixed-size BrainCell scans.

Use the prepared BrainCell update, including native delayed transmission and
the coupled voltage solve. Avoid exporting all branch detectors at every time
point. Time is the exact integer step index times dt, never a cumulative sum.
"""
import brainstate as bs
import brainunit as u
import jax
import jax.numpy as jnp
import numpy as np

GRC,GOC='granule_cell','golgi_cell'


def recording(net, dt, size, probes):
    net.prepare_run(dt=dt*u.ms)
    cells = [net.populations[k].cell for k in (GRC,GOC) if k in net.populations]
    for c in cells:
        if c.cvs[0].branch_type!='soma' or sum(x.branch_type=='soma' for x in c.cvs)!=1:
            raise RuntimeError("Non-unique soma")
    dend = np.array([i for i,x in enumerate(cells[0].cvs) if x.branch_type=='dendrite'])
    if len(dend)!=4:
        raise RuntimeError("Missing dendrites")
    ca = dict(cells[0]._family_ion_nodes())[('ion_channels','ca')]
    n = cells[0].V.value.shape[0]

    @bs.transform.jit
    def core(times):
        def step(total, time_ms):
            t = time_ms * u.ms
            prev = [c.V.value[:,0].to_decimal(u.mV) for c in cells]
            for c in cells:
                c._set_current_time(t)
            net.update()
            signals = []
            for pos,c in enumerate(cells):
                v = c.V.value[:,0].to_decimal(u.mV)
                def cross(h):
                    return ((prev[pos] < h) & (v >= h)).astype(jnp.uint8)
                native = (c.spike.value[:,0] > 0).astype(jnp.uint8)
                code = native | cross(-20.)*2 | cross(-10.)*4 | cross(10.)*8
                code = code | ((native!=cross(0.)).astype(jnp.uint8)*16)
                bad = ~jnp.all(jnp.isfinite(c.V.value.to_decimal(u.mV)))
                signals.append((code, v[probes] if pos==0 else v, bad))
            ci = ca.Ci.value[:,dend].to_decimal(u.mM)
            return total+ci, tuple(signals)
        return bs.transform.scan(step, jnp.zeros((n,4), dtype=cells[0].V.value.dtype),times)

    def grid(tick):
        return jnp.asarray((int(tick)+np.arange(size,dtype=np.int64))*dt,dtype=cells[0].V.value.dtype)
    def scan(tick):
        return core(grid(tick))
    scan.tracked=lambda tick: core.stateful_fun.get_states(grid(tick),compile_if_miss=False)
    return scan


def checkpoint(net, scan, tick):
    """Read all states that the compiled step uses, including delivery rings."""
    tracked=scan.tracked(tick)
    keep={id(s):s for s in tracked}
    cached=net._prepared_run[1]
    for s in (*cached.delivery_state.ring_buffers,*cached.delivery_state.ring_cursors):
        if id(s) not in keep:
            raise RuntimeError("Untracked live delivery buffer")
    saved=[(s,s.value) for s in keep.values()]
    def restore():
        for state,value in saved:
            state.restore_value(value)
    return restore,len(saved)
