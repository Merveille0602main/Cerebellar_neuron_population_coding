"""Opt-in forward-only adapter for a fresh, calibrated BrainCell GrC population.

Select exact biochemical updates with native Hines, or an explicitly condensed
full-order PF boundary. This adapter does not offer the experimental polynomial
to production callers. Bind after wiring, before the first prepare_run call.
"""
from pathlib import Path
from packed import Forward,u,jax,np,digest
from profile_check import check
from boundary import Port
from protocol import GRC


class FixedRecording:
    def __init__(self,net,root,dt_ms,*,last_pf=None):
        if dt_ms not in (.025,.0125) or jax.default_backend()!='gpu' or not jax.config.x64_enabled:
            raise ValueError('Use a tested CUDA/FP64 grid')
        root=Path(root)
        gr=net.populations[GRC].cell
        if last_pf is not None:
            k=np.asarray(last_pf)
            if len(k)!=gr.pop_size[0]:raise ValueError('One anatomical site per GrC is required')
            port=Port(root/'port.so',k,dt_ms)
        else:
            port=None
        self.cell=gr
        self.dt=dt_ms
        self.root=root
        self.solver=Forward(root/{.025:'bin25',.0125:'bin125'}[dt_ms],dt_ms,port).attach(gr)
        self.net=net
        self.installed=None

    def after_prepare(self):
        if self.installed is not None:raise ValueError('Repeated reset. Construct a fresh population.')
        n=check(self.cell)
        self.installed=self.solver.reset(self.cell)
        self.installed.update(guard_fields=n,guard_sha256=digest(Path(__file__).with_name('fixed_profile.json')))
        return self.installed

    def prepare(self):
        """For custom scans. For record.recording, call after_prepare instead."""
        self.net.prepare_run(dt=self.dt*u.ms)
        return self.after_prepare()
