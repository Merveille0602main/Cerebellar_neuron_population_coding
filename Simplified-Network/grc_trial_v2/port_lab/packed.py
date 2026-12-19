"""Opt-in calibrated GrC forward solver. Install only on a fresh fixed-profile cell.

Only the ionic kinetics and their density-current linearization are specialized.
BrainCell keeps the voltage, point synapses, clamps, thresholding and routing.
During a run use values() for active gates. Ca.Ci and V remain public each step.
No change to the installed BrainCell sources or other cells' solver.
"""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import ctypes
import json
import numpy as np
import reduced
from trace_grc import mechanisms,fingerprint
import brainunit as u
import brainstate as bs
import braincell as bc
import jax
import jax.numpy as jnp
from braincell._multi_compartment import currents
from braincell.quad import _staggered as st

LIBS={}


def digest(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def register(folder):
    path=folder/'ionic.so'
    tag='grc_'+digest(path)[:22]
    if tag not in LIBS:
        lib=ctypes.CDLL(str(path.resolve()))
        LIBS[tag]=lib
        for key in ('GrCStart','GrCStep'):
            jax.ffi.register_ffi_target(tag+key,jax.ffi.pycapsule(getattr(lib,key)),platform='CUDA')
    return tag


def ops(folder,n,dt):
    m=json.loads((folder/'layout.json').read_text())
    if not (m['dt_ms']==dt and m['jax']==jax.__version__ and m['braincell']==bc.__version__
            and m['generated_sha']==digest(folder/'mechanisms.cuh')
            and m['generator_sha']==digest(Path(__file__).with_name('emit_step.py'))):
        raise ValueError('Rebuild the calibrated equations with this generator, JAX, BrainCell and timestep')
    if jax.default_backend()!='gpu' or not jax.config.x64_enabled:
        raise ValueError('CUDA/FP64 required')
    tag=register(folder)
    data=jax.ShapeDtypeStruct((m['packed'],n),jnp.float64)
    site=jax.ShapeDtypeStruct((64,n),jnp.float64)
    init=jax.ffi.ffi_call(tag+'GrCStart',(site,site),vmap_method='sequential')
    step=jax.ffi.ffi_call(tag+'GrCStep',(data,site,site),vmap_method='sequential')
    return m,init,step


def coordinates(m):
    ix={}
    for r in m['regions'].values():
        width=r['hi']-r['lo']
        for j,key in enumerate(r['fields']):
            for i in range(width):
                ix.setdefault(key,[]).append((i+r['lo'],r['offset']+j*width+i))
    assert sorted(j for rows in ix.values() for _,j in rows)==list(range(m['packed']))
    return {k:tuple(np.array(q,dtype=np.int32) for q in zip(*rows)) for k,rows in ix.items()}


def initial(m,ix,ms):
    if list(ms)!=m['active_fields']:raise ValueError('Channel set changed')
    fp=fingerprint(ms)
    x=np.zeros(m['packed'])
    for name,(unit,ids,vals) in fp.items():
        if name in m['omitted']:
            if name!='ca.mg' and any(vals):raise ValueError(name)
            continue
        cv,packed=ix[name]
        np.testing.assert_array_equal(cv,ids,err_msg=name)
        x[packed]=vals
    np.testing.assert_allclose(x,m['init'],rtol=1.e-12,atol=1.e-14)
    return x


class Forward:
    def __init__(self,folder,dt,boundary=None):
        self.folder=Path(folder)
        self.dt=dt
        self.boundary=boundary
        self.host=None

    def attach(self,gr):
        """Before prepare_run. Never replace the solver of an already running cell."""
        if gr.solver is not st.staggered_step or gr.n_cv!=64 or gr.ion_channel_update_order!='family':
            raise ValueError(('Expected the reference GrC with family updates',gr.solver,gr.n_cv,
                              gr.ion_channel_update_order))
        gr.solver=self.solve
        return self

    def reset(self,gr):
        """After prepare_run, before JIT. The profile, cable and ionic parameters stay fixed."""
        if self.host is not None or gr.solver!=self.solve:raise RuntimeError('New prepared instance required')
        self.host=gr
        v=gr.V.value.to_decimal(u.mV)
        n=v.shape[0]
        if v.dtype!=jnp.float64 or v.shape!=(n,64) or not np.all(np.asarray(v)==-65.):
            raise ValueError('Expected homogeneous calibrated FP64 reset at -65 mV')
        self.m,start,self.step=ops(self.folder,n,self.dt)
        self.ix=coordinates(self.m)
        self.ms=mechanisms(gr)
        init=initial(self.m,self.ix,self.ms)
        x=jnp.broadcast_to(jnp.asarray(init)[:,None],(len(init),n))
        a,b=start(v.T,x)
        self.x=bs.ShortTermState(x)
        self.a=bs.ShortTermState(a)
        self.b=bs.ShortTermState(b)
        self.ca=self.ms['ca.Ci'][0]
        info=dict(kind='forward_ionic_fp64',dynamic_per_cell=len(init),n_cv=64,
                    graph_sha256=self.m['source_sha'],header_sha256=self.m['generated_sha'],
                    binary_sha256=digest(self.folder/'ionic.so'),dt_ms=self.dt)
        if self.boundary is not None:
            if len(self.boundary.keep)!=n or self.boundary.dt!=self.dt:raise ValueError('Cut metadata mismatch')
            info.update(port_sha256=digest(self.boundary.path),
                        endpoint_histogram=np.bincount(self.boundary.keep,minlength=14).tolist())
        return info

    def values(self,key):
        """Array of live active values in native unit mantissas, ordered by CV."""
        if key in self.ix:return self.x.value[self.ix[key][1],:].T
        state,idx=self.ms[key]
        return u.get_mantissa(state.value)[:,np.asarray(idx)]

    def density(self,host,*,V_cv):
        if host is not self.host:raise ValueError('Unexpected second cell in ionic trace')
        dv=self.a.value.T*V_cv.to_decimal(u.mV)+self.b.value.T
        return dv*(u.mV/u.ms)*host._current_capacitance()

    def solve(self,target,*args,coupled_point_voltage=None):
        if target is not self.host or coupled_point_voltage is not None:
            raise ValueError('Requires prepared, uncoupled GrCs')
        t,dt=st.environ_time(target)
        v=target.V.value.to_decimal(u.mV)
        # Patch is limited to this pure JAX tracing scope, in an isolated worker.
        with patch.object(currents,'_density_current_cv',self.density):
            if self.boundary is None:
                st.dhs_voltage_step(target,*args,t=t,dt=dt)
            else:
                source,numeric,shape=st._prepare_dhs_voltage_system(target,t,dt)
                point=self.boundary.solve(source,numeric,shape)
                st._set_dhs_voltage(target,point)
        target._integrate_runtime_synapse_dynamics(target._dhs_point_voltage(target.V.value))
        w=target.V.value.to_decimal(u.mV)
        self.x.value,self.a.value,self.b.value=self.step(v.T,w.T,self.x.value)
        self.ca.value=self.values('ca.Ci')*u.mM
