"""GoC only. Implement archived MOD rate tables and fixed-step gate solvers.

Local to one independent simulation process. No change to GrC channels.
"""
from importlib import import_module
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
from braincell import channel as ch

IMPLICIT = (ch.CaHVA_MA2020_GoC, ch.Kv4p3_MA2020_GoC, ch.KM_MA2020_GoC)
EXPONENTIAL = (ch.HCN1_MA2020_GoC, ch.HCN2_MA2020_GoC, ch.Cav2p3_MA2020_GoC)


def knots(x, start, end, scale):
    z = jnp.clip((x-start)*scale, 0., (end-start)*scale)
    i = jnp.floor(z)
    a = start + i/scale
    return a, jnp.minimum(a+1./scale, end), z-i


def interpolate(x, y, w):
    return x + w*(y-x)


def kca_v(self, v):
    a,b,w = knots(v,-100.,100.,.5)
    return interpolate(jnp.exp((a+70.)/27.), jnp.exp((b+70.)/27.), w)


def kca_ca(self, ca):
    def rate(x):
        return 500.*(.015-x)/jnp.expm1((.015-x)/.0013)
    a,b,w = knots(ca.Ci.to_decimal(u.mM),0.,.01,100000.)
    return interpolate(rate(a),rate(b),w)


def table_step(node, V, *ions):
    """The archived Ca, Km and Kv4_3 MODs use derivimplicit, not cnexp."""
    kind = type(node)
    dt = bs.environ.get_dt().to_decimal(u.ms)
    v = V.to_decimal(u.mV)
    a,b,w = knots(v,-100.,100.,1.) if kind is ch.Cav2p3_MA2020_GoC else knots(v,-100.,30.,100.)
    for gate in node._iter_gates():
        def values(mv):
            def rate(key):
                return node._call_rate('f_'+gate.name+'_'+key,mv*u.mV,*ions)
            if node._gate_form(gate)=='inf_tau':
                return rate('inf'),rate('tau')
            alpha,beta=rate('alpha'),rate('beta')
            return alpha/(alpha+beta),1./(alpha+beta)
        inf1,tau1=values(a)
        inf2,tau2=values(b)
        inf=interpolate(inf1,inf2,w)
        z=dt*node.gate_phi(gate)/interpolate(tau1,tau2,w)
        factor=z/(1.+z) if kind in IMPLICIT else -jnp.expm1(-z)
        state=node._gate_state(gate)
        state.value=state.value+(inf-state.value)*factor


def install(*, rates=True, kca=True, sparse_pool=True):
    # Invoke before importing painted_hh, which chains its GrC-only step.
    cell=import_module('braincell._multi_compartment.cell')
    old=cell.ind_exp_euler_step
    if getattr(old,'_calibrated',False):
        raise RuntimeError('Use a fresh process for each configuration')
    if kca:
        ch.Kca3p1_MA2020_GoC.p_vdep=kca_v
        ch.Kca3p1_MA2020_GoC.p_concdep=kca_ca
    if sparse_pool:
        from braincell.ion import CdpStC_MA2020_GoC
        from sparse_kinetics import integrate_calcium
        CdpStC_MA2020_GoC.make_integration=integrate_calcium
    if rates:
        def dispatch(target,*args,**kw):
            if type(target) in IMPLICIT+EXPONENTIAL:
                if kw: raise RuntimeError('Unexpected gate arguments')
                return table_step(target,*args)
            return old(target,*args,**kw)
        dispatch._calibrated=True
        cell.ind_exp_euler_step=dispatch
