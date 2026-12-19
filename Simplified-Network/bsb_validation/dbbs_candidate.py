"""Opt-in, testable DBBS 2.0 / mod 2.2.0b1 sensitivity variant.

Not used by the frozen full-v2 jobs. Keep the model, contact multiplicity
and solver identical except for the named interventions. Gap density,
the AA/PF facilitation equation and same-cell edges are deliberately not
changed. This module does not infer which environment generated a given HDF5.
"""
from contextlib import contextmanager
from dataclasses import replace
import brainstate as bs
import brainunit as u
import jax.numpy as jnp
from braincell import mech
from braincell.filter import branch_in
from braincell.mech import register_synapse
from cerebellar_reproduction import paper_synapses as syn
from cerebellar_reproduction import granular_layer as layer
from sparse_kinetics import eliminate


@register_synapse("DBBS2GrCAMPA")
class DBBS2GrCAMPA(syn.GrCAMPA2020):
    def __init__(self,size,*,g_max=.0014*u.uS,**kwargs):
        super().__init__(size,g_max=g_max,**kwargs)


@register_synapse("DBBS2GrCNMDA")
class DBBS2GrCNMDA(syn.GrCNMDA2020):
    def __init__(self,size,*,g_max=.0235*u.uS,**kwargs):
        super().__init__(size,g_max=g_max,**kwargs)


@register_synapse("DBBS2GoCNMDA")
class DBBS2GoCNMDA(syn.GrCNMDA2020):
    """NMDA.stellate. CC0 CC1 CC2 D1 D2 C1 C2 O are all independent arrays."""
    def __init__(self,size,*,U=.43,g_max=.010*u.uS,**kwargs):
        super().__init__(size,U=U,g_max=g_max,**kwargs)

    def init_state(self,V_post=None,batch_size=None):
        super().init_state(V_post,batch_size)
        zero=jnp.zeros_like(self.C0.value)
        self.D2=bs.ShortTermState(zero)
        self.fast=bs.ShortTermState(zero)
        self.slow=bs.ShortTermState(zero)

    def reset_state(self,V_post=None,batch_size=None):
        super().reset_state(V_post,batch_size)
        zero=jnp.zeros_like(self.C0.value)
        self.D2.value=zero
        self.fast.value=zero
        self.slow.value=zero

    @property
    def probabilities(self):
        return self.C0,self.C1,self.C2,self.D,self.D2,self.fast,self.slow,self.O

    def pre_integral(self,V_post=None):
        # The original NMODL uses only the diffusion wave for this receptor.
        c=self._diffused_transmitter().to_decimal(u.mM)
        k=bs.environ.get_dt().to_decimal(u.ms)*self._q10_rate()
        rates=[(0,1,9.06*c,.115),(1,2,4.53*c,.23),(2,3,1.659,.245),
               (2,4,.338,.00274),(2,5,8.553,.528),(2,6,.145,.694),
               (5,7,.145,.694),(6,7,8.553,.528)]
        rows={i:{i:1.} for i in range(8)}
        for a,b,f,r in rates:
            rows[a][a]+=k*f
            rows[b][b]+=k*r
            rows[b][a]=-k*f
            rows[a][b]=-k*r
        sol=eliminate(rows,{i:s.value for i,s in enumerate(self.probabilities)})
        for i,s in enumerate(self.probabilities):
            s.value=sol[i]

    def magnesium_block(self,V_post):
        # Match the original 1 mV TABLE spacing, including endpoint clamping.
        v=jnp.clip(V_post.to_decimal(u.mV),-120.,30.)
        l=jnp.floor(v)
        def factor(x):
            return 1./(1.+jnp.exp(-(x+20.)/13.))
        return factor(l)+(v-l)*(factor(l+1.)-factor(l))


@register_synapse("DBBS2GoCGABA")
class DBBS2GoCGABA(syn.GoCGABAAlpha1):
    """GABA.0, explicit gmaxA1. Facilitation disabled by returning U on release."""
    uses_diffusion=False
    history_size=1
    alpha1_rates=(20.,2.,15.,.15,15.,.007,.06,.03,.4,10.,.0007,.006,.00033,1.2)

    def __init__(self,size,*,g_max_alpha1=.0032*u.uS,U=.42,tau_1=1.*u.ms,
                 tau_rec=38.7*u.ms,tau_facil=1.*u.ms,E_rev=-65.*u.mV,**kwargs):
        # Keep an arbitrary finite timescale only in the discarded u_decay
        # calculation. The event probability is independent of u_decay.
        super().__init__(size,U=U,tau_1=tau_1,tau_rec=tau_rec,
                         tau_facil=tau_facil,E_rev=E_rev,g_max_alpha1=g_max_alpha1,**kwargs)

    def _facilitate(self,u_decay):
        return self.U

    def pre_integral(self,V_post=None):
        self._advance_alpha1(0.*u.mM)


@register_synapse("DBBS2GoCGABADefault")
class DBBS2GoCGABADefault(DBBS2GoCGABA):
    """Counterfactual if the old gmax key did not reach gmaxA1."""
    def __init__(self,size,*,g_max_alpha1=.000918807*u.uS,**kwargs):
        super().__init__(size,g_max_alpha1=g_max_alpha1,**kwargs)


@contextmanager
def reference_nav_reset():
    """Reproduce the deterministic initialization in the historical GoC MOD.

    Use for an entire isolated run including prepare_run and first JIT. All
    independent states are initially zero, the conserved I6 supplies the
    first step. A linear Markov update is required at this boundary. See
    nav_reset.py for a direct per-state comparison against NEURON 8.
    """
    from braincell.channel import Nav1p6_MA2020_GoC as Nav
    if Nav.dependent_state!='I6':raise ValueError('Unexpected conserved state')
    fields=('clip_states','reset_to_steady_state')
    before={k:vars(Nav)[k] for k in fields if k in vars(Nav)}
    try:
        Nav.clip_states=False
        Nav.reset_to_steady_state=False
        yield
    finally:
        for k in fields:
            if k in before:setattr(Nav,k,before[k])
            else:delattr(Nav,k)


def add_ais_kv3(go,morph,temperature_celsius=32.):
    """Test the axon channel inherited by the first axon section in DBBS.

    Existing full-v2 paints Kv3.4 on the 74 regular sections, not the AIS.
    Always call exactly once on a freshly built full-v2 GoC population.
    """
    ax=[b for b in morph.branches if b.type=='axon']
    if len(ax)!=75:raise ValueError('Expected the original GoC ASC axon')
    go.paint(branch_in('name',ax[0].name),
             mech.Channel('Kv3p4_MA2020_GoC',name='Kv3p4_ais_inherited',
                          g_max=.0091*(u.siemens/u.cm**2),ion_name='k',
                          temp=u.celsius2kelvin(temperature_celsius)))


@contextmanager
def variant(*,tonic=True,mf_grc=True,nmda=True,goc_gaba='explicit',ais_kv3=False):
    """Temporary build-scoped intervention. Run in one independent process."""
    if goc_gaba not in ('explicit','mod_default','original'):
        raise ValueError(goc_gaba)
    swaps={}
    if mf_grc:
        swaps.update({syn.GrCAMPA2020:DBBS2GrCAMPA,syn.GrCNMDA2020:DBBS2GrCNMDA})
    if nmda:
        swaps[syn.GoCNMDA2020]=DBBS2GoCNMDA
    if goc_gaba!='original':
        swaps[syn.GoCGABAAlpha1]=DBBS2GoCGABA if goc_gaba=='explicit' else DBBS2GoCGABADefault
    original=layer.ROUTES
    build=layer._make_cells
    def cells(*args,**kwargs):
        bank,morph=build(*args,**kwargs)
        if ais_kv3:
            temp=args[2] if len(args)>2 else kwargs['temperature_celsius']
            add_ais_kv3(bank[layer.GOC],morph[layer.GOC],temp)
        if tonic:
            mask=branch_in('name',tuple('dendrite_'+str(i) for i in range(4)))
            bank[layer.GRC].paint(mask,mech.Channel('IL',name='dendritic_tonic_GABA',
                g_max=.00019*(u.siemens/u.cm**2),E=-70.*u.mV))
        return bank,morph
    try:
        layer.ROUTES=tuple(replace(route,mechanisms=tuple(swaps.get(m,m) for m in route.mechanisms))
                           for route in original)
        layer._make_cells=cells
        yield
    finally:
        layer._make_cells=build
        layer.ROUTES=original
