"""Forward-only sharing of deterministic receptor trajectories with identical event histories.

Every original connection, detector, delay buffer and dendritic current endpoint
is retained. Only internal states that are both deterministic and independent
of V_post are shared. A per-step equality guard poisons the voltage solve on
any divergence. No plasticity, per-contact failure, training or hidden-state
recording is supported by this optimization.
"""
from collections import defaultdict
from types import MethodType,SimpleNamespace
import brainstate as bs
import brainunit as u
import jax
import jax.numpy as jnp
import numpy as np
from cerebellar_reproduction import paper_synapses as syn

ALLOWED=(syn.GrCAMPA2020,syn.GrCNMDA2020,syn.GoCAMPA_MF2020,syn.GoCNMDA2020,
         syn.GoCAMPA_AA2020,syn.GoCAMPAPF2020,syn.GoCGABAAlpha1,syn.GrCGABA2020)


def mapping(blocks,n):
    # Independent event sources always stay separate, even when their integer
    # indices happen to match. Preserve native runtime rows, not table order.
    table=np.full((n,4),-1,np.int64)
    seen=np.zeros(n,int)
    for group,b in enumerate(blocks):
        ix=np.asarray(b.flat_target_index).reshape(-1)
        if np.any((ix<0)|(ix>=n)):raise ValueError('Incorrect target layout')
        np.add.at(seen,ix,1)
        table[ix,0]=group
        table[ix,1]=np.asarray(b.pre_index).reshape(-1)
        table[ix,2]=np.broadcast_to(b.delay_steps,ix.shape)
        table[ix,3]=np.broadcast_to(np.asarray(b.weight.to_decimal(u.uS))>0,ix.shape)
    if np.any(seen!=1) or np.any(table<0):
        raise ValueError(f'Not one connection per receptor: n={n} coverage={np.bincount(seen)}')
    _,first,inverse=np.unique(table,axis=0,return_index=True,return_inverse=True)
    inverse=inverse.reshape(-1)
    np.testing.assert_array_equal(table,table[first][inverse])
    return first.astype(np.int32),inverse.astype(np.int32)


def check_constants(original,compressed):
    # The opt-in models below only accept arrays of factory defaults at 32 C.
    # Refuse silently nonuniform release rates, conductances or reversal values.
    def compare(k):
        a,b=getattr(original,k),getattr(compressed,k)
        if u.get_unit(a)!=u.get_unit(b):raise ValueError('Unit mismatch '+k)
        x=np.asarray(u.get_mantissa(a))
        y=np.asarray(u.get_mantissa(b))
        if not np.all(x==y.flat[0]) or not np.all(y==y.flat[0]):
            raise ValueError('Heterogeneous or re-tuned parameter '+k)
    for key,obj in vars(compressed).items():
        if not key.startswith('_') and isinstance(obj,(u.Quantity,jax.Array,np.ndarray,float,np.floating)):
            compare(key)
    for key in ('U','tau_1','tau_rec','tau_facil','Tmax','Cdur','M','release_distance','diffusion',
                'cleft_height','q10_diffusion','q10_channel','temperature_celsius','E_rev'):
        compare(key)
    if float(np.max(np.abs(np.asarray(original.y.value))))>0 or np.any(np.asarray(original.u_state.value)!=0):
        raise ValueError('Sharing may only be installed at rest before the first integration')


def group_node(model,first,inverse):
    if type(model) not in ALLOWED:raise TypeError(type(model))
    if hasattr(model,'_source_state'):raise RuntimeError('Already compressed')
    if model.varshape!=(len(inverse),):raise ValueError(f'Wrong size {model.varshape}')
    fresh=type(model)((len(first),),temperature_celsius=32.)
    fresh.init_state()
    check_constants(model,fresh)
    # In these MOD mechanisms the three release variables are advanced
    # exactly on events only. Original rows keep their zero derivatives for
    # the BrainCell scheduler. The private history must not register a
    # second set of dummy ODE states in the surrounding point process.
    for key in ('y','z','u_state'):
        setattr(fresh,key,bs.ShortTermState(getattr(fresh,key).value))
    model._source_state=fresh
    model._source_first=first
    model._source_inverse=inverse
    model._equal_events=bs.ShortTermState(jnp.asarray(True))
    # Runtime invokes instance hooks. Kinetic updates never inspect V_post in
    # the eight whitelisted models, including the NMDA (voltage block is in current).
    model.apply_events=MethodType(group_events,model)
    model.pre_integral=MethodType(group_kinetics,model)


def group_events(self,payload,V_post=None):
    reduced=payload[self._source_first]
    events=payload.to_decimal(u.uS)>0
    equal=jnp.all(events==(reduced.to_decimal(u.uS)>0)[self._source_inverse])
    self._equal_events.value=self._equal_events.value & equal
    self._source_state.apply_events(reduced,None)


def group_kinetics(self,V_post=None):
    # Materialize only the open-state variables required for g and current.
    # Currents, temperature and the NMDA voltage block run on original sites.
    small=self._source_state
    small.pre_integral(None)
    def copy_open(dst,src):
        value=src.value[self._source_inverse]
        dst.value=jnp.where(self._equal_events.value,value,jnp.nan)
    if hasattr(self,'alpha1_states'):
        for name in ('alpha1_states','alpha6_states'):
            if not hasattr(self,name):continue
            for i in (6,7):
                copy_open(getattr(self,name)[i],getattr(small,name)[i])
    else:copy_open(self.O,small.O)


def install(net):
    blocks=defaultdict(list)
    # delivery_blocks contains only live (axon) sources. Scheduled MF relays
    # and the GoC initializer enter by a second path. Both kinds may share
    # the same runtime layout, so enumerate the original connect calls once.
    for pop,entry in net.populations.items():
        if entry.kind!='cell':continue
        cell=entry.cell
        store=cell._get_synapse_store()
        for view in cell.connections._call_views():
            kinds=np.unique(view.synapse_type)
            if len(kinds)!=1:raise ValueError('Mixed layout')
            layout_id=store.layout_id(str(kinds[0]))
            delays=np.asarray(view.delay.to_decimal(u.ms))
            if not np.isfinite(delays).all() or np.any(delays<0):raise ValueError('Invalid delay')
            # Group by exact delay before any rounding to the time grid.
            _,delay_group=np.unique(delays,return_inverse=True)
            blocks[(pop,layout_id)].append(SimpleNamespace(
                pre_index=view.source_index,flat_target_index=store.runtime_rows(view.synapse_id),
                delay_steps=delay_group.reshape(-1),weight=view.weight))
    report={}
    for (pop,layout_id),group in blocks.items():
        model=net.populations[pop].cell._runtime.get_runtime_node(layout_id)
        if type(model) not in ALLOWED:raise TypeError(type(model))
        n=int(net.populations[pop].cell._event_layout(layout_id).n_active)
        first,inverse=mapping(group,n)
        use=len(first)*2<n
        if use:group_node(model,first,inverse)
        key=f'{pop}/{layout_id}/{type(model).__name__}'
        report[key]=dict(contacts=int(n),independent_histories=len(first),shared=use)
    if not any(v['shared'] for v in report.values()):raise RuntimeError('No equivalent inputs')
    return report


def instrument():
    import record
    base=record.recording
    def setup(net,*a,**kw):
        scan=base(net,*a,**kw)
        net._source_layouts=install(net)
        print('equivalent sources',net._source_layouts,flush=True)
        return scan
    record.recording=setup
