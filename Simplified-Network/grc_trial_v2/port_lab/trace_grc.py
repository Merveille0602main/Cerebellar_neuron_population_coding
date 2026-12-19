"""Local calibrated GrC equations. Inspect and specialize pointwise kernels only."""
import os
from pathlib import Path
import numpy as np
import reduced
import brainunit as u
import brainstate as bs
import braincell as bc
from braincell._multi_compartment import currents
from braincell.filter import branch_in
from braincell.channel._base import HH,Markov
import jax
import jax.numpy as jnp
from hashlib import sha256
from collections import Counter
import sparse_kinetics,low_memory,model_v1
from protocol import GRC


def refnet(n=1):
    gr=reduced.PaperGranuleCell(temperature_celsius=32.,fold_pf=True,name=GRC,pop_size=(n,)).build().cell
    gr.paint(branch_in('name',tuple(f'dendrite_{j}' for j in range(4))),
         bc.mech.Channel('IL',name='dendritic_tonic_GABA',
                         g_max=.00019*(u.siemens/u.cm**2),E=-70.*u.mV))
    net=bc.Network()
    net.add_population(GRC,gr)
    return net,gr


def mechanisms(gr):
    ca=dict(gr._family_ion_nodes())[('ion_channels','ca')]
    out={}
    for prop in ca.diffeq_species:
        out['ca.'+prop]=(getattr(ca,prop),tuple(range(64)))
    for path,wrapped in gr._family_channel_nodes():
        node=getattr(wrapped,'_channel',wrapped)
        if isinstance(node,HH):
            variables=tuple(g.name for g in node._iter_gates())
        elif isinstance(node,Markov):
            variables=node.state_names
        elif type(node).__name__=='IL':
            variables=()
        else:raise ValueError((path,type(node)))
        g=np.asarray(u.get_mantissa(node.g_max))
        idx=tuple(np.flatnonzero(g[0]!=0).tolist())
        assert idx and np.all(g==g[0])
        for prop in variables:
            key='.'.join(path)+'.'+prop
            if key in out:raise ValueError(key)
            out[key]=(getattr(node,prop),idx)
    return dict(sorted(out.items()))


def fingerprint(m):
    data={}
    for name,(state,idx) in m.items():
        raw=state.value
        assert raw.ndim==2 and raw.shape[1]==64,(name,raw.shape)
        x=np.asarray(u.get_mantissa(raw))
        assert np.all(np.isfinite(x)) and np.all(x==x[0])
        data[name]=(str(u.get_unit(raw)),idx,[float(x[0,i]) for i in idx])
    return data


def local_functions(gr,ms,dt):
    states=[a for a,_ in ms.values()]
    init=[s.value for s in states]
    values=[u.get_mantissa(x) for x in init]
    def load(args):
        for s,x,v in zip(states,args,init,strict=True):
            s.restore_value(u.Quantity(x,v.unit) if isinstance(v,u.Quantity) else x)
    def reset():
        for s,x in zip(states,init,strict=True):
            s.restore_value(x)
    def step(v,w,*args):
        load(args)
        with bs.StateTraceStack(),bs.environ.context(t=0.*u.ms,dt=dt*u.ms):
            gr.cache_ion_total_currents(v*u.mV)
            gr._update_ion_channel_families(w*u.mV)
            gr.clear_ion_total_current_cache()
        out=tuple(u.get_mantissa(s.value) for s in states)
        reset()
        return out
    def read(v,*args):
        load(args)
        def rate(x):
            y=currents._density_current_cv(gr,V_cv=x*u.mV)/gr._current_capacitance()
            return y.to_decimal(u.mV/u.ms)
        with bs.StateTraceStack(),bs.environ.context(t=0.*u.ms,dt=dt*u.ms):
            I,dI=jax.jvp(rate,(v,),(jnp.ones_like(v),))
        reset()
        return dI,I-dI*v
    return values,step,read


def encode(graph):
    # Record elementwise JAX operations without pickle or executable source.
    table=[]
    def add(row):
        table.append(row)
        return len(table)-1
    def const(x):
        a=np.asarray(x)
        if a.size not in (1,64):
            raise ValueError(('Constant shape',a.shape))
        return add(['const',a.reshape(-1).tolist()])
    def visit(g,inputs):
        j=g.jaxpr
        env=dict(zip(j.invars,inputs,strict=True))
        env.update({k:const(v) for k,v in zip(j.constvars,g.consts,strict=True)})
        def val(v):
            return const(v.val) if hasattr(v,'val') else env[v]
        for eq in j.eqns:
            args=list(map(val,eq.invars))
            op=eq.primitive.name
            if op in ('jit','pjit'):
                ids=visit(eq.params['jaxpr'],args)
            elif op=='custom_jvp_call':
                ids=visit(eq.params['call_jaxpr'],args)
            else:
                if len(eq.outvars)!=1:raise ValueError(op)
                out=eq.outvars[0].aval
                if out.shape not in ((),(1,),(1,1),(64,),(1,64)):
                    raise ValueError((op,out.shape))
                detail={k:str(v) for k,v in eq.params.items()}
                ids=[add([op,args,detail,str(out.dtype)])]
            env.update(dict(zip(eq.outvars,ids,strict=True)))
        return list(map(val,j.outvars))
    outs=visit(graph,[add(['input',i]) for i in range(len(graph.jaxpr.invars))])
    print('encoded',Counter(x[0] for x in table))
    return dict(nodes=table,outputs=outs)


def summarize(jaxpr):
    print('operators',Counter(eq.primitive.name for eq in jaxpr.eqns))
    print('constants',Counter((np.shape(x),str(np.asarray(x).dtype)) for x in jaxpr.consts))
    print('outputs',Counter(v.aval.shape for v in jaxpr.jaxpr.outvars))


def build(dt):
    net,gr=refnet()
    net.prepare_run(dt=dt*u.ms)
    ms=mechanisms(gr)
    states=fingerprint(ms)
    print('init',len(ms),[(k,x[0],x[1][0],x[1][-1]) for k,x in states.items()
              if k.endswith(('C1','.m','.O','.Ci'))])
    values,step,read=local_functions(gr,ms,dt)
    v=gr.V.value.to_decimal(u.mV)
    use=jax.make_jaxpr(step)(v,v,*values)
    summarize(use)
    coeff=jax.make_jaxpr(read)(v,*values)
    summarize(coeff)
    return gr,ms,states,use,coeff


def init():
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()


def capture(dest):
    import json
    init()
    with model_v1.profile():
        gr,ms,states,kin,coef=build(.025)
        for k,d in states.items():print(k,d[0],d[1][0],d[1][-1],d[2][0])
        bundle=dict(states=states,jax=jax.__version__,braincell=bc.__version__,
            step25=encode(kin),read=encode(coef))
        values,step,read=local_functions(gr,ms,.0125)
        v=gr.V.value.to_decimal(u.mV)
        bundle['step125']=encode(jax.make_jaxpr(step)(v,v,*values))
        dest.write_text(json.dumps(bundle,allow_nan=False))


if __name__=='__main__':
    import sys
    capture(Path(sys.argv[1]))
