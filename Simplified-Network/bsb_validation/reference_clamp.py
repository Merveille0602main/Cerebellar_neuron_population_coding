"""Clamp the historical NMODL point processes in NEURON, one contact at a time."""
from pathlib import Path
import argparse, json
import numpy as np
import neuron
from neuron import h

# The legacy GoC template requests gmax, while the MOD publishes gmaxA1.
# Measure both explicit assignments, never silently set a nonexistent field.
PARAM={
    'gl_gr_ampa':('AMPA__granule',dict(U=.43,gmax=1400,tau_facil=5,tau_rec=8,tau_1=1)),
    'gl_gr_nmda':('NMDA__granule',dict(U=.43,gmax=23500,tau_facil=5,tau_rec=8,tau_1=1)),
    'gl_go_ampa':('AMPA__granule',{}),
    'go_nmda':('NMDA__stellate',dict(U=.43,gmax=10000,tau_facil=5,tau_rec=8,tau_1=1)),
    'aa_pf_ampa':('AMPA__0',dict(U=.4,gmax=1200,tau_facil=54,tau_rec=35.1,tau_1=30)),
    'go_gr_gaba':('GABA__granule',dict(U=.35)),
    'go_go_explicit':('GABA__0',dict(U=.42,gmaxA1=3200,tau_facil=0,tau_rec=38.7,tau_1=1,Erev=-65)),
    'go_go_default_g':('GABA__0',dict(U=.42,tau_facil=0,tau_rec=38.7,tau_1=1,Erev=-65)),
    'old_gr_ampa':('AMPA__granule',dict(U=.43,gmax=1200)),
    'old_gr_nmda':('NMDA__granule',dict(U=.43,gmax=18800)),
    'old_go_nmda':('NMDA__granule',dict(U=.42,gmax=18800)),
}
PULSES={'single':[0.],'pair10':[0.,10.],'burst':[0.,4.,8.,14.,20.],'triplet':[0.,10.,20.]}


def assay(name,bias,pulses,step):
    kind,attrs=PARAM[name]
    section=h.Section(name='isolated')
    section.L=20.
    section.diam=20.
    syn=getattr(h,'glia__dbbs_mod_collection__'+kind)(section(.5))
    for key,v in attrs.items():
        setattr(syn,key,v)
        assert np.isclose(getattr(syn,key),v)
    nc=h.NetCon(None,syn)
    nc.delay=0.
    nc.weight[0]=1.
    stim=h.SEClamp(section(.5))
    stim.dur1=200.
    stim.amp1=bias
    stim.rs=1e-5
    h.dt=step
    h.celsius=32
    h.secondorder=0
    vec={'time':h.Vector().record(h._ref_t),'v':h.Vector().record(section(.5)._ref_v),
         'i':h.Vector().record(syn._ref_ic),'g':h.Vector().record(syn._ref_g)}
    for field in ('uout','yout','zout','y_read','z_read','u_read'):
        if hasattr(syn,'_ref_'+field):
            vec[field]=h.Vector().record(getattr(syn,'_ref_'+field))
    h.finitialize(bias)
    for ms in pulses:
        nc.event(5.+ms)
    for k in range(round(155/step)):
        h.fadvance()
    arrays={k:np.asarray(v).copy() for k,v in vec.items()}
    keys=('U','tau_1','tau_facil','tau_rec','Erev','gmax','gmaxA1','gmaxA6','Cdur','kon')
    prop={k:float(getattr(syn,k)) for k in keys if hasattr(syn,k)}
    if any(not np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError(name)
    # At fixed dt, current is evaluated from the previous receptor state.
    mask=(arrays['time']>=5.-1e-7)&(arrays['time']<105.-1e-7)
    y=arrays['i'][mask]*1000
    i=np.argmax(abs(y))
    out=dict(hold_mV=bias,max_escape_mV=float(max(abs(arrays['v']-bias))),
             peak_pA=float(y[i]),peak_ms=float(i*step),charge_fC=float(y.sum()*step),
             max_g_nS=float(arrays['g'].max()/1000),params=prop)
    if out['max_escape_mV']>.001:
        raise RuntimeError('Insufficient voltage clamp')
    if 'y_read' in arrays:
        out['min_x']=float((1-arrays['y_read']-arrays['z_read']).min())
        out['max_u']=float(arrays['u_read'].max())
    return out,arrays


def main(dest):
    h.load_file('stdrun.hoc')
    h.cvode_active(0)
    results={'neuron':neuron.__version__,'deg_C':32,'secondorder':0,
             'protocols_ms':PULSES,'reference':'DBBS MOD 2.2.0b1, DBBS model 2.0 parameter candidates',
             'clamp':{},'tacit_gmax_alias':False}
    dest.mkdir(parents=True,exist_ok=True)
    for dt in (.025,.0125):
        values={}
        raw={}
        for k,(kind,_) in PARAM.items():
            values[k]={}
            hold=-40 if 'GABA' in kind else -70
            for pulse,ms in PULSES.items():
                values[k][pulse],x=assay(k,hold,ms,dt)
                for v,seq in x.items():
                    raw[k+'_'+pulse+'_'+v]=seq
            a=values[k]['single']
            print(dt,k,round(a['peak_pA'],4),round(a['charge_fC'],4),flush=True)
        results['clamp'][str(dt)]=values
        np.savez_compressed(dest/f'nrn_{dt}.npz',**raw)
    (Path(__file__).resolve().parent/'neuron_clamp.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    main(p.parse_args().output)
