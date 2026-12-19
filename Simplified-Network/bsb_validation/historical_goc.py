"""Single GoC reference from a tagged DBBS SWC and released density MODs.

Run under NEURON in the isolated directory that contains x86_64/libnrnmech.
Read only the numerical dictionaries in the model file through Python's AST.
An isolated cell is compared only *up to* the first discharge in the no-gap
network, before recurrent chemical inputs arrive.
"""
from pathlib import Path
import argparse,ast,json,hashlib
import numpy as np
import neuron
from neuron import h
from streams import write_result
from protocol import SIM,GOC

HERE=Path(__file__).resolve().parent
ASC=SIM/'assets/braincell/examples/neuron_compare/Cerebellum_mod/GoC/morphology/GoC.asc'
SCHEMES={'soma':1,'axon':74,'basal_dendrites':62,'apical_dendrites':89,'axon_initial_segment':1}
DT=.025


def section_types(source):
    tree=ast.parse(source.read_bytes())
    cls,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GolgiCell']
    fields={a.targets[0].id:a.value for a in cls.body if isinstance(a,ast.Assign)}
    tags=ast.literal_eval(fields['tags'])
    assert tags[18]==['axon','axon_initial_segment']
    assert tags[16]==['dendrites','basal_dendrites'] and tags[17]==['dendrites','apical_dendrites']
    types=fields['section_types']
    out={}
    for name,node in zip(types.keys,types.values):
        key=ast.literal_eval(name)
        if key=='axon_initial_segment':
            if node.func.id!='compose_types' or ast.literal_eval(node.args[0])!='axon':raise ValueError('Changed inheritance')
            node=node.args[1]
        out[key]=ast.literal_eval(node)
    return out


def channels():
    rows=json.loads((HERE/'intrinsic_sources.json').read_text())
    choices={}
    for k,r in rows.items():
        if not r['path'].endswith('.mod'):continue
        key,variant=k.split('__')
        selector=key if variant in ('0','granule_cell') else (key,variant)
        if selector in choices:raise ValueError('Ambiguous variant')
        choices[selector]=Path(r['path']).stem
    return choices


class Model:pass


def load(kind,swc):
    h.load_file('import3d.hoc')
    reader=h.Import3d_SWC_read() if kind=='swc' else h.Import3d_Neurolucida3()
    # Import3D expects an ASCII path even when Python permits other scripts.
    local=swc.parent/'braincell_GoC.asc'
    if kind=='asc':
        if not local.exists():local.write_bytes(ASC.read_bytes())
        if local.read_bytes()!=ASC.read_bytes():raise ValueError('ASC cache mismatch')
    reader.input(str(swc if kind=='swc' else local))
    m=Model()
    gui=h.Import3d_GUI(reader,0)
    gui.instantiate(m)
    if kind=='swc':
        groups=dict(soma=m.soma,axon=m.axon,basal_dendrites=m.dend_16,apical_dendrites=m.dend_17,
                    axon_initial_segment=m.dend_18)
    else:
        basal=set([*range(4),16,17,*range(33,42),84,*range(105,151)])
        groups=dict(soma=m.soma,axon=m.axon[1:],basal_dendrites=[s for i,s in enumerate(m.dend) if i in basal],
                    apical_dendrites=[s for i,s in enumerate(m.dend) if i not in basal],
                    axon_initial_segment=m.axon[:1])
    if {k:len(v) for k,v in groups.items()}!=SCHEMES:raise ValueError({k:len(v) for k,v in groups.items()})
    return m,groups


def setup(groups,types,ais_kv3,choices):
    detail={}
    for key,sections in groups.items():
        props=types[key]
        mechs=dict(props['mechanisms'])
        if key=='axon_initial_segment' and ais_kv3:
            mechs={**types['axon']['mechanisms'],**mechs}
        for s in sections:
            s.nseg=1+2*int(s.L/40.)
            for attr,val in props['cable'].items():setattr(s,attr,val)
            for k,values in mechs.items():
                suffix=choices[k]
                s.insert(suffix)
                for seg in s:
                    mod=getattr(seg,suffix)
                    for name,x in values.items():
                        setattr(mod,name,x)
                        if not np.isclose(getattr(mod,name),x,rtol=1e-12,atol=0):raise ValueError((name,x))
            for ion,parameters in props['ions'].items():
                setattr(s,'e'+ion,parameters['e'])
            s.cao=2.
        detail[key]=dict(n=len(sections),nseg=sum(s.nseg for s in sections),
                         length_um=sum(s.L for s in sections),
                         surface_um2=sum(seg.area() for s in sections for seg in s),
                         inserted=[choices[k] for k in mechs])
    return detail


def trial(root,kind,ais_kv3,factor=1,secondorder=0):
    m,groups=load(kind,root/'GolgiCell.swc')
    a=setup(groups,section_types(root/'golgi_cell_models.py'),ais_kv3,channels())
    h.celsius=32.
    h.dt=DT/factor
    h.secondorder=secondorder
    h.CVode().active(0)
    soma=m.soma[0](.5)
    ais=groups['axon_initial_segment'][0](.5)
    series={key:h.Vector().record(var) for key,var in [('soma_mV',soma._ref_v),('ais_mV',ais._ref_v),
                ('soma_cai_mM',soma._ref_cai),('soma_eca_mV',soma._ref_eca)]}
    h.finitialize(-65.)
    for _ in range(1400*factor):h.fadvance()
    x={k:np.array(v).copy() for k,v in series.items()}
    v=x['soma_mV']
    tt=(np.flatnonzero((v[:-1]<-20)&(v[1:]>=-20))+1)*h.dt
    if any(not np.isfinite(y).all() for y in x.values()):raise ValueError('Invalid trace')
    meta=dict(kind=kind,ais_kv3=ais_kv3,step_ms=h.dt,secondorder=int(h.secondorder),sections=a,
              n_segments=sum(t['nseg'] for t in a.values()),spike_ms=tt,
              first_ms=float(tt[0]) if len(tt) else None,at20_mV=float(v[800*factor]),
              first_eca_mV=float(x['soma_eca_mV'][0]),first_cai_mM=float(x['soma_cai_mM'][0]))
    for sec in list(m.all):h.delete_section(sec=sec)
    return meta,x


def compare(root,output):
    with np.load(root/'no_gap.npz') as rec:
        ref=rec['voltages'][0]
        assert np.max(np.ptp(rec['voltages'][:,:1162],axis=0))<1.e-8
    assert np.flatnonzero((ref[:-1]<-20)&(ref[1:]>=-20))[0]+1==1161
    results={'neuron':neuron.__version__,'temperature_C':32.,'reference_first_ms':1161*DT,
             'asc_sha256':hashlib.sha256(ASC.read_bytes()).hexdigest(),'trials':{}}
    if Path('build_sources.json').exists():
        results['compatibility_hashes']=json.loads(Path('build_sources.json').read_text())
    series={'reference_mV':ref}
    for name,kind,kv,factor,order in [
        ('swc','swc',True,1,0),('swc_no_ais_kv','swc',False,1,0),
        ('asc','asc',True,1,0),('asc_no_ais_kv','asc',False,1,0),
        ('swc_half','swc',True,2,0),('swc_quarter','swc',True,4,0),
        ('swc_second','swc',True,1,2)]:
        z,x=trial(root,kind,kv,factor,order)
        err=x['soma_mV'][::factor]-ref
        z.update(mae_mV_first20=float(abs(err[1:801]).mean()),max_mV_first20=float(abs(err[1:801]).max()),
                 mae_through_reference_spike_mV=float(abs(err[1:1162]).mean()))
        print(name,z['n_segments'],z['first_ms'],z['mae_mV_first20'],flush=True)
        results['trials'][name]=z
        series.update({name+'_'+k:a for k,a in x.items()})
    output.parent.mkdir(exist_ok=True,parents=True)
    write_result(output.with_suffix('.json'),results)
    np.savez_compressed(output.with_suffix('.npz'),**series)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    compare(a.root,a.output)
