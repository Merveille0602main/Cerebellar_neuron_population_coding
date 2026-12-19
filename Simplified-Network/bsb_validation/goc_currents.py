"""Initial current balance on identical ASC GoCs. Positive current is outward."""
from pathlib import Path
import argparse
import numpy as np
from protocol import SIM,GRC,GOC,DT,STEPS
from streams import write_result

HERE=Path(__file__).resolve().parent
FOLDER=HERE/'results/mechanism/solo'
TIMES=(0,1,5,10,20)
REGIONS={1:'soma',104:'axon',5:'axon_initial_segment',84:'basal_dendrites',123:'apical_dendrites'}
NAMES={'CaHVA':'Ca','IL':'Leak','KM':'Km'}
PARS={'Leak':'il','HCN1':'ih','HCN2':'ih','Ca':'ica','Cav3_1':'ica','Nav1_6':'ina'}


def aggregate(n,I,area):
    if not np.isfinite(I).all():raise ValueError(n)
    return dict(channel=n,area_um2=float(np.sum(area)),n=len(area),
                outward_nA=float(np.sum(I*area)*.01),mean_mA_cm2=float(np.average(I,weights=area)))


def neuron_current(root,ais):
    import historical_goc as old
    from neuron import h
    import neuron
    m,groups=old.load('asc',root/'GolgiCell.swc')
    choices=old.channels()
    sections=old.section_types(root/'golgi_cell_models.py')
    old.setup(groups,sections,ais,choices)
    h.celsius=32.
    h.dt=DT
    h.secondorder=0
    h.finitialize(-65.)
    out={'simulator':'NEURON '+neuron.__version__,'AIS_Kv3_4':ais,'series':{}}
    last=0
    for t in TIMES:
        for _ in range((t-last)*STEPS):h.fadvance()
        last=t
        h.fcurrent()
        data={}
        for region,sec in groups.items():
            props=sections[region]['mechanisms']
            if region=='axon_initial_segment' and ais:props={**sections['axon']['mechanisms'],**props}
            segs=[s for q in sec for s in q]
            area=np.array([s.area() for s in segs])
            info=dict(nseg=len(segs),area_um2=area.sum(),V=np.mean([s.v for s in segs]),
                      calcium_mM=np.mean([s.cai for s in segs]),currents={})
            for k in props:
                name=k if isinstance(k,str) else k[0]
                if name=='cdp5':continue
                def current(s):
                    mod=getattr(s,choices[k])
                    if name=='Cav2_3':
                        return s.ica-getattr(s,choices['Cav3_1']).ica
                    val=getattr(mod,PARS.get(name,'ik'))
                    if name=='Kv1_1':val+=mod.i
                    return val
                info['currents'][name]=aggregate(name,np.array([current(s) for s in segs]),area)
            data[region]=info
        out['series'][t]=data
        print('NEURON',t,data['soma']['V'],flush=True)
    return out


def brain_current(ais):
    import network,sparse_kinetics,low_memory
    from network import layer,bc,u
    import brainstate as bs
    import jax
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    cells,m=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
    go=cells[GOC]
    if ais:
        from dbbs_candidate import add_ais_kv3
        add_ais_kv3(go,m[GOC])
    net=bc.Network()
    net.add_population(GOC,go)
    net.prepare_run(dt=DT*u.ms)
    area=np.array([cv.area.to_decimal(u.um**2) for cv in go.cvs])
    if len(area)!=317:raise ValueError('Wrong discretization')
    from examples.neuron_compare.cell.goc_ma2020.parameters import dend_region_name
    names={int(b.index):'soma' for b in m[GOC].branches if b.type=='soma'}
    for j,b in enumerate(b for b in m[GOC].branches if b.type=='dendrite'):
        names[int(b.index)]='apical_dendrites' if dend_region_name(j)=='dend_apical' else 'basal_dendrites'
    for j,b in enumerate(b for b in m[GOC].branches if b.type=='axon'):
        names[int(b.index)]='axon' if j else 'axon_initial_segment'
    regions=np.array([names[int(cv.branch_id)] for cv in go.cvs])
    if any(int(np.sum(regions==r))!=n for n,r in REGIONS.items()):raise ValueError('Wrong CV regions')
    out={'simulator':'BrainCell '+bc.__version__,'AIS_Kv3_4':ais,'series':{}}
    @bs.transform.jit
    def advance(times):
        def step(t):
            go._set_current_time(t*u.ms)
            net.update()
            return go.V.value[:,0].to_decimal(u.mV)
        return bs.transform.for_loop(step,times)
    last=0
    for t in TIMES:
        for time in range(last,t):
            jax.block_until_ready(advance((time*STEPS+np.arange(STEPS))*DT))
        last=t
        data={}
        for path,wrapper in go._family_channel_nodes():
            node,args=go._channel_integration_target_and_args(path,wrapper,go.V.value)
            kind=type(node).__name__.removesuffix('_Frozen').removesuffix('_MA2020_GoC')
            name=NAMES.get(kind,kind.replace('p','_'))
            raw=getattr(wrapper,'_point_mask',getattr(node,'_point_mask',None))
            if raw is None:
                raw=next((v.point_mask for v in vars(node).values() if getattr(v,'point_mask',None) is not None),None)
            if raw is None and hasattr(node,'g_max'):
                raw=np.asarray(u.get_mantissa(node.g_max))!=0.
            mask=np.asarray(raw).reshape(-1)
            if mask.dtype!=bool or len(mask)!=317:raise ValueError((path,mask.shape,mask.dtype))
            v=go.V.value.to_decimal(u.mV)
            I=-np.asarray(node.current(*args).to_decimal(u.mA/u.cm**2))[0]
            for key in np.unique(regions[mask]):
                part=regions==key
                if not np.all(mask[part]):raise ValueError((key,name,'Partial mask'))
                info=data.setdefault(str(key),dict(nseg=int(part.sum()),area_um2=area[part].sum(),
                    V=float(np.mean(np.asarray(v)[0,part])),currents={}))
                if name in info['currents']:raise ValueError((key,name))
                info['currents'][name]=aggregate(name,I[part],area[part])
        for path,ion in go._family_ion_nodes():
            if path[-1].startswith('ca_'):
                key={'ca_soma':'soma','ca_dend_apical':'apical_dendrites','ca_dend_basal':'basal_dendrites',
                     'ca_axon_regular':'axon','ca_axon_ais':'axon_initial_segment'}[path[-1]]
                c=np.asarray(ion.Ci.value.to_decimal(u.mM)).reshape(-1)
                c=c[regions==key]
                data[key]['calcium_mM']=float(c.mean())
        out['series'][t]=data
        print('BrainCell',t,data['soma']['V'],flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('backend',choices=['neuron','braincell'])
    p.add_argument('--root',type=Path)
    p.add_argument('--ais',action='store_true')
    p.add_argument('--nav-reset',action='store_true')
    p.add_argument('--out',type=Path,default=FOLDER)
    args=p.parse_args()
    if args.nav_reset:
        if args.backend!='braincell':raise ValueError('Reset option for BrainCell only')
        import network
        from dbbs_candidate import reference_nav_reset
        with reference_nav_reset():data=brain_current(args.ais)
    else:data=neuron_current(args.root,args.ais) if args.backend=='neuron' else brain_current(args.ais)
    suffix='_nav' if args.nav_reset else ''
    write_result(args.out/f"current_{args.backend}_{'ais' if args.ais else 'old'}{suffix}.json",data)
