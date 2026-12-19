"""BrainCell closed-loop Golgi subnetwork during the no-excitation interval.

The additional disconnected GrC only supplies the common scan's calcium
recorder. Its spikes never enter the network. No author spike or voltage
trace is used as input. The 70 cells generate all their own axonal events.
"""
import time,argparse,sys
from pathlib import Path
import numpy as np
from network import layer,bc,NativeJunction,u
from protocol import GRC,GOC,DT,SPEC,SIM,ids_for
from historical_profile import goc_profile
from dbbs_candidate import DBBS2GoCGABADefault
from go_trace import compare
import brainstate as bs
import jax
import sparse_kinetics,record,low_memory
from streams import write_result


def make(gap):
    ids={GRC:np.array([0]),GOC:ids_for(GOC)}
    bank,morph=layer._make_cells(SIM/'assets/braincell',ids,32.,-65.,fold_pf=True)
    net=bc.Network()
    for key in [GRC,GOC]:
        net.add_population(key,bank[key])
    shapes=SIM/'data/morphologies.hdf5'
    mapping={GOC:layer.build_morphology_mapping(shapes,'GolgiCell',morph[GOC])}
    route,=[r for r in layer.ROUTES if r.name=='golgi_to_golgi']
    path=layer._load_contacts(SPEC)[route.name]
    pp=layer._place_route(None,bank,mapping,ids,route,path,temperature_celsius=32.,
                          receiver_mode='contact',grc_gaba_scales=None)
    layer._connect_route(net,route,pp,record_synapses=False)
    assert net.connections.n_rows==181476
    meta={}
    if gap:
        junction=NativeJunction.install(net,bank[GOC],SPEC,shapes,record_voltage=False)
        meta=junction.metadata()
        meta.pop('current_measurement',None)
        assert meta['physical_contacts']==1041
    return net,meta


def run(a):
    start=time.monotonic()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    if a.shared:
        sys.path.insert(0,str(Path(__file__).resolve().parent/'acceleration'))
        import equal_inputs
        equal_inputs.ALLOWED=equal_inputs.ALLOWED+(DBBS2GoCGABADefault,)
        equal_inputs.instrument()
    gap=a.gap!='none'
    end=a.end
    with goc_profile(chem_center=a.chemical=='center',gap_center=a.gap=='center'):
        net,meta=make(gap)
        print('built',a.gap,meta,flush=True)
        scan=record.recording(net,DT,200,np.asarray([0]))
        blocks=[np.full((1,70),-65.)]
        codes=[]
        for left in range(0,end,5):
            ca,out=jax.block_until_ready(scan(left*40))
            if np.any(np.asarray(out[0][0])):raise ValueError('Unexpected discharge of recorder GrC')
            flags,y,bad=map(np.asarray,out[1])
            if np.any(bad) or y.shape!=(200,70):raise FloatingPointError('Unusable recording')
            blocks.append(y)
            codes.append(flags)
            print('BrainCell',left+5,'ms  elapsed',round(time.monotonic()-start,1),flush=True)
    v=np.concatenate(blocks).T
    np.testing.assert_array_equal((np.concatenate(codes).T&2)>0,(v[:,:-1]<-20.)&(v[:,1:]>=-20.))
    with np.load(a.root/'go_gap.npz') as d:ref=d['control' if gap else 'no_gap'][:,:end*40+1]
    r=compare(v,ref)
    r.update(braincell=bc.__version__,jax=jax.__version__,device=jax.devices()[0].device_kind,
             kind='closed_loop',dt_ms=DT,temperature_C=32.,end_ms=end,n_cells=70,
             gap=a.gap,gap_metadata=meta,chemical_location=a.chemical,chemical_contacts=181476,
             shared=getattr(net,'_source_layouts',{}),gmax_pS=918.807,wall_s=time.monotonic()-start)
    print('Events',r['same_tick'],r['model_events'],r['reference_events'],r['windows'],flush=True)
    write_result(a.out.with_suffix('.json'),r)
    np.savez_compressed(a.out.with_suffix('.npz'),model=v,author=ref)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gap',choices=['none','center','arc'],required=True)
    p.add_argument('--chemical',choices=['center','arc'],default='center')
    p.add_argument('--shared',action='store_true')
    p.add_argument('--end',type=int,choices=(35,90,200),default=200)
    run(p.parse_args())
