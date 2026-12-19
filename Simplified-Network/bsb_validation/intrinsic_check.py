"""Before the first presynaptic spike there is a quasi-isolated no-gap cell."""
import argparse,time
import numpy as np
import brainstate as bs
import jax
import network
from network import layer,bc,u
from protocol import GRC,GOC,SIM,DT
from braincell.filter import branch_in
import record,sparse_kinetics,low_memory
from streams import write_result,read_author
from pathlib import Path

REF=SIM/'runs/bsb_reference/events'


def run(factor,tonic,folder,ais_kv3=False,nav_reset=False):
    t0=time.perf_counter()
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    low_memory.install()
    files='oscillations_4Hz_noGap'
    e,meta=read_author(REF/(files+'.npz'))
    cfg=next(iter(meta['config']['simulations'].values()))
    if not meta['whole_hash_verified'] or 'gap_goc' in cfg['connection_models']:
        raise ValueError('Require no-gap reference')
    dt=DT/factor
    n=35*40*factor
    c,m=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
    if ais_kv3:
        from dbbs_candidate import add_ais_kv3
        add_ais_kv3(c[GOC],m[GOC])
    if tonic:
        c[GRC].paint(branch_in('name',tuple('dendrite_'+str(i) for i in range(4))),
            bc.mech.Channel('IL',name='dendritic_tonic_GABA',g_max=.00019*(u.siemens/u.cm**2),E=-70.*u.mV))
    net=bc.Network()
    for pop in (GRC,GOC):net.add_population(pop,c[pop])
    print('built',dt,tonic,time.perf_counter()-t0,flush=True)
    scan=record.recording(net,dt,n,np.array([0]))
    ca,out=jax.block_until_ready(scan(0))
    obs={'dt_ms':dt,'tonic':tonic,'t_C':32,'device':jax.devices()[0].device_kind,'record':meta['file']}
    obs['ais_kv3']=ais_kv3
    obs['reference_nav_reset']=nav_reset
    saved={}
    with np.load(REF/'waveforms'/(files+'_volt.npz')) as v:
        for pop,(flags,voltage,bad) in zip((GRC,GOC),out,strict=True):
            if np.any(bad):raise FloatingPointError(pop)
            own=np.asarray(voltage).ravel()
            times=(np.flatnonzero(np.asarray(flags).ravel()&2)+1)*dt
            target=v[pop+'_quiet_mV'][:35].mean(1)
            model=own[40*factor-1::40*factor]
            error=model[:20]-target[:20]
            first=np.min(e[pop].ms)
            obs[pop]=dict(first_archive_ms=first,first_solo_ms=times[0] if len(times) else None,
                          absolute_error_first20_mV=np.abs(error).mean(),
                          signed_error_first20_mV=error.mean(),spikes_to_35ms=times,
                          voltage_at20_mV=model[19],reference_at20_mV=target[19])
            saved[pop+'_V']=own
            saved[pop+'_observed_ms']=target
            print(pop,obs[pop],flush=True)
    folder.mkdir(exist_ok=True,parents=True)
    id=f'solo_{factor}_'+('on' if tonic else 'off')
    if ais_kv3:id+='_ais'
    if nav_reset:id+='_nav'
    obs['wall_s']=time.perf_counter()-t0
    write_result(folder/(id+'.json'),obs)
    np.savez_compressed(folder/(id+'.npz'),**saved)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--factor',type=int,default=1,choices=[1,2,4])
    p.add_argument('--tonic',action='store_true')
    p.add_argument('--ais-kv3',action='store_true')
    p.add_argument('--nav-reset',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    from contextlib import nullcontext
    from dbbs_candidate import reference_nav_reset
    with reference_nav_reset() if args.nav_reset else nullcontext():
        run(args.factor,args.tonic,args.out,args.ais_kv3,args.nav_reset)
