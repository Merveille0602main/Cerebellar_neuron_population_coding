"""Isolated Golgi pacemaking and adaptation from a 5.2 s unstimulated interval.

All 70 GoCs in the gabazine_nogap example share the same 51 discharge
times before the earliest external drive. These are a single deterministic
reference waveform, never 70 independent samples from a population.
"""
from pathlib import Path
import argparse,json,hashlib,time
from contextlib import nullcontext
import numpy as np
from protocol import SIM,GOC,GRC,DT,WARM,STEPS
from streams import write_result

BASE=Path(__file__).resolve().parent


def reference(folder):
    p=folder/'sensory_burst_gabazine_nogap_go.npz'
    meta=json.loads(p.with_suffix('.json').read_text())
    if meta['zenodo']!=7235095 or hashlib.sha256(p.read_bytes()).hexdigest()!=meta['output_sha256']:
        raise ValueError('Unverified reference extract')
    cfg=next(iter(meta['config']['simulations'].values()))
    assert not {'golgi_to_golgi','gap_goc'}.intersection(cfg['connection_models'])
    assert min(x['parameters']['start'] for x in cfg['devices'].values() if 'start' in x.get('parameters',{}))==WARM
    with np.load(p) as d:
        at=d[GOC+'_ms']
        ix=d[GOC+'_index']
        ids=d[GOC+'_ids']
    np.testing.assert_array_equal(ids,np.arange(70))
    tracks=[at[(ix==i)&(at<WARM)] for i in range(70)]
    for y in tracks[1:]:np.testing.assert_array_equal(tracks[0],y)
    return np.rint(tracks[0]/DT).astype(int)


def nrn(root):
    from go_volley import cell
    from neuron import h
    m=cell(root)
    v=h.Vector().record(m.soma[0](.5)._ref_v)
    h.finitialize(-65.)
    for k in range(WARM//100):
        for _ in range(STEPS*100):h.fadvance()
        if k%5==0:print('nrn',100*(k+1),flush=True)
    return np.array(v).copy()


def brain(fix):
    from network import layer,bc,u
    import brainstate as bs
    import jax,jax.numpy as jnp
    import sparse_kinetics
    from dbbs_candidate import reference_nav_reset,add_ais_kv3
    bs.environ.set(precision=64)
    sparse_kinetics.install(extended=True)
    with reference_nav_reset() if fix else nullcontext():
        cells,morph=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
        c=cells[GOC]
        if fix:add_ais_kv3(c,morph[GOC])
        net=bc.Network()
        net.add_population(GOC,c)
        net.prepare_run(dt=DT*u.ms)
        assert c.n_cv==317
        @bs.transform.jit
        def step(grid):
            def one(t):
                c._set_current_time(t*u.ms)
                net.update()
                return c.V.value[0,0].to_decimal(u.mV)
            return bs.transform.for_loop(one,grid)
        volts=[np.asarray([-65.])]
        for start in range(0,WARM,100):
            grid=jnp.asarray(np.arange(start*STEPS,(start+100)*STEPS)*DT)
            volts.append(np.asarray(jax.block_until_ready(step(grid))))
            if start%500==0:
                print('candidate' if fix else 'baseline',start+100,flush=True)
        return np.concatenate(volts)


def stats(ticks):
    x=ticks*DT
    intervals=np.diff(x)
    return dict(events=len(ticks),times_ms=x,initial_isi_ms=intervals[0],last_isi_ms=intervals[-1],
                first_1000ms_events=int((x<1000).sum()),last_1000ms_events=int((x>WARM-1000).sum()),
                last10_isi_mean_ms=intervals[-10:].mean(),last10_isi_SD_ms=intervals[-10:].std(),
                first_isi_Hz=1000./intervals[0],last_isi_Hz=1000./intervals[-1])


def run(args):
    start=time.monotonic()
    ref=reference(args.events)
    v=nrn(args.root) if args.method=='neuron' else brain(args.method=='corrected')
    if v.shape!=(WARM*STEPS+1,) or not np.isfinite(v).all():raise ValueError('Invalid soma voltage')
    raw=np.flatnonzero((v[:-1]<-20.)&(v[1:]>=-20.))+1
    z=raw[raw<WARM*STEPS]
    n=min(len(z),len(ref))
    error=(z[:n]-ref[:n])*DT
    data=dict(temperature_C=32.,dt_ms=DT,simulated_ms=WARM,method=args.method,author=stats(ref),model=stats(z),
         compared_in_order=n,same_tick_in_order=int((error==0).sum()),max_abs_deviation_ms=abs(error).max(),
         mae_ms=abs(error).mean(),last_common_signed_error_ms=error[-1],
         wall_s=time.monotonic()-start)
    print('events',len(z),'last_isi_ms',np.diff(z)[-1]*DT,'mae_ms',data['mae_ms'],flush=True)
    out=args.out/('pacemaker_'+args.method)
    write_result(out.with_suffix('.json'),data)
    np.savez_compressed(out.with_suffix('.npz'),soma_mV=v[::4],stride_ms=4.*DT)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=['neuron','baseline','corrected'])
    p.add_argument('--events',type=Path,default=SIM/'runs/bsb_reference/events')
    p.add_argument('--out',type=Path,default=BASE/'results/mechanism/solo')
    p.add_argument('--root',type=Path)
    run(p.parse_args())
