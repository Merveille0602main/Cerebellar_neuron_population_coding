"""Recompute Fig. 5 GrC observables with both phasic and tonic GABA-A disabled.

The only surviving path into a GrC is MF -> glomerulus -> AMPA/NMDA. The
calibrated GrCs are identical and their four dendrites are exchangeable.
Cells sharing the same unordered quartet of MFs reuse one deterministic
solution; results are expanded back to all cell IDs and original branches.
"""
import os, time, json, sys
from pathlib import Path
from cohort import *
import trace_grc as t
from prepare import unblocked_cell
from warm import W
from network import BinnedEventSequence,layer,bc,LocsetMask,u
import jax,jax.numpy as jnp
import packed,record,equal_inputs,cable

NSTEP=400

def setup(arm):
    mf,ends=connections()
    uniq,j,rev=np.unique(np.sort(mf,axis=1),axis=0,return_index=True,return_inverse=True)
    rev=rev.ravel()
    assert len(j)==1591 and np.all(np.diff(uniq,axis=1)>0)
    for idx in PROBE:
        j[rev[idx]]=idx
    if arm=='tonic':
        # Verify all archive probes in the target cohort, plus an evenly spaced subset
        # and explicitly repeated MF sets, without grouping by synaptic histories.
        with np.load(BASE/'no_grc_gaba/members.npz') as f:
            take=np.flatnonzero(np.isin(IN,f['probes']))
        j=np.unique(np.r_[take,PROBE,np.arange(0,len(IDS),37),np.flatnonzero(rev==rev[PROBE[3]])])
        rev=np.arange(len(j))
        target=j
    else:
        target=np.arange(len(IDS))
    net,gr=(t.refnet if arm=='tonic' else unblocked_cell)(len(j))
    mapping=layer._folded_mapping(ROOT/'data/morphologies.hdf5',gr.morphology)
    br,_=layer._locations(mapping,ends.ravel())
    br=br.reshape(-1,4)
    np.testing.assert_array_equal(np.unique(np.sort(br,axis=1),axis=0),[[1,2,3,4]])
    at=np.argsort(br,axis=1)
    bybranch=np.take_along_axis(mf,at,axis=1)
    orient=(bybranch[target,:,None]==bybranch[j[rev],None,:]).argmax(2)
    np.testing.assert_array_equal(np.take_along_axis(bybranch[j[rev]],orient,axis=1),bybranch[target])
    probes=rev[np.searchsorted(target,PROBE)]
    np.testing.assert_array_equal(IDS[j[probes]],EX)
    used=np.unique(mf[j])
    src=BinnedEventSequence.from_times([np.array([])*u.ms for _ in range(len(used)+1)],
        dt_ms=DT,duration_ms=pr.SENSORY_END,max_unique_sources=len(used)+1)
    net.add_population('mf_and_split_burst',src)
    pre=[];rows=[];sites=[]
    for row,orig in enumerate(j):
        b=br[orig];g=mf[orig]
        stim=np.isin(g,pr.BURST_IDS)
        b=np.r_[b,b[stim]]
        pre.extend(np.r_[np.searchsorted(used,g),np.full(stim.sum(),len(used),int)])
        rows.extend([row]*len(b))
        sites.append(LocsetMask.from_columns(b,np.full(len(b),.5)))
    kinds=('DBBS2GrCAMPA','DBBS2GrCNMDA')
    spec=getattr(bc.mech,'SynapseSpec',bc.mech.Synapse)
    gr[np.arange(len(j))].place(sites,*(spec(k,name=k,temperature_celsius=32.) for k in kinds))
    for kind in kinds:
        syn=gr.synapses[kind]
        np.testing.assert_array_equal(syn.population_index,rows)
        c=net.connect('arrival_'+kind,source=src[np.asarray(pre)],synapse=syn,delay=0.*u.ms)
        np.testing.assert_array_equal(c.source_index,pre)
    solver=packed.Forward(W/arm,DT).attach(gr)
    scan=record.recording(net,DT,NSTEP,probes)
    meta=solver.reset(gr)
    if arm!='tonic':
        meta['history']=equal_inputs.install(net)
    assert np.ptp(np.asarray(gr.V.value.to_decimal(u.mV)))==0
    print('prepared',arm,len(j),flush=True)
    # Trace the scan with empty input, then install all warmed voltage, gate and
    # Ca states. AMPA and NMDA stay exactly at their closed equilibrium in silence.
    jax.block_until_ready(scan(208000-NSTEP))
    for _ in range(360):
        if (OUT/f'warm_{arm}.npz').is_file():break
        time.sleep(2)
    with np.load(OUT/f'warm_{arm}.npz') as z:
        assert str(z['hash'])==meta['header_sha256'] and int(z['tick'])==pr.WARM*40
        def broadcast(key,shape):
            return jnp.broadcast_to(jnp.asarray(z[key]),shape)
        gr.V.value=broadcast('v',gr.V.value.shape)*u.mV
        for key in ('x','a','b'):
            state=getattr(solver,key)
            state.value=broadcast(key,state.value.shape)
        solver.ca.value=broadcast('ca',solver.ca.value.shape)*u.mM
    meta.update(arm=arm,dt=DT,representatives=len(j),cells=len(target),device=jax.devices()[0].device_kind,
         braincell=bc.__version__,jax=jax.__version__,source_sha256=sha(__file__),
         warm_sha256=sha(OUT/f'warm_{arm}.npz'),mf_sources=len(used),probe_ids=EX.tolist(),
         phasic=False,tonic=arm=='tonic',receivers=list(kinds),per_kind=len(pre))
    (OUT/f'run_{arm}.json').write_text(json.dumps(meta,indent=2))
    print('setup',arm,len(j),len(used),len(pre),'probes',probes,flush=True)
    def set_input(seed):
        p=schedule(seed)
        burst=np.rint(np.array(pr.BURST_MS)*40).astype(np.int32)
        trains=[p[a][~np.isin(p[a],burst)] if a in pr.BURST_IDS else p[a] for a in used]
        for a,pulse in zip(used,trains,strict=True):
            if a in pr.BURST_IDS:
                np.testing.assert_array_equal(np.sort(np.r_[pulse,burst]),p[a])
        t.model_v1.set_checked(src,[*trains,burst])
        return pr.token(p)
    return scan,net,target,j,rev,orient,probes,set_input,solver

def run(arm):
    start=time.monotonic()
    t.init()
    cable.install()
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    with t.model_v1.profile(tonic=arm=='tonic'):
        scan,net,target,j,rev,orient,probes,inputs,solver=setup(arm)
        tracked=scan.tracked(208000)
        assert all(any(r is s for r in tracked) for s in (solver.x,solver.a,solver.b,solver.host.V))
        restore,nstates=record.checkpoint(net,scan,208000)
        print('compiled',arm,nstates,round(time.monotonic()-start,2),flush=True)
        for seed in (SEEDS if arm=='off' else SEEDS[:1]):
            path=OUT/f'{arm}_{seed}.npz'
            if path.exists():
                with np.load(path) as z:
                    assert str(z['source'])==sha(__file__) and str(z['mf_hash'])==pr.token(schedule(seed))
                continue
            restore()
            key=inputs(seed)
            t0=time.monotonic()
            voltage=[];ca=np.zeros((len(j),4));ticks=[];cols=[];ca_probe=[]
            for a in range(pr.WARM,pr.SENSORY_END,NSTEP//40):
                total,((bits,v,bad),)=scan(a*40)
                total,bits,v,bad=map(np.asarray,(total,bits,v,bad))
                if bad.any() or not np.all(np.isfinite(total)):
                    raise FloatingPointError((seed,a))
                if a>=6000:ca+=total
                ca_probe.append(total[probes]*1000/NSTEP)
                if a>=5490:voltage.append(v)
                timeix,which=np.where((bits&2)!=0)
                ticks.append(timeix+1+a*40);cols.append(which)
                if a==5200 or (a+10)%100==0:
                    print(arm,seed,a+10,round(time.monotonic()-t0,2),flush=True)
            assert int(net.populations[pr.GRC].cell.current_time.to_decimal(u.ms)+.01)==6500
            tick=np.concatenate(ticks);ix=np.concatenate(cols)
            sp,lat=metrics(tick/40,ix,len(j))
            v=np.concatenate(voltage)[399:-1]
            assert v.shape==(40000,4)
            for k,c in enumerate(probes):
                up=np.flatnonzero((v[1:,k]>=-20)&(v[:-1,k]<-20))+1
                obs=tick[(ix==c)&(tick>220000)&(tick<260000)]-220000
                np.testing.assert_array_equal(up,obs)
            ca=ca/20.
            assert np.isfinite(ca).all() and np.all(ca>0)
            data=dict(ids=IDS[target],drive=D[target],mf_hash=key,source=sha(__file__),seed=seed,
                representative=IDS[j],index=rev,branch_map=orient,spike_ticks=tick,spike_index=ix,
                voltage_mV=v,probe_ids=EX,counts=sp[rev],first_ms=lat[rev],
                ca_uM=np.take_along_axis(ca[rev],orient,axis=1),probe_ca_10ms=np.array(ca_probe),
                steps=20000,dt=DT)
            if arm=='tonic':
                validate(data,target)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**data)
            tmp.replace(path)
            print('saved',seed,[round(data['counts'][D[target]==k].mean(),4) for k in range(1,5)],flush=True)

def validate(data,target):
    with np.load(PAIR/'burst_calibrated_no_grc_gaba.npz') as z:
        for key,var in [('counts','grc_spikes'),('first_ms','grc_latency_20'),('ca_uM','grc_mean_ca_uM_by_dendrite')]:
            ref=z[var][0,IN[target]]
            if key=='first_ms':ref[~np.isfinite(ref)]=np.nan
            print(key,np.nanmax(abs(ref-data[key])),flush=True)
            np.testing.assert_allclose(data[key],ref,atol=1e-6,rtol=1e-6,equal_nan=True)
    v=model_trace('no_grc_gaba')
    print('max mV',np.max(np.abs(data['voltage_mV']-v)),flush=True)
    np.testing.assert_allclose(data['voltage_mV'],v,atol=.002,rtol=1e-6)

if __name__=='__main__':
    run(sys.argv[1])
