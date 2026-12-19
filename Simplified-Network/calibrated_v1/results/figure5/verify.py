"""Cross-check the acceleration assumptions against archived, ungrouped trajectories."""
from cohort import *
from summary import collect_raw,spikecheck,group_stats

def history():
    mf,ends=connections()
    u,j,rev=np.unique(np.sort(mf,axis=1),axis=0,return_index=True,return_inverse=True)
    rev=rev.ravel()
    # The archived 28,615 cells were advanced individually. Use the subset in 5b.
    with np.load(PAIR/'burst_calibrated_no_grc_gaba.npz') as z:
        c=z['grc_spikes'][:,IN]
        f=z['grc_latency_20'][:,IN]
        ca=z['grc_mean_ca_uM_by_dendrite'][:,IN].mean(axis=-1)
    a=ca[:,j[rev]]
    b=f[:,j[rev]]
    fc=np.isfinite(f)&np.isfinite(b)
    diff=dict(count_differences=int(np.count_nonzero(c!=c[:,j[rev]])),
        latency_inclusion_differences=int(np.count_nonzero(np.isfinite(f)!=np.isfinite(b))),
        latency_max_difference_ms=float(np.max(np.abs(f[fc]-b[fc]))),
        ca_max_diff_uM=float(np.max(abs(a-ca))), ca_mean_abs_diff_uM=float(np.mean(abs(a-ca))))
    keys=[pr.token(schedule(seed)) for seed in SEEDS]
    assert len(set(keys))==len(SEEDS)
    phys={}
    for arm in ('control','gabazine'):
        with np.load(REF/'events'/('sensory_burst_'+arm+'.npz')) as z:
            t=z['mossy_fibers_ms']
            phys[arm]=int(np.sum((t>=5500)&(t<6500)))
    res=dict(ids=EX.tolist(),n_cells=len(D),n_quartets=len(u),n_groups=np.bincount(D).tolist(),
        n_quartets_by_stimulated_dendrite_count=np.bincount(D[j]).tolist(),
        repeated_cell_trials=len(keys)*(len(D)-len(j)),no_grc_gaba_history=diff,
        paired_mf_hashes=dict(zip(map(str,SEEDS),keys)),archived_bsb_mf_background_events_1s=phys)
    print(json.dumps({k:v for k,v in res.items() if k!='paired_mf_hashes'},indent=2),flush=True)
    return res

def verify():
    res=history()
    with np.load(OUT/'tonic_318.npz') as z:
        sel=np.searchsorted(ALL,z['ids'])
        np.testing.assert_array_equal(z['ids'],ALL[sel])
        with np.load(PAIR/'burst_calibrated_no_grc_gaba.npz') as ref:
            num=ref['grc_spikes'][0,sel];lat=ref['grc_latency_20'][0,sel]
            ca=ref['grc_mean_ca_uM_by_dendrite'][0,sel]
            lat[~np.isfinite(lat)]=np.nan
            np.testing.assert_allclose(num,z['counts'],rtol=0,atol=0)
            np.testing.assert_allclose(lat,z['first_ms'],rtol=0,atol=1e-8,equal_nan=True)
            np.testing.assert_allclose(ca,z['ca_uM'],rtol=1e-6,atol=1e-6)
            res['replay_vs_partial_318']=dict(cells=len(sel),count_unequal=int(np.sum(z['counts']!=num)),
                first_ms_error=float(np.nanmax(abs(z['first_ms']-lat))),
                four_dendrites_ca_max_abs_error_uM=float(np.max(abs(z['ca_uM']-ca))),
                selected_somas_max_abs_error_mV=float(np.max(abs(z['voltage_mV']-model_trace('no_grc_gaba')))))
    with np.load(OUT/'fig5b_cell_trials.npz') as z:
        tags=['bsb_control','bsb_full','calibrated_control','calibrated_partial','calibrated_full']
        q={k:[z[k+'_'+m] if k+'_'+m in z else None for m in ('spikes_40ms','latency_ms','ca_uM')] for k in tags}
        with np.load(OUT/'fig5a_data.npz') as v:
            assert len(spikecheck({k:v[k] for k in tags},q))==20
        groups=group_stats(q)
        assert len(groups)==76
    off=json.loads((OUT/'run_off.json').read_text())
    assert off['phasic']==off['tonic']==False and off['n_cv']==64
    assert off['source_sha256']==sha(OUT/'run.py')
    assert off['receivers']==['DBBS2GrCAMPA','DBBS2GrCNMDA']
    res['off']=off
    res['raw_input_hashes']={str(p.relative_to(ROOT)):sha(p) for p in [
        REF/'plots/selection.py',REF/'plots/grc_traces.py',REF/'plots/grc_activation_overlap.py',
        REF/'plots/grc_latency_overlap.py',REF/'plots/grc_calcium_overlap.py',
        *[pr.SPEC/f'connectivity/{k}.npz' for k in ('mossy_to_glomerulus','glomerulus_to_granule')],
        ROOT/'calibrated_v1/model_v1.py',ROOT/'bsb_validation/dbbs_candidate.py',
        *[OUT/f'off_{s}.npz' for s in SEEDS],OUT/'bsb_voltage.npz',OUT/'published_5b.csv']}
    (OUT/'verification.json').write_text(json.dumps(res,indent=2))
    print(res['replay_vs_partial_318'])
if __name__=='__main__':verify()
