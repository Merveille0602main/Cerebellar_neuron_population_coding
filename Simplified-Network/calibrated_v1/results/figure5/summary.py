"""Calculate and verify paper-window observations, keeping raw and digitized values separate."""
from cohort import *
import csv

METRICS=('spikes_40ms','latency_ms','ca_uM')
def csvout(path,rows):
    with (OUT/path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

def collect_raw():
    tables={}
    with np.load(OUT/'bsb_voltage.npz') as z:
        np.testing.assert_array_equal(z['ids'],EX)
        traces={'bsb_control':z['control_mV'],'bsb_full':z['gabazine_mV']}
    for ver in ('bsb','calibrated'):
        for cond in ('control','no_grc_gaba'):
            label=ver+'_'+('control' if cond=='control' else ('full' if ver=='bsb' else 'partial'))
            if ver=='bsb':
                folder=REF/'events'
                trials=sorted(folder.glob('results_sensory_burst_*.npz')) if cond=='control' else [folder/'sensory_burst_gabazine.npz']
            else:
                trials=list(SEEDS)
                traces[label]=model_trace(cond)
            ca=[];num=[];lat=[]
            for item in trials:
                if ver=='bsb':
                    meta=json.loads(item.with_suffix('.json').read_text())
                    assert meta['whole_hash_verified'] and sha(item)==meta['output_sha256']
                    with np.load(item) as z:
                        np.testing.assert_array_equal(z['granule_cell_ids'],ALL)
                        t=z['granule_cell_ms'];ix=z['granule_cell_index']
                else:
                    a=BASE/cond/f'burst_{item}'
                    with np.load(a/'block_06000.npz') as z:
                        keep=(z['gr_mask']&2)!=0
                        t=z['gr_at'][keep]/40;ix=z['gr_ix'][keep]
                    with np.load(a/'calcium.npz') as z:
                        assert z['steps']==20000
                        ca.append(z['mean_uM'][IN])
                c,l=metrics(t,ix,len(ALL))
                num.append(c[IN]);lat.append(l[IN])
            sp=np.stack(num); first=np.stack(lat)
            checks=(PAIR/f'burst_{ver}_{cond}.npz')
            with np.load(checks) as z:
                np.testing.assert_array_equal(z['drive'],DRIVE)
                np.testing.assert_array_equal(z['inner'],INNER)
                np.testing.assert_array_equal(z['grc_spikes'][:,IN],sp)
                old=z['grc_latency_20'][:,IN]
                old[~np.isfinite(old)]=np.nan
                np.testing.assert_allclose(old,first,rtol=0,atol=1e-8,equal_nan=True)
                if ca:np.testing.assert_allclose(z['grc_mean_ca_uM_by_dendrite'][:,IN],ca,rtol=1e-6,atol=1e-6)
            tables[label]=[sp,first,np.mean(np.stack(ca),axis=-1) if ca else None]
    return tables,traces

def threshold_check():
    # Audit the same soma in all seeds, holding the primary detector fixed.
    rows=[]
    for seed in SEEDS:
        with np.load(OUT/f'off_{seed}.npz') as z:
            v=z['voltage_mV'][20000:21601,3]
            assert z['probe_ids'][3]==6002
            pk=np.flatnonzero((v[1:-1]>v[:-2])&(v[1:-1]>=v[2:]))+1
            pk=pk[v[pk]>-30.]
            row=dict(seed=seed,grc_id=6002,arm='calibrated_full',
                     local_peak_times_ms=' '.join(f'{i/40:.3f}' for i in pk),
                     local_peak_values_mV=' '.join(f'{v[i]:.4f}' for i in pk))
            for th in (-25,-21,-20,-19,-10,0):
                row['count_at_'+str(th)+'_mV']=np.count_nonzero((v[:-2]<th)&(v[1:-1]>=th))
            assert row['count_at_-20_mV']==z['counts'][PROBE[3]]
            rows.append(row)
    csvout('threshold_6002.csv',rows)

def recomputed():
    nums=[];first=[];ca=[];tokens=[]
    for i,seed in enumerate(SEEDS):
        with np.load(OUT/f'off_{seed}.npz') as z:
            assert str(z['mf_hash'])==pr.token(schedule(seed)) and int(z['seed'])==seed
            assert int(z['steps'])==20000 and float(z['dt'])==DT
            np.testing.assert_array_equal(z['ids'],IDS)
            np.testing.assert_array_equal(z['drive'],D)
            np.testing.assert_array_equal(z['probe_ids'],EX)
            tokens.append(str(z['mf_hash']))
            c,l=metrics(z['spike_ticks']/40,z['spike_index'],len(z['representative']))
            np.testing.assert_array_equal(z['counts'],c[z['index']])
            np.testing.assert_allclose(z['first_ms'],l[z['index']],equal_nan=True)
            np.testing.assert_allclose(z['probe_ca_10ms'][80:].mean(axis=0),z['ca_uM'][PROBE])
            if i==0:v=z['voltage_mV']
            nums.append(z['counts']);first.append(z['first_ms']);ca.append(z['ca_uM'].mean(axis=1))
    assert len(set(tokens))==10
    return [np.stack(nums),np.stack(first),np.stack(ca)],v

def group_stats(tables):
    rows=[]
    for dataset,values in tables.items():
        for m,metric in enumerate(METRICS):
            if values[m] is None:continue
            for d in range(1,5):
                flat=values[m][:,D==d].ravel()
                use=flat[np.isfinite(flat)]
                rows.append(dict(source=dataset,metric=metric,drive=d,n_cells=int((D==d).sum()),n_trials=len(values[m]),
                    n_included=len(use),mean=float(use.mean()),sd=float(np.std(use,ddof=0)),origin='simulation'))
    with (OUT/'published_5b.csv').open() as f:
        for r in csv.DictReader(f):
            arm=r['arm']
            d=int(r['drive'])
            rows.append(dict(source='paper_'+arm,metric=r['metric'],drive=d,n_cells=int((D==d).sum()),n_trials='',
                n_included='',mean=float(r['mean']),sd=float(r['sd']),origin='digitized'))
    raw={(r['source'],r['metric'],r['drive']):r for r in rows}
    errors={}
    for m in METRICS[:2]:
        for key in ('mean','sd'):
            dif=[abs(raw['bsb_control',m,d][key]-raw['paper_control',m,d][key]) for d in range(1,5)]
            errors[m+'_'+key]=max(dif)
    print('control digital reference errors',errors)
    return rows

def spikecheck(traces,tables):
    rows=[]
    for name,voltages in traces.items():
        assert voltages.shape==(40000,4) and np.isfinite(voltages).all()
        for k,num in enumerate(EX):
            v=voltages[:,k]
            evt=(np.flatnonzero((v[:-1]<-20)&(v[1:]>=-20))+1)/40-500.
            sel=evt[(evt>0)&(evt<40)]
            first=min(sel[sel<20],default=np.nan)
            assert tables[name][0][0,PROBE[k]]==len(sel)
            np.testing.assert_allclose(first,tables[name][1][0,PROBE[k]],atol=.0251,equal_nan=True)
            rows.append(dict(dataset=name,grc_id=num,drive=k+1,spikes_40ms=len(sel),latency_ms=first,
               event_ms_from_onset_in_40ms=' '.join(f'{t:.3f}' for t in sel),
               all_event_ms_from_window_start=' '.join(f'{t+500:.3f}' for t in evt)))
    return rows

def paired(tables):
    # Seed is the unit for changes. The latency panels describe conditional
    # distributions, so the trial means are calculated on each group's responders.
    trial=[];contrast=[]
    for m,metric in enumerate(METRICS):
        for d in range(1,5):
            data={arm:tables['calibrated_'+arm][m][:,D==d] for arm in ('control','partial','full')}
            means={arm:np.nanmean(x,axis=1) for arm,x in data.items()}
            for i,seed in enumerate(SEEDS):
                trial.append(dict(seed=seed,drive=d,metric=metric,**{k:v[i] for k,v in means.items()},
                    **{k+'_included':np.isfinite(x[i]).sum() for k,x in data.items()}))
            for aa,b in [('partial','control'),('full','partial'),('full','control')]:
                delta=means[aa]-means[b]
                contrast.append(dict(metric=metric,drive=d,contrast=aa+'_minus_'+b,n_inputs=len(delta),
                    mean_difference=delta.mean(),sd_between_inputs=delta.std(ddof=1),smallest=delta.min(),
                    largest=delta.max(),n_increase=(delta>0).sum(),n_decrease=(delta<0).sum()))
    csvout('inputs.csv',trial)
    csvout('paired_effects.csv',contrast)

def main():
    tables,traces=collect_raw()
    tables['calibrated_full'],traces['calibrated_full']=recomputed()
    csvout('fig5b_data.csv',group_stats(tables))
    csvout('fig5a_spikes.csv',spikecheck(traces,tables))
    paired(tables)
    threshold_check()
    np.savez_compressed(OUT/'fig5a_data.npz',**traces,grc_ids=EX,actual_time_ms=np.arange(40000)/40,
                        plotted_time_ms=np.linspace(5500,6500,40000)-5500)
    np.savez_compressed(OUT/'fig5b_cell_trials.npz',ids=IDS,drive=D,calibrated_seeds=SEEDS,
        **{name+'_'+m:x for name,values in tables.items() for m,x in zip(METRICS,values) if x is not None})
if __name__=='__main__':main()
