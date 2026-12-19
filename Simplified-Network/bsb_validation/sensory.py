"""BSB sensory-burst observables and prespecified sensitivity measures."""
import numpy as np
from protocol import MF,GL,GOC,GRC,BURST_IDS,BURST_MS,STIM,ids_for,pairs,anatomy
from streams import N,Events,rates,summary


def add_burst(background):
    indices=np.searchsorted(ids_for(MF),BURST_IDS)
    return Events(np.r_[background.ix,np.repeat(indices,5)],
                  np.r_[background.ms,np.tile(BURST_MS,len(indices))],background.n)


def verify_author_stimulus(ev,meta):
    cfg=next(iter(meta['config']['simulations'].values()))
    dev=cfg['devices']['mossy_fiber_sensory_burst']
    if (set(dev['targets'])!=set(BURST_IDS) or tuple(dev['spike_times'])!=BURST_MS
        or cfg['devices']['background']['parameters']['interval']!=250):
        raise ValueError('Unexpected original stimulus')
    # The HDF5 extract contains background MF events only, not the burst device.
    return {**ev,MF:add_burst(ev[MF])}


def psth(e):
    bins=np.arange(-500,501,5)
    t=e.ms-STIM
    y=np.histogram(t[(t>=-500)&(t<500)],bins)[0]/e.n
    return bins[:-1],y


def incoming(response,route,pre,post):
    conn=pairs(route)
    source=ids_for(pre)
    target=ids_for(post)
    return np.bincount(np.searchsorted(target,conn[:,1]),
                       weights=response[pre][np.searchsorted(source,conn[:,0])],minlength=len(target))


def model_fit(X,y,tags):
    M=np.column_stack((np.ones(len(y)),X))
    coeff,_,rank,_=np.linalg.lstsq(M,y,rcond=None)
    pred=M@coeff
    v=((y-y.mean())**2).sum()
    return dict(n=len(y),rank=int(rank),intercept=float(coeff[0]),coefficients=dict(zip(tags,coeff[1:])),
                R2=float(1.-np.sum((y-pred)**2)/v) if v>0 else None)


def fit_responses(runs):
    """Table S1, contact-weighted input counts from presynaptic spikes, not currents."""
    response={}
    for p in (MF,GRC,GOC):
        # The regression explicitly uses both endpoints, unlike the panel-b count.
        response[p]=np.mean([np.bincount(t[p].ix[(t[p].ms>=STIM)&(t[p].ms<=STIM+40)],
                                       minlength=N[p]) for t in runs],axis=0)
    relay=pairs('mossy_to_glomerulus')
    response[GL]=response[MF][np.searchsorted(ids_for(MF),relay[np.argsort(relay[:,1]),0])]
    paths={GRC:[('glomerulus_to_granule',GL),('golgi_to_granule',GOC)],
           GOC:[('glomerulus_to_golgi',GL),('ascending_axon_to_golgi',GRC),
                ('parallel_fiber_to_golgi',GRC),('golgi_to_golgi',GOC)]}
    fit={}
    for pop,rows in paths.items():
        tags=[k for k,source in rows]
        a=np.column_stack([incoming(response,k,source,pop) for k,source in rows])
        y=response[pop]/.04
        fit[pop]=model_fit(a,y,tags)
        if pop==GRC:
            use=a[:,0]>4
            if np.any(use):
                fit['grc_fig3c']=model_fit(a[use],y[use],tags)
    return fit


def goc_summary(e):
    peak=np.full(N[GOC],np.nan)
    pause=np.full(N[GOC],np.nan)
    count=np.zeros(N[GOC],int)
    for i,t in enumerate(e.tracks()):
        during=t[(t>STIM)&(t<STIM+40)]
        after=t[(t>=STIM+40)&(t<STIM+500)]
        count[i]=len(during)
        if len(during)>=2:
            isi=np.diff(during)
            if np.any(isi<=0): raise ValueError('Nonpositive GoC ISI')
            peak[i]=1000./np.min(isi)
        if len(after) and len(during):
            pause[i]=after[0]-during[-1]
    return peak,pause,count


def nmi(x,y,jitter=False,seed=985):
    from ennemi import estimate_mi
    x=np.asarray(x,dtype=float).ravel()
    y=np.asarray(y,dtype=float).ravel()
    if x.shape!=y.shape:raise ValueError("Mismatch in NMI dimensions")
    use=np.isfinite(x)&np.isfinite(y)
    x=x[use]
    y=y[use]
    if len(y)<5 or not np.ptp(y) or not np.ptp(x):
        return None
    if jitter:
        y=y+np.random.default_rng(seed).normal(0.,1.e-6,len(y))
    value=float(estimate_mi(y,x,normalize=True)[0,0])
    return value if np.isfinite(value) else None


def finite_mean(y,axis):
    valid=np.isfinite(y)
    total=np.sum(np.where(valid,y,0.),axis=axis)
    return np.divide(total,valid.sum(axis=axis),out=np.full_like(total,np.nan),where=valid.any(axis=axis))


def sensory_suite(trials,calcium=None,compute_mi=True):
    """Trials include the actual superimposed MF pulse train. No post-hoc selection."""
    n=len(trials)
    if not n:raise ValueError('Need trials')
    active,drive,inner=anatomy()
    out={'repeats':n,'stimulated_glomeruli':len(active),'grc_by_active_dendrites':{},
         'baseline':[], 'window_Hz':{},'regression':fit_responses(trials)}
    data={'drive':drive,'inner':inner}
    for p in (MF,GRC,GOC):
        rows=[psth(r[p]) for r in trials]
        data['psth_left_ms']=rows[0][0]
        data[p+'_psth']=np.stack([t[1] for t in rows])
        out['window_Hz'][p]={}
        for a,b in ((-500,0),(0,20),(0,40),(40,100),(100,200),(200,500)):
            z=[len(r[p].window(STIM+a,STIM+b,False).ms)*1000/(N[p]*(b-a)) for r in trials]
            out['window_Hz'][p][f'{a}_{b}']=summary(z)
    response=[]
    lat20=[]
    lat40=[]
    exact=[]
    gc=[]
    file_max=[]
    for i,r in enumerate(trials):
        out['baseline'].append(rates(r,5500,6000))
        ev=r[GRC].window(STIM,STIM+40)
        response.append(ev.counts())
        lat20.append(r[GRC].window(STIM,STIM+20).first(STIM))
        lat40.append(ev.first(STIM))
        high=np.flatnonzero(drive==4)
        tt=ev.tracks()
        for j in high:
            t=tt[j]
            # Five independent causal windows, respecting nonuniform pulse spacing.
            correct=[bool(np.any((t>k)&(t<k+4.))) for k in BURST_MS]
            exact.append(all(correct))
        gc.append(goc_summary(r[GOC]))
        isi=[np.min(np.diff(t)) for t in r[GOC].tracks() if len(t)>1]
        file_max.append(1000./min(isi) if isi and min(isi)>0 else None)
    counts=np.stack(response)
    latency=np.stack(lat20)
    late=np.stack(lat40)
    peak,pause,gnum=[np.stack(x) for x in zip(*gc)]
    data.update(grc_spikes=counts,grc_latency_20=latency,grc_latency_40=late,
                goc_spikes=gnum,goc_peak_Hz=peak,goc_postburst_interval_ms=pause)
    active_counts=np.sum(counts>0,axis=1)
    fraction=active_counts/N[GRC]
    out['activated_grc_40ms']=dict(**summary(active_counts),per_trial=active_counts,
                                   fraction=summary(fraction))
    out['activated_inner_40ms']=summary(np.sum(counts[:,inner]>0,axis=1))
    out['four_claws_five_causal_windows']=dict(success=int(sum(exact)),n=len(exact))
    out['four_claws_exactly_five_spikes']=int(np.sum(counts[:,drive==4]==5))
    out['four_claws_first_under2ms']=int(np.sum(late[:,drive==4]<2.))
    avg=finite_mean(peak,axis=0)
    aggregate=summary(avg[np.isfinite(avg)])
    out['goc']=dict(cell_mean_peak_Hz=aggregate,eligible_cell_trials=int(np.isfinite(peak).sum()),
                    whole_file_max_Hz=file_max,
                    whole_file_max_summary_Hz=summary([v for v in file_max if v is not None]),
                    peak_Hz_all_eligible=summary(peak[np.isfinite(peak)]),
                    counts_per_cell=summary(gnum.ravel()),max_count=int(gnum.max()),
                    median_interval_after_burst_ms=float(np.nanmedian(pause)) if np.isfinite(pause).any() else None,
                    interval_samples=int(np.isfinite(pause).sum()))
    out['baseline_replicates']={p:{field:summary([v[p][field] for v in out['baseline']])
                                  for field in ('mean','SD','silent')} for p in (MF,GRC,GOC)}
    out['activity_by_trial']=[]
    for v,r in enumerate(trials):
        cell=r[GRC]
        act=counts[v]>0
        evoked=inner&(drive>0)
        early=evoked&np.isfinite(latency[v])
        response=counts[v,evoked]
        out['activity_by_trial'].append({
            'grc_active':int(act.sum()),
            'grc_baseline_Hz':out['baseline'][v][GRC]['mean'],
            'grc_40_100_Hz':len(cell.window(STIM+40,STIM+100,False).ms)/(.06*cell.n),
            'grc_active_drive_spikes':float(response.mean()),
            'grc_active_drive_first20_ms':float(latency[v,early].mean()) if early.any() else None,
            'grc_active_drive_first20_fraction':float(early.sum()/evoked.sum()),
            'goc_40_spikes':float(gnum[v].mean()),
            'goc_eligible_peak_Hz':float(np.nanmean(peak[v])) if np.any(np.isfinite(peak[v])) else None,
            'goc_eligible':int(np.sum(np.isfinite(peak[v]))),
        })
    # Within-neuron variability across trials. Exclude the unstimulated
    # group from this diagnostic, independently of observed responses.
    evoked=inner&(drive>0)
    out['grc_within_cell_SD_spikes']=summary(np.std(counts[:,evoked],axis=0))
    x=np.broadcast_to(drive[inner],(n,inner.sum()))
    if calcium is not None:
        calcium=np.asarray(calcium)
        if calcium.shape!=(n,N[GRC],4) or not np.isfinite(calcium).all():
            raise ValueError('Expected 500 ms Ca average in all four dendrites')
        data['grc_mean_ca_uM_by_dendrite']=calcium
        # Use all four dendrites and a seeded one-per-cell sensitivity summary.
        dca=calcium.mean(-1)
        which=np.random.default_rng(818).integers(4,size=(n,N[GRC],1))
        one=np.take_along_axis(calcium,which,axis=2)[...,0]
        out['ca_min_uM']=float(calcium.min())
    for d in range(5):
        mask=inner&(drive==d)
        z=counts[:,mask]
        l=latency[:,mask]
        w=late[:,mask]
        row=dict(cells=int(mask.sum()),cell_trials=int(z.size),spikes=summary(z.ravel()),
                 active_fraction=summary((z>0).mean(1)),latency_ms_20=summary(l[np.isfinite(l)]),
                 latency_ms_40=summary(w[np.isfinite(w)]),mean_trial_count=summary(z.mean(1)))
        if calcium is not None:
            row.update(mean_ca_uM=summary(dca[:,mask].ravel()),single_ca_uM=summary(one[:,mask].ravel()))
        out['grc_by_active_dendrites'][d]=row
    if compute_mi:
        out['NMI']={'spikes':nmi(x,counts[:,inner],jitter=True),
                    'latency':nmi(x[x!=0],latency[:,inner][x!=0])}
        if calcium is not None:
            out['NMI'].update(mean_ca=nmi(x,dca[:,inner]),single_ca=nmi(x,one[:,inner]))
    return out,data
