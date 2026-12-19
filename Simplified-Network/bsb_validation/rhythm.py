"""Fig. 3a and Fig. 4 metrics, including controls for ambiguous estimators."""
import numpy as np
from scipy import fft,signal,stats
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from protocol import GOC,GRC,MF,positions,ids_for,pairs,STEPS
from streams import rates,summary,Events


def power(y):
    y=np.asarray(y,float)
    w=signal.windows.blackman(len(y))
    return 2./len(y)*abs(fft.rfft((y-y.mean())*w))**2


def fft_reference(spikes,start,end):
    """Author script, including dropping trailing silent bins and first 5 frequencies."""
    t=spikes.ms/1000.
    crop=t[(t>start/1000.)&(t<end/1000.)] - start/1000.
    width=.0025
    count=np.bincount(np.floor(crop/width).astype(int))
    n=len(count)
    if n//2<56:
        return np.empty(0),np.empty(0),np.empty(0),n
    hz=fft.fftfreq(n,width)[5:n//2]
    raw=2./n*abs(fft.fft(count*signal.windows.blackman(n))[5:n//2])**2
    return hz,raw,signal.savgol_filter(raw,51,6),n


def dominant(freq,spec,left,right):
    idx=np.flatnonzero((freq>=left)&(freq<=right))
    if not idx.size or np.max(spec[idx])<=0:
        return None
    k=idx[np.argmax(spec[idx])]
    return {'Hz':float(freq[k]),'power':float(spec[k])}


def oscillation(spikes,start,end,nnull=199,seed=706):
    if end-start!=4000:
        raise ValueError("The oscillation protocol requires 4 s")
    hz,reference,smooth,n=fft_reference(spikes,start,end)
    i,j=signal.find_peaks(smooth,prominence=0.)
    candidates=[k for k in i if 3<=hz[k]<=40 and smooth[k]>0]
    local_low=[(float(hz[k]),float(smooth[k])) for k in candidates if hz[k]<=15]
    theta=[k for k in candidates if 5<=hz[k]<=10]
    theta_best=max(theta,key=lambda k:smooth[k],default=None)
    peaks=[(float(hz[k]),float(smooth[k])) for k in sorted(candidates,key=lambda k:-smooth[k])[:8]]
    e=spikes.window(start,end)
    bins=np.floor((e.ms-start)/2.5).astype(int)
    m=1600
    y=np.bincount(bins,minlength=m)
    f=fft.rfftfreq(m,.0025)
    p=power(y)
    band=(f>=5)&(f<=10)
    mask=(f>=3)&(f<=30)
    rng=np.random.default_rng(seed)
    null=[]
    for _ in range(nnull):
        # Independently shift each cell's full binned train, preserving its
        # count and circular autocorrelation. Test the maximum over theta.
        shifts=rng.integers(m,size=e.n)
        z=np.bincount((bins+shifts[e.ix])%m,minlength=m)
        null.append(np.max(power(z)[band]))
    null=np.asarray(null)
    pvalue=(1+int(np.count_nonzero(null>=p[band].max())))/(nnull+1) if nnull else None
    results=dict(author_bins=n,author_smooth_max_3_30=dominant(hz,smooth,3,30),
                 author_smooth_local_3_15_Hz_power=local_low,
                 author_smooth_theta_local=None if theta_best is None else dict(
                     Hz=float(hz[theta_best]),power=float(smooth[theta_best])),
                 author_smooth_local_peaks_Hz_power=peaks,
                 fixed_bins=m,fixed_peak_3_30=dominant(f,p,3,30),fixed_peak_5_10=dominant(f,p,5,10),
                 fixed_ratio_5_10_over_3_30=float(p[band].sum()/p[mask].sum()) if p[mask].sum() else None,
                 null='independent circular shifts of binned cell trains',
                 null_seed=seed,null_reps=nnull,p_theta_max=pvalue,
                 half_sec_rates_Hz=(y.reshape(8,200).sum(1)*2/e.n).tolist())
    arrays=dict(author_Hz=hz,author_raw=reference,author_smooth=smooth,
                fixed_Hz=f,fixed_power=p,count=y,theta_null_max=null)
    return results,arrays


def graph():
    xyz=positions(GOC)
    distance=cdist(xyz,xyz)
    near=(distance<100)&~np.eye(len(xyz),dtype=bool)
    contacts=np.zeros_like(distance)
    ix=np.searchsorted(ids_for(GOC),pairs('gap_goc'))
    np.add.at(contacts,tuple(ix.T),1)
    np.testing.assert_array_equal(contacts,contacts.T)
    np.fill_diagonal(contacts,0.)
    cost=np.divide(1.,contacts,out=np.zeros_like(contacts),where=contacts>0)
    electro=shortest_path(cost,directed=False)
    assert np.isfinite(electro).all()
    direct=near&(contacts>0)
    indirect=near&(contacts==0)
    assert (int(direct.sum()),int(indirect.sum()))==(384,842)
    return xyz,near,direct,indirect,electro


def crosscor(trains,bin_ms,step_ms,span_ms):
    """Exact sum of per-bin minima for every pair and offset.

    A contribution from the r-th spike of train i in a bin is counted iff
    train j has at least r spikes there. Empty trains yield zero overlaps.
    No circular wrap and no interpolation.
    """
    if any(np.any(np.diff(x)<0) or np.any(x<0) for x in trains):
        raise ValueError('Need sorted nonnegative spike times')
    n=len(trains)
    delta=np.arange(0.,2*span_ms,step_ms)
    rows=np.flatnonzero([len(t)>0 for t in trains])
    counts=np.array([len(t) for t in trains])
    first=np.cumsum(counts)-counts
    a=np.concatenate(trains)
    out=np.zeros((n,n,len(delta)),dtype=float)
    if not len(a): return delta-span_ms,out
    reference=np.array([np.bincount(np.floor((t+span_ms)/bin_ms).astype(int),
        minlength=int((a.max()+2*span_ms)/bin_ms)+3) for t in trains],dtype=np.int32)
    offsets=np.arange(len(a))
    chunk=max(1,min(len(delta),1200000//max(len(a),1)))
    for at in range(0,len(delta),chunk):
        d=delta[at:at+chunk]
        b=np.floor((a[None,:]+d[:,None])/bin_ms).astype(np.int32)
        start=np.ones(b.shape,dtype=bool)
        start[:,1:]=b[:,1:]!=b[:,:-1]
        start[:,first[rows]]=True
        order=offsets[None,:]-np.maximum.accumulate(np.where(start,offsets[None,:],0),axis=1)
        for j in range(n):
            both=reference[j,b]>order
            out[rows,j,at:at+len(d)]=np.add.reduceat(both,first[rows],axis=1,dtype=np.int32).T
    return delta-span_ms,out


def zvalues(c):
    scale=np.std(c,axis=-1,keepdims=True)
    return np.divide(c-c.mean(axis=-1,keepdims=True),scale,
                     out=np.full_like(c,np.nan,dtype=float),where=scale>0)


def nearest(a,b):
    """Distance to closest target spike for each source spike."""
    if not len(b): return np.full(len(a),np.inf)
    ix=np.searchsorted(b,a)
    return np.minimum(abs(b[np.maximum(0,ix-1)]-a),abs(b[np.minimum(ix,len(b)-1)]-a))


def coincidence(trains,near):
    windows=np.arange(0.,5.5,.5)
    lengths=np.array(list(map(len,trains)),float)
    n=len(trains)
    matrix=np.full((n,n,len(windows)),np.nan)
    all_counts=np.zeros((n,n))
    for i,x in enumerate(trains):
        if not len(x):continue
        for j,y in enumerate(trains):
            if i==j:continue
            matrix[i,j]=(nearest(x,y)[:,None]<=windows).mean(axis=0)
            # The Methods also describe an all-cross-pairs count for |lag|<5 ms.
            all_counts[i,j]=np.sum(np.searchsorted(y,x+5.,side='left')-
                                  np.searchsorted(y,x-5.,side='right'))/len(x)
    selected=near&(lengths[:,None]>0)
    v=matrix[selected]
    nvalid=int(selected.sum())
    weights=lengths[np.where(selected)[0]]
    frac=np.average(v,axis=0,weights=weights) if nvalid else np.full(len(windows),np.nan)
    summary0=dict(ordered_pairs=nvalid,nonfiring_sources=int((lengths==0).sum()),
                  mean_fraction=float(v[:,-1].mean()) if nvalid else None,
                  weighted_fraction=float(frac[-1]) if nvalid else None,
                  weighted_denominator=int(weights.sum()),
                  weighted_numerator=int(np.rint(np.dot(weights,v[:,-1]))),
                  all_pairs_per_source=float(all_counts[selected].mean()) if nvalid else None,
                  all_pairs_weighted=float(np.average(all_counts[selected],weights=weights)) if nvalid else None,
                  sem_descriptive=float(v[:,-1].std()/np.sqrt(nvalid)) if nvalid else None)
    return summary0,dict(windows=windows,coincidence=matrix,all_pairs_per_source=all_counts,
                         weighted=frac,source_lengths=lengths)


def cc_pairs(z,mask,lag):
    selected=z[mask]
    selected=selected[np.isfinite(selected).all(axis=1)]
    mean=selected.mean(0) if len(selected) else np.full_like(lag,np.nan)
    def peak(lo,hi):
        good=np.where((lag>=lo)&(lag<=hi)&np.isfinite(mean))[0]
        if not len(good):return None
        i=good[np.argmax(mean[good])]
        return [round(float(lag[i]),3),float(mean[i])]
    return dict(n_used=len(selected),n_available=int(mask.sum()),
                negative_ms_z=peak(-2.5,-.4),positive_ms_z=peak(.4,2.5),
                zero_z=float(mean[np.abs(lag).argmin()]) if len(selected) else None), mean


def spatial(trains,weights,xyz):
    # Horizontal plane is x/z in the BSB coordinate system.
    delta=xyz[None,:,[0,2]]-xyz[:,None,[0,2]]
    valid=np.isfinite(weights)&(weights>0)&~np.eye(len(xyz),dtype=bool)
    x,z=np.mgrid[-250:251:5,-180:181:5]
    if valid.sum()>4 and np.linalg.matrix_rank(np.cov(delta[valid].T))==2:
        kde=stats.gaussian_kde(delta[valid].T,weights=weights[valid])
        density=kde(np.stack([x.ravel(),z.ravel()])).reshape(x.shape)
    else:
        density=np.full(x.shape,np.nan)
    return dict(kde_x=x,kde_z=z,density=density)


def synchrony(trains):
    xyz,near,direct,indirect,dist=graph()
    base,raw=coincidence(trains,near)
    raw.update(spatial(trains,raw['coincidence'][:,:,-1],xyz))
    lag,c=crosscor(trains,5.,.5,100.)
    z=zvalues(c)
    central=(lag>=-2.5)&(lag<2.5)
    peak=z[:,:,central].max(axis=-1)
    wide=z.max(axis=-1)
    valid=(dist>0)&np.isfinite(peak)
    xline=np.linspace(dist[dist>0].min(),dist.max(),100)
    def trend(mat):
        means=[]
        for x in xline:
            take=valid&(dist>=x-.2)&(dist<x+.2)
            means.append(mat[take].mean() if take.any() else np.nan)
        return np.array(means)
    rho=None
    if valid.sum()>2 and np.ptp(peak[valid])>0:
        rho=float(stats.spearmanr(dist[valid],peak[valid]).statistic)
    overall=raw['coincidence'][:,:,-1]
    result={'coincidence5':base,'spearman_electrotonic_vs_central_peak':rho,
            'all_pairs_mean_fraction':float(np.nanmean(overall)) if np.isfinite(overall).any() else None,
            'valid_distance_pairs':int(valid.sum())}
    raw.update(electrotonic=dist,znear=peak,zfull=wide,dist_grid=xline,
               znear_trend=trend(peak),zfull_trend=trend(wide),near=near,direct=direct)
    lag,c=crosscor(trains,.5,.1,5.)
    z=zvalues(c)
    raw['lag_ms']=lag
    for key,select in (('direct',direct),('indirect',indirect),('all_near',near)):
        result[key],raw['cc_'+key]=cc_pairs(z,select,lag)
    return result,raw


def uniform_control(trains,duration,seed):
    rng=np.random.default_rng(seed)
    return [np.sort(rng.uniform(0.,duration,len(x))) for x in trains]


def population_coherence(gr,go):
    """Descriptive only. Seven overlapping 1 s segments of the same 4 s run."""
    gr=np.asarray(gr,float)
    go=np.asarray(go,float)
    if gr.shape!=(1600,) or go.shape!=(1600,):raise ValueError('Need two aligned 4 s traces')
    args=dict(fs=400.,window='hann',nperseg=400,noverlap=200,detrend='constant')
    f,gg=signal.welch(gr,**args)
    _,oo=signal.welch(go,**args)
    _,cross=signal.csd(gr,go,**args)
    coh=np.divide(abs(cross)**2,gg*oo,out=np.full_like(gg,np.nan),where=gg*oo>0)
    valid=np.flatnonzero((f>=5)&(f<=10)&np.isfinite(coh))
    z=dict(bin_width_Hz=1.,segments=7,overlap_fraction=.5,
           estimate='descriptive magnitude-squared coherence, CSD = conj(GrC)*GoC',
           theta_max_Hz=None,theta_max=None,at_10_Hz=None,theta_mean=None,phase_at_max_rad=None)
    if len(valid):
        ix=valid[np.argmax(coh[valid])]
        z.update(theta_max_Hz=float(f[ix]),theta_max=float(coh[ix]),
                 at_10_Hz=float(coh[10]) if np.isfinite(coh[10]) else None,
                 theta_mean=float(coh[valid].mean()),phase_at_max_rad=float(np.angle(cross[ix])))
    return z,dict(coherence_Hz=f,coherence=coh,csd=cross)


def rest_suite(events,start,seed=706):
    out={'start':start,'duration_ms':4000,'rate':rates(events,start,start+4000),
         'initial500':rates(events,start,start+500),'oscillations':{}}
    data={}
    for p in (GRC,GOC,MF):
        out['oscillations'][p],x=oscillation(events[p],start,start+4000,seed=seed)
        data.update({p+'_'+k:v for k,v in x.items()})
    out['GrC_GoC_coherence'],series=population_coherence(data[GRC+'_count'],data[GOC+'_count'])
    data.update(series)
    trains=events[GOC].window(start,start+4000).tracks()
    tracks=[t-start for t in trains]
    for condition,tr in [('observed',tracks),('uniform',uniform_control(tracks,4000,seed))]:
        out[condition],x=synchrony(tr)
        data.update({condition+'_'+k:v for k,v in x.items()})
    return out,data
