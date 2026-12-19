"""Sanity checks for the 4 Hz input, independent of all postsynaptic outcomes."""
from pathlib import Path
import argparse,json
import numpy as np
from protocol import MF,SEED,SEEDS,SIM,REST_BG,REST_END,plan,ids_for,token,pairs
from streams import rates,read_author,from_plan,write_result
HERE=Path(__file__).resolve().parent


def simultaneous(ix,bins,n_bins):
    """Unordered event pairs on distinct fibers falling in the same time bin."""
    def pairs(values):
        _,v=np.unique(values,return_counts=True)
        return (v*(v-1)).sum()//2
    return int(pairs(bins)-pairs(ix.astype(np.int64)*n_bins+bins))


def phase_mean(times,ix,duration,width):
    """Average same-bin count over all origins of a circular bin grid.

    Each nearby pair contributes 1-distance/width. Same-fiber contribution
    is invariant under the per-fiber circular shifts used in the null.
    """
    if duration%width or width>=duration/2:raise ValueError('Non-tiling grid')
    def score(ts):
        z=np.sort(ts)
        t=np.r_[z,z+duration]
        a=np.arange(len(z))+1
        b=np.searchsorted(t,z+width,side='left')
        acc=np.r_[0.,np.cumsum(t)]
        return np.sum((b-a)*(1.+z/width)-(acc[b]-acc[a])/width)
    within=sum(score(times[ix==i]) for i in np.unique(ix))
    return score(times)-within,score,within


def statistics(all_events,seed=43051,n_null=1999):
    e=all_events.window(REST_BG,REST_END)
    if e.n!=117:raise ValueError('Wrong number of MF')
    duration=REST_END-REST_BG
    if not len(e.ms):raise ValueError('No arrivals')
    counts=e.counts()
    z=rates({MF:all_events},REST_BG,REST_END)[MF]
    z['first_500_ms']=rates({MF:all_events},REST_BG,REST_BG+500)[MF]
    z['fiber_count_Fano_sample']=float(np.var(counts,ddof=1)/counts.mean())
    tracks=e.tracks()
    z['nonempty_identical_tracks']=sum(bool(len(x)) and np.array_equal(x,y)
          for i,x in enumerate(tracks) for y in tracks[:i])
    z['null_seed']=seed
    z['draws']=n_null
    rng=np.random.default_rng(seed)
    z['coincident_event_pairs']={}
    # Independent uniform event times conditional on each fiber's observed
    # count are the conditional law of homogeneous Poisson processes.
    for width in (1,10,25):
        nb=duration//width
        t=np.floor((e.ms-REST_BG)/width).astype(np.int64)
        observed=simultaneous(e.ix,t,nb)
        null=np.array([simultaneous(e.ix,rng.integers(nb,size=len(t)),nb) for _ in range(n_null)])
        z['coincident_event_pairs'][str(width)+'ms']=dict(observed=observed,
            expected=(int(counts.sum())**2-int(counts@counts))/(2.*nb),
            null_quantiles_025_975=np.quantile(null,[.025,.975]),
            upper_tail=(1+int((null>=observed).sum()))/(1+n_null))
    # Follow-up diagnostic prompted by an elevated count in fixed 25 ms
    # bins, reported together with, not in place of, that initial finding.
    t=e.ms-REST_BG
    actual,fn,within=phase_mean(t,e.ix,duration,25)
    scores=[]
    for _ in range(n_null):
        shifted=(t+rng.uniform(0,duration,e.n)[e.ix])%duration
        scores.append(fn(shifted)-within)
    scores=np.asarray(scores)
    z['phase_averaged_25ms']=dict(observed=actual,mean_shifted=scores.mean(),
        shift_quantiles_025_975=np.quantile(scores,[.025,.975]),
        upper_tail=(1+int((scores>=actual).sum()))/(1+n_null))
    return z


def main(input_path,records,out):
    p=plan(SEED,False,archived_rest=True)
    info=json.loads(input_path.read_text())
    if info['mf_hash']!=token(p) or info['mf_ticks']!={str(k):v.tolist() for k,v in p.items()}:
        raise ValueError('Schedule does not match validated count table')
    ids=ids_for(MF)
    streams=[int(np.random.SeedSequence([int(s),1,int(i)]).generate_state(1)[0])
             for s in SEEDS for i in ids]
    if len(set(streams))!=len(streams):raise ValueError('Repeated background RNG seed')
    gl=pairs('mossy_to_glomerulus')
    if len(gl)!=len(np.unique(gl[:,1])) or not np.array_equal(np.unique(gl[:,0]),ids):
        raise ValueError('Wrong MF to glomerulus mapping')
    report={'background_Hz':4.,'windows_ms':[REST_BG,REST_END],'seed':SEED,
            'n_background_seeds':len(streams),'distinct_seeds':len(set(streams)),
            'input_hash':token(p),'Glom_sharing_MF_events':len(gl),
            'full-v2_input':statistics(from_plan(p))}
    for suffix,arm in [('', 'control'),('_noGap','no_gap')]:
        ev,meta=read_author(records/f'oscillations_4Hz{suffix}.npz')
        if not meta['whole_hash_verified']:raise ValueError('Incomplete archive')
        report['archive_'+arm]=statistics(ev[MF])
    write_result(out,report)
    for k,v in report.items():
        if isinstance(v,dict):
            print(k,v['total'],round(v['fiber_count_Fano_sample'],4),v['phase_averaged_25ms'],
                  [(i,u['observed'],u['null_quantiles_025_975'].tolist()) for i,u in v['coincident_event_pairs'].items()])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input_path',type=Path)
    p.add_argument('--records',type=Path,default=SIM/'runs/bsb_reference/events')
    p.add_argument('--out',type=Path,default=HERE/'results/mf_audit.json')
    args=p.parse_args()
    main(args.input_path,args.records,args.out)
