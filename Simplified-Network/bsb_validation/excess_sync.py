"""Chance coincidence for a directed pair, preserving local firing counts.

An extension to the original BSB synchrony metrics. Target spikes are fixed.
For each source opportunity, randomize its continuous time uniformly within
its original bin. Overlapping target neighborhoods count only once. Linear
expectation avoids Monte Carlo error, silent targets remain in the analysis.
"""
import argparse
from pathlib import Path
import numpy as np
from streams import read_author,read_model,write_result
from protocol import GOC,SIM
from rhythm import graph,coincidence,nearest

OUT=Path(__file__).resolve().parent/'results'
REF=SIM/'runs/bsb_reference/events'


def coverage(y,edges,radius):
    y=np.asarray(y,float)
    edges=np.asarray(edges,float)
    if (radius<=0 or len(edges)<2 or np.any(np.diff(edges)<=0) or np.any(np.diff(y)<0)
        or not np.isfinite(y).all() or np.any(y<edges[0]) or np.any(y>edges[-1])):
        raise ValueError('Invalid observation grid or spike train')
    if not len(y):return np.zeros(len(edges)-1)
    # In chronological order only a disjoint interval or an uncovered tail
    # can increase union length. Integrate each such contribution per bin.
    left=np.maximum(y-radius,np.r_[edges[0],y[:-1]+radius])
    right=np.minimum(y+radius,edges[-1])
    size=np.maximum(np.minimum(right[:,None],edges[None,1:])-
                    np.maximum(left[:,None],edges[None,:-1]),0.).sum(axis=0)
    ans=size/np.diff(edges)
    if np.any(ans>1.+1.e-10):raise ArithmeticError('Intersection exceeded bin length')
    return np.minimum(ans,1.)


def expected(trains,spans,width,radius):
    n=len(trains)
    total=np.zeros((n,n))
    check=np.zeros(n,int)
    for lo,hi in spans:
        if (hi-lo)%width:raise ValueError('Bin width does not divide observation window')
        edges=np.arange(lo,hi+width,width,dtype=float)
        data=[x[(x>=lo)&(x<=hi)] for x in trains]
        counts=np.stack([np.histogram(x,edges)[0] for x in data])
        check+=counts.sum(axis=1)
        occupied=np.stack([coverage(y,edges,radius) for y in data])
        total+=counts@occupied.T
    np.testing.assert_array_equal(check,np.array(list(map(len,trains))))
    return total


def measures(trains,spans,radius=5.):
    _,near,direct,indirect,_=graph()
    if len(trains)!=len(near):raise ValueError('Missing neurons')
    lengths=np.array(list(map(len,trains)))
    hits=np.zeros_like(near,dtype=int)
    for i,j in zip(*np.where(near),strict=True):
        if lengths[i]:hits[i,j]=np.count_nonzero(nearest(trains[i],trains[j])<=radius)
    if radius==5.:
        raw,_=coincidence(trains,near)
        if raw['weighted_numerator']!=hits.sum():raise ValueError('Mismatch with original count')
    out={'radius_ms':radius,'spans_ms':spans,'source_spikes':int(lengths.sum()),'width_ms':{}}
    arrays={'lengths':lengths,'hits':hits}
    for width in [100,50,25]:
        e=expected(trains,spans,width,radius)
        arrays['expected_'+str(width)]=e*near
        groups={}
        by_source={}
        for label,mask in [('near',near),('direct',direct),('indirect',indirect)]:
            opportunities=lengths*mask.sum(axis=1)
            denom=int(opportunities.sum())
            actual=int(hits[mask].sum())
            chance=float(e[mask].sum())
            groups[label]=dict(opportunities=denom,hits=actual,expected_hits=chance,
                observed=actual/denom if denom else None,expected=chance/denom if denom else None,
                excess=(actual-chance)/denom if denom else None)
            by_source[label]=np.divide(((hits-e)*mask).sum(axis=1),opportunities,
                                      out=np.full(len(lengths),np.nan),where=opportunities>0)
        diff=by_source['direct']-by_source['indirect']
        valid=np.isfinite(diff)
        groups['same_source_direct_minus_indirect']=dict(n_sources=int(valid.sum()),
                    excess_mean=float(diff[valid].mean()) if valid.any() else None)
        arrays['source_contrast_'+str(width)]=diff
        out['width_ms'][width]=groups
    return out,arrays


def run(model=None):
    folder=OUT/('full-v2' if model else 'archive')
    sources={}
    spans=[(4000,8000)]
    for arm,suffix in [('control',''),('no_gap','_noGap')]:
        if model:ev=read_model(model/arm/'rest',verify_trace=True)
        else:ev,_=read_author(REF/('oscillations_4Hz'+suffix+'.npz'))
        sources[arm]=(ev[GOC].window(*spans[0]).tracks(),spans)
    if not model:
        for label,stem in [('fig4_control','golgi_spike_example'),('fig4_no_gap','results_gap_knockout'),
                           ('fig4_increased','results_gapx2.5')]:
            ev,_=read_author(REF/(stem+'_go.npz'))
            crop=[t[((t>5500)&(t<6000))|(t>6500)] for t in ev[GOC].tracks()]
            sources[label]=(crop,[(5500,6000),(6500,8000)])
    report={}
    saved={}
    for label,(trains,times) in sources.items():
        row,arrays=measures(trains,times)
        report[label]=row
        saved.update({label+'_'+k:v for k,v in arrays.items()})
        a=row['width_ms'][50]
        print(label,*(a[k]['excess'] for k in ('near','direct','indirect')),flush=True)
    for label in ('','fig4_'):
        if label+'no_gap' not in report:continue
        for width in (100,50,25):
            a,b=[saved[label+x+'_source_contrast_'+str(width)] for x in ('control','no_gap')]
            ok=np.isfinite(a)&np.isfinite(b)
            report[label+'contrast_'+str(width)]=dict(sources=int(ok.sum()),
                same_source_interaction=float((a[ok]-b[ok]).mean()) if ok.any() else None)
    folder.mkdir(parents=True,exist_ok=True)
    write_result(folder/'excess_sync.json',report)
    np.savez_compressed(folder/'excess_sync.npz',**saved)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path)
    args=p.parse_args()
    run(args.model)
