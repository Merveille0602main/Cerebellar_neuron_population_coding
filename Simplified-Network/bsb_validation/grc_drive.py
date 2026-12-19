"""Descriptive MF-to-GrC transfer in complete four-second resting records.

Classify each terminal MF event by all four inputs to its target GrC. There
must be no following event within 25 ms. A comparison based on the time since
the preceding event must not be interpreted as an intervention.
"""
from pathlib import Path
import argparse,json
import numpy as np
from protocol import MF,GOC,GRC,GL,SIM,REST_BG,REST_END,pairs,ids_for
from streams import read_author,read_model,write_result,summary

HERE=Path(__file__).resolve().parent
REF=SIM/'runs/bsb_reference/events'
SCALE=10**6
NAMES=('isolated','repeated_same','two_distinct','three_or_more')


def anatomy():
    g=ids_for(GRC)
    m=ids_for(MF)
    gl=ids_for(GL)
    a=pairs('mossy_to_glomerulus')
    a=a[np.argsort(a[:,1])]
    np.testing.assert_array_equal(a[:,1],gl)
    b=pairs('glomerulus_to_granule')
    post=np.searchsorted(g,b[:,1])
    np.testing.assert_array_equal(g[post],b[:,1])
    parent=np.searchsorted(gl,b[:,0])
    np.testing.assert_array_equal(gl[parent],b[:,0])
    source=np.searchsorted(m,a[parent,0])
    np.testing.assert_array_equal(m[source],a[parent,0])
    order=np.lexsort((source,post))
    np.testing.assert_array_equal(post[order],np.repeat(np.arange(len(g)),4))
    drivers=source[order].reshape(len(g),4)
    if np.any(np.diff(drivers,axis=1)<=0):raise ValueError('Multiple claws on the same MF')
    inhibitory=pairs('golgi_to_granule')
    counts=np.bincount(np.searchsorted(g,inhibitory[:,1]),minlength=len(g))
    if np.sum(counts==0)!=227:raise ValueError('Inhibition count')
    return drivers,counts


def concatenate(times,keys,stride):
    offsets=np.asarray(keys,dtype=np.int64)*stride
    return np.rint(times*SCALE).astype(np.int64)+offsets


def classify(t,source,y,left,right):
    # Time already encoded in nanoseconds with guard bands between cells.
    if len(t)==0 or len(t)!=len(source) or np.any(np.diff(t)<0) or np.any(np.diff(y)<0):
        raise ValueError('Unsorted events')
    margin=25*SCALE
    first=np.searchsorted(t,t-margin,'left')
    prev=np.arange(len(t))-first
    same=source==np.roll(source,1)
    ix=np.zeros(len(t),np.int8)
    ix[(prev==1)&same]=1
    ix[(prev==1)&~same]=2
    ix[prev>=2]=3
    after=np.r_[np.diff(t)>margin,True]
    unique=np.r_[True,np.diff(t)>0]
    valid=(t>=left+margin)&(t<right-margin)&after&unique
    x=t[valid]
    before=np.searchsorted(y,x,'right')
    eligible=np.searchsorted(y,x+10*SCALE,'right')-before
    prior=before-np.searchsorted(y,x-10*SCALE,'right')
    later=np.searchsorted(y,x+margin,'right')-before
    if np.any(eligible<0) or np.any(later<eligible):raise ValueError('Response time')
    return valid,ix[valid],prior,eligible,later


def analyze(mf,gr,drivers,inhib):
    n=len(drivers)
    if mf.n!=117 or gr.n!=n:raise ValueError('Wrong observables')
    mf=mf.window(REST_BG,REST_END)
    gr=gr.window(REST_BG,REST_END)
    length=REST_END-REST_BG
    stride=(length+100)*SCALE
    unique,count=np.unique(drivers.ravel(),return_counts=True)
    np.testing.assert_array_equal(unique,np.arange(mf.n))
    order=np.argsort(drivers.ravel(),kind='stable')//4
    offset=np.cumsum(count)-count
    sizes=count[mf.ix]
    links=np.repeat(offset[mf.ix],sizes)+np.arange(sizes.sum())-np.repeat(np.cumsum(sizes)-sizes,sizes)
    target=order[links]
    source=np.repeat(mf.ix,sizes)
    t=concatenate(np.repeat(mf.ms-REST_BG,sizes),target,stride)
    y=np.sort(concatenate(gr.ms-REST_BG,gr.ix,stride))
    if len(t)!=int(mf.counts()[drivers].sum()):raise ValueError('Afferent coverage')
    s=np.argsort(t,kind='stable')
    cell=target[s]
    left=cell.astype(np.int64)*stride
    valid,group,prior,events,late=classify(t[s],source[s],y,left,left+length*SCALE)
    index=cell[valid]
    by_cell={}
    metrics={}
    for j,key in enumerate(NAMES):
        chosen=group==j
        by_cell[key]=np.stack([np.bincount(index[chosen],weights=w[chosen],minlength=n).astype(np.int64)
            for w in [np.ones(len(index),int),prior>0,events>0,events,late>0,late]])
        if by_cell[key][0].sum()!=chosen.sum():raise ValueError('Denominator')
        metrics[key]={}
        for which,keep in [('all',np.ones(n,bool)),('gaba',inhib>0),('no_gaba',inhib==0)]:
            table=by_cell[key][:,keep]
            count,pre,hit,post,total,spikes=map(int,table.sum(1))
            observable=table[0]>0
            metrics[key][which]=dict(opportunities=count,cells=int(observable.sum()),previous10ms=pre,
                hit10ms=hit,spikes10ms=post,hit25ms=total,spikes25ms=spikes,
                p10ms=hit/count if count else None,p25ms=total/count if count else None,
                p_previous10ms=pre/count if count else None,
                equal_cell_p10ms=summary(table[2,observable]/table[0,observable]))
    if int(np.sum(late))>len(y):raise ValueError('Overlapping response windows')
    check_cells(drivers,mf,gr,by_cell)
    report=dict(all_mf_events=len(mf.ms),all_grc_events=len(gr.ms),events_at_claws=len(t),
                all_terminal_opportunities=len(index),spikes_within_25ms_after_terminal=int(late.sum()),
                uncovered_spikes=len(y)-int(late.sum()),groups=metrics)
    return report,by_cell


def check_cells(drivers,mf,gr,by_cell):
    # Separate loop over individual cells and trial times. Include both
    # endpoints in the ID list. Never rely on sorted fibre or target IDs.
    x=[np.rint(t*SCALE).astype(np.int64).tolist() for t in mf.tracks()]
    y=[np.rint(t*SCALE).astype(np.int64) for t in gr.tracks()]
    span=25*SCALE
    for cell in np.linspace(0,len(drivers)-1,137).astype(int):
        s=[(t,key) for key in drivers[cell] for t in x[key]]
        c=np.zeros((4,6),int)
        for t,key in s:
            if t<REST_BG*SCALE+span or t>=REST_END*SCALE-span:continue
            if sum(t<=w<=t+span for w,_ in s)!=1:continue
            h=[k for w,k in s if t-span<=w<t]
            j=(0 if not h else (3 if len(h)>1 else (1 if h[0]==key else 2)))
            u=y[cell]-t
            p=np.sum((u>-10*SCALE)&(u<=0))
            e=np.sum((u>0)&(u<=10*SCALE))
            l=np.sum((u>0)&(u<=span))
            c[j]+=np.array([1,p>0,e>0,e,l>0,l],int)
        np.testing.assert_array_equal(c,np.stack([by_cell[k][:,cell] for k in NAMES]))


def run(root,out):
    drivers,inhib=anatomy()
    info={}
    arrays={'GrC_ids':ids_for(GRC),'inhibitory_contacts':inhib,'mf_ids':ids_for(MF)[drivers]}
    for arm in ('control','no_gap'):
        if root:
            base=root/arm
            report=json.loads((base/'summary.json').read_text())
            if report['arm']!=arm or report['sessions']['rest']['seed']!=318:
                raise ValueError('Wrong experiment')
            ref=dict(hashes=report['hashes'],input_sha256=report['sessions']['rest']['mf_hash'])
            e=read_model(base/'rest',verify_trace=True)
        else:
            name='oscillations_4Hz'+('_noGap' if arm=='no_gap' else '')
            e,m=read_author(REF/(name+'.npz'))
            if not m['whole_hash_verified']:raise ValueError('Unverified record')
            ref=dict(file=m['file'],md5=m['published_checksum'])
        report,rows=analyze(e[MF],e[GRC],drivers,inhib)
        info[arm]=dict(source=ref,**report)
        arrays.update({arm+'_'+k:v for k,v in rows.items()})
        for k,v in report['groups'].items():
            print(arm,k,v['all']['opportunities'],v['all']['hit10ms'],v['all']['p10ms'],flush=True)
    if root:
        if info['control']['source']!=info['no_gap']['source']:raise ValueError('Not paired')
        for k in NAMES:np.testing.assert_array_equal(arrays['control_'+k][0],arrays['no_gap_'+k][0])
    report=dict(conditions=info,time_ms=[REST_BG,REST_END],history_ms=25,forward_exclusion_ms=25,
        rows=['opportunities','previous10ms','hit10ms','spikes10ms','hit25ms','spikes25ms'],
        interpretation='Event-associated response; fixed graph, not independent trials or causal effects.')
    write_result(out.with_suffix('.json'),report)
    np.savez_compressed(out.with_suffix('.npz'),**arrays)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    a=p.parse_args()
    run(a.root,HERE/'results'/('full-v2' if a.root else 'archive')/'grc_drive')
