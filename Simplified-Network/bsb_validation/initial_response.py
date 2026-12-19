"""Inspect the startup input and response separately from the 4 Hz analysis.

The 200 to 300 ms episode contains two independent initialization devices.
Input opportunities are computed on the original glomerular connectivity
regardless of whether a synaptic release or a spike occurred.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from protocol import MF,GL,GRC,GOC,SIM,INIT_IDS,REST_BG,REST_INIT,STEPS,ids_for,pairs
from streams import read_author,read_rest_prefix,write_result,rates,summary

OUT=Path(__file__).resolve().parent/'results'
REF=SIM/'runs/bsb_reference/events'


def sample_count(raw,ids):
    ids=list(map(int,ids))
    if not set(ids).issubset(raw):raise ValueError('Missing initializer channels')
    by_id={i:len(raw[i]) for i in ids}
    return dict(total=sum(by_id.values()),per_cell=summary(list(by_id.values())),by_id=by_id)


def original(cache,arm):
    import h5py
    from author_data import descriptor
    stem='oscillations_4Hz'+('' if arm=='control' else '_noGap')
    events,meta=read_author(REF/(stem+'.npz'))
    desc=descriptor(7231187,stem+'.hdf5')
    file=cache/desc['key']
    if not meta['whole_hash_verified'] or desc['checksum']!=meta['published_checksum']:
        raise ValueError('Missing verified source')
    with file.open('rb') as fp:
        if 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()!=desc['checksum']:raise ValueError('Archive digest')
    with h5py.File(file,'r') as h:
        dev=h['recorders/input']
        def extract(name,pop,stop):
            ids=set(map(int,pop))
            table={}
            for k,v in dev[name].items():
                i=int(float(k))
                if i not in ids:continue
                if i in table:raise ValueError('Duplicate device')
                a=np.asarray(v).ravel()
                if np.any(np.diff(a)<0) or not np.all((a>=REST_INIT)&(a<stop)):
                    raise ValueError('Invalid initial time')
                table[i]=a
            if set(table)!=ids:raise ValueError('Unexpected coverage')
            return table
        mf=extract('initial_mf',INIT_IDS,260)
        direct=extract('initial',ids_for(GOC),300)
    return events,mf,direct,desc['checksum']


def model(run,arm):
    path=run/arm
    meta=json.loads((path/'summary.json').read_text())
    events=read_rest_prefix(path/'rest')
    info=json.loads((path/'rest/input.json').read_text())
    table={int(i):np.asarray(a)/STEPS for i,a in info['mf_ticks'].items()}
    mf={i:table[i][table[i]<REST_BG] for i in INIT_IDS}
    if any(np.any(a<REST_BG) for i,a in table.items() if i not in mf):
        raise ValueError('Unscheduled initial fiber')
    direct={int(i):np.asarray(a)/STEPS for i,a in info['direct_ticks'].items()}
    done=meta['sessions']['rest']['done_ms']
    if done<300:raise RuntimeError('Need the entire transient')
    return events,mf,direct,meta,done


def contacts(mf):
    src=ids_for(MF)
    glom=ids_for(GL)
    gr=ids_for(GRC)
    a=pairs('mossy_to_glomerulus')
    b=pairs('glomerulus_to_granule')
    a=a[np.argsort(a[:,1])]
    np.testing.assert_array_equal(a[:,1],glom)
    origin=a[np.searchsorted(glom,b[:,0]),0]
    target=np.searchsorted(gr,b[:,1])
    opportunities=np.array([len(mf.get(int(i),())) for i in src],int)
    n=opportunities[np.searchsorted(src,origin)]
    count=np.bincount(target,weights=n,minlength=len(gr)).astype(int)
    distinct=np.bincount(target,weights=n>0,minlength=len(gr)).astype(int)
    np.testing.assert_array_equal(np.bincount(target),np.full(len(gr),4))
    return count,distinct


def response(events,mf,direct,upto):
    out={'input_mf':sample_count(mf,INIT_IDS),'direct_GoC':sample_count(direct,ids_for(GOC))}
    out['input_mf']['times_ms']={int(k):np.asarray(mf[k]).tolist() for k in INIT_IDS}
    out['direct_GoC']['submillisecond_pairs']=sum(int(np.count_nonzero(np.diff(t)<1.))
                                                   for t in direct.values())
    count,distinct=contacts(mf)
    y=events[GRC].window(200,300).counts()
    groups={'no_input':count==0,'one_input_event':count==1,
            'repeated_one_source':(count>=2)&(distinct==1),'two_or_more_sources':distinct>=2}
    if not np.all(np.stack(list(groups.values())).sum(0)==1):raise ValueError('Partition')
    out['GrC']={'presynaptic_opportunities':int(count.sum()),'with_input':int((count>0).sum()),
                'response_spikes':int(y.sum()),'active':int((y>0).sum()),
                'by_stimulation':{k:dict(n=int(m.sum()),active=int((y[m]>0).sum()),
                    spikes=int(y[m].sum()),opportunities=int(count[m].sum()),
                    response_fraction=float((y[m]>0).mean()) if m.any() else None)
                    for k,m in groups.items()}}
    bounds=[200,300,*range(800,3801,500),4000]
    periods=[(a,b) for a,b in zip(bounds,bounds[1:]) if b<=upto]
    if upto>=4000:periods.append((3500,4000))
    out['windows']={str(a)+'_'+str(b):rates({p:events[p] for p in (GRC,GOC)},a,b) for a,b in periods}
    return out


def run(cache,root,out):
    info={}
    for arm in ['control','no_gap']:
        events,mf,direct,meta,done=model(root,arm)
        upto=min(done,REST_BG)
        current=response(events,mf,direct,upto)
        ev,initial,gos,digest=original(cache,arm)
        ref=response(ev,initial,gos,upto)
        info[arm]=dict(hashes=meta['hashes'],completed_through_ms=upto,
                       source_md5=digest,archive=ref,model=current)
        for name,v in (('archive',ref),('model',current)):
            print(arm,name,v['input_mf']['total'],v['direct_GoC']['total'],
                  v['GrC']['presynaptic_opportunities'],v['GrC']['active'],
                  v['GrC']['by_stimulation']['one_input_event'],flush=True)
    if info['no_gap']['hashes']!=info['control']['hashes']:raise ValueError('Different solver versions')
    write_result(out,info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUT/'mechanism/initial_response.json')
    a=p.parse_args()
    run(a.cache,a.root,a.out)
