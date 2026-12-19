"""Join same-input firing results to the actual PF endpoints of calibrated_v1.
The connection-table weighted screen is a standardized comparison, not a live rate.
The archived replays instead use the original identity of each of the 15 GrCs.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import argparse,csv,json
import numpy as np
import rate_score

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
SPEC=PARENT.parent/'data/full-v2/spec/connectivity'
DIST=PARENT/'results/pf_split_cells.csv'


def digest(f):return sha256(f.read_bytes()).hexdigest()


def load_endpoints():
    with DIST.open() as h:rows=list(csv.DictReader(h))
    sites=defaultdict(list)
    for name in ['parallel_fiber_to_golgi','ascending_axon_to_golgi']:
        with np.load(SPEC/f'{name}.npz') as table:
            ids=table['cell_pairs'][:,0]
            loc=table['compartment_pairs'][:,0]
        if name.startswith('parallel'):
            assert np.all((loc>=13)&(loc<=112))
            for i,pos in zip(ids,loc):sites[int(i)].append(2+int((pos-13)%50))
        else:
            for i in ids:sites[int(i)].append(1)
    cuts={}
    for r in rows:
        i=int(r['GrC_ID'])
        cut=int(r['exact_keep_PF'])
        assert cut==max(sites[i],default=0)-1
        assert len(sites[i])==int(r['PF_out'])+int(r['AA_out'])
        if cut>=0:cuts[i]=cut
    assert len(cuts)==25680 and len(rows)==28615
    freq=np.bincount(list(cuts.values()),minlength=14)
    assert len(freq)==14
    return cuts,sites,freq


def read_one(f):
    path=f.with_suffix('.npz')
    info=json.loads(f.read_text())
    assert digest(path)==info['sha256']
    with np.load(path,allow_pickle=False) as z:
        events,bad,keep=z['events'],z['invalid'],z['keep']
    raster=defaultdict(list)
    for i,c,j,t in events.tolist():raster[int(keep[i]),c,j].append(t)
    return info,raster,{int(k):bad[i] for i,k in enumerate(keep)}


def vectors(records):
    result=[]
    for name in sorted(set(x['trial'] for x in records)):
        items=[r for r in records if r['trial']==name]
        assert len(items)==15
        ok=all(r['valid'] for r in items)
        for field in ['total','stimulus']:
            d=dict(trial=name,window=field,valid=ok,ref=sum(v[field+'_ref'] for v in items),
                   same=None,model=None,cosine=None,activation_changes=None,absolute_count_error=None)
            if ok:
                ref=np.array([r[field+'_ref'] for r in items])
                trial=np.array([r[field+'_test'] for r in items])
                denom=float(np.linalg.norm(ref)*np.linalg.norm(trial))
                d.update(same=bool(np.array_equal(ref,trial)),model=int(trial.sum()),
                    cosine=float(np.clip(ref@trial/denom,0.,1.)) if denom else None,
                    activation_changes=int(np.sum((ref>0)!=(trial>0))),
                    absolute_count_error=int(np.sum(abs(ref-trial))))
            result.append(d)
    return result


def run(a,dt,cuts,sites,hist):
    bank=rate_score.spikes(PARENT/'results/events_ref.npz')
    base,old,b1=read_one(a.primary/f'quad_{dt}.json')
    extra,new,b2=read_one(a.additional/f'quad_{dt}.json')
    for k in ['bank_sizes','banks','cases','dt_ms','labels']:assert base[k]==extra[k]
    assert set(b1)&set(b2)=={13,50} and sorted(set(b1)|set(b2))==list(range(14))+[50]
    names=[k for k,v in base['bank_sizes'].items() for _ in range(v)]
    assert len(names)==235
    repeat=0
    for k in [50,13]:
        np.testing.assert_array_equal(b1[k],b2[k])
        for j in range(len(names)):
            for s,label in enumerate(rate_score.LABELS):
                if k==50:np.testing.assert_array_equal(old[k,j,s],bank[f'{names[j]}_{dt}_ref',base['cases'][j]['name'],label])
                if old[k,j,s]!=new[k,j,s]:repeat+=1
    if repeat:raise ValueError(('PF13/control overlap changed',repeat))
    invalid={**b1,**b2}
    raster=lambda k,j,s: (old if k in b1 else new)[k,j,s]
    matched=[]
    table=[]
    for k in range(14):
        for group in ['dev','challenge','archive','all']:
            ids=[i for i,g in enumerate(names) if group in (g,'all')]
            valid=[i for i in ids if not invalid[k][i]]
            check=lambda i,s:len(raster(50,i,s))==len(raster(k,i,s))
            sc=sum(check(i,0) for i in valid)
            ax=sum(all(check(i,s) for s in range(1,2+k)) for i in valid)
            both=sum(all(check(i,s) for s in range(2+k)) for i in valid)
            table.append(dict(dt=dt,keep=k,grc=int(hist[k]),bank=group,conditions=len(ids),
                invalid=len(ids)-len(valid),soma_same=sc,output_same=ax,both_same=both,
                absolute_soma_error=sum(abs(len(raster(50,i,0))-len(raster(k,i,0))) for i in valid)))
    for j,c in enumerate(base['cases']):
        if names[j]!='archive':continue
        name=c['name']
        trial,gid=name.split('_')
        i=int(gid)
        k=cuts[i]
        actual=sorted(set(sites[i]))
        valid=not bool(invalid[k][j])
        x,z=raster(50,j,0),raster(k,j,0)
        same=all(len(raster(50,j,s))==len(raster(k,j,s)) for s in actual)
        w1,w2=[rate_score.count(r,200.,230.,dt) for r in (x,z)]
        matched.append(dict(dt=dt,case=name,trial=trial,gid=i,keep=k,contacts=len(sites[i]),
            n_detectors=len(actual),valid=valid,total_ref=len(x),total_test=len(z) if valid else None,
            stimulus_ref=w1,stimulus_test=w2 if valid else None,soma_same=valid and len(x)==len(z),
            outputs_same=valid and same,both_same=valid and same and len(x)==len(z),window_same=valid and w1==w2))
    assert len(matched)==150
    population=vectors(matched)
    standard={}
    for group in ['dev','challenge','archive','all']:
        rows=[v for v in table if v['bank']==group]
        n=sum(v['grc']*v['conditions'] for v in rows)
        standard[group]={key:sum(v[key]*v['grc'] for v in rows)/n for key in
                         ('invalid','soma_same','output_same','both_same')}
    archive=dict(n=len(matched),invalid_cases=[r['case'] for r in matched if not r['valid']],
       soma_same=sum(x['soma_same'] for x in matched),outputs_same=sum(x['outputs_same'] for x in matched),
       both_same=sum(x['both_same'] for x in matched),window_same=sum(x['window_same'] for x in matched),
       valid_total_ref=sum(x['total_ref'] for x in matched if x['valid']),
       valid_total_test=sum(x['total_test'] for x in matched if x['valid']),
       exact_input_vectors={w:sum(r['same'] is True for r in population if r['window']==w) for w in ('total','stimulus')},
       changed=[v['case'] for v in matched if not v['both_same']])
    archive['rate_summary']={}
    for field,ms in [('total',300.),('stimulus',30.)]:
        valid=[v for v in matched if v['valid']]
        ref,test=[np.asarray([v[field+'_'+side] for v in valid],float) for side in ('ref','test')]
        delta=test-ref
        j=int(np.argmax(abs(delta)))
        aggregate=lambda data:dict(spikes=int(data.sum()),mean_hz=float(data.mean()*1000./ms),
                                    descriptive_sd_hz=float(data.std(ddof=0)*1000./ms))
        archive['rate_summary'][field]=dict(duration_ms=ms,valid_pairs=len(valid),
            reference=aggregate(ref),test=aggregate(test),mae_hz=float(np.mean(abs(delta))*1000./ms),
            absolute_error_spikes=int(sum(abs(delta))),worst_case=valid[j]['case'],worst_signed_spikes=int(delta[j]),
            same_count=int(np.sum(delta==0)),within_one_spike=int(np.sum(abs(delta)<=1)),
            one_spike_in_hz=1000./ms,
            note='Descriptive SD over valid cell-trial pairs, ddof=0. Repeated cells and trials are not independent samples.')
    for r in population:r['dt']=dt
    return table,matched,population,dict(overlap_train_mismatches=repeat,overlap_control_and_pf13_trains=2*235*15,
           standardized_by_grc=standard,archive_by_real_id=archive)


def main(a):
    cuts,sites,hist=load_endpoints()
    report=dict(weights=hist.tolist(),count=int(sum(hist)),split_sha256=digest(DIST),
           site_order=rate_score.LABELS,
           scope='Standardized by the number of original sending GrCs ending at each k. Same unweighted test '
           'conditions at every endpoint. No independent sampling or live population rate is implied. '
           'The real-ID rows use the 15 replay GrCs and only detectors with a real GoC contact. '
           'Invalid cases cannot pass and are excluded only from valid totals. The perturbation window is [200,230) ms.',
           grids={})
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    cases=[]
    population=[]
    for dt in a.dt:
        table,cells,pop,summary=run(a,dt,cuts,sites,hist)
        rows+=table
        cases+=cells
        population+=pop
        report['grids'][str(dt)]=summary
        print(dt,summary['standardized_by_grc']['all'],summary['archive_by_real_id'])
    rate_score.write_csv(a.out/'endpoints.csv',rows)
    rate_score.write_csv(a.out/'matched_replay.csv',cases)
    rate_score.write_csv(a.out/'population_vectors.csv',population)
    (a.out/'anatomy.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--primary',type=Path,default=HERE/'results/rates')
    p.add_argument('--additional',type=Path,default=HERE/'results/expanded')
    p.add_argument('--out',type=Path,default=HERE/'results/anatomy')
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    main(p.parse_args())
