"""CPU-only evidence review, with secondary rate-first scores. No WSL/JAX needed."""
from pathlib import Path
import hashlib,csv,json
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
RESULTS=HERE/'results'
OLD=BASE/'port_lab/results'
GATES=json.loads((BASE/'gates.json').read_text())
SITES=[6]+list(range(8,21))

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def writer(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def counts(e,n,dt,window=None):
    if window is not None:
        lo,hi=[round(x/dt) for x in window]
        e=e[(e[:,2]>=lo)&(e[:,2]<hi)]
    return np.bincount(e[:,0]*21+e[:,1],minlength=n*21).reshape(n,21)

def compare_events(x,y,n):
    a,b=[counts(e,n,1) for e in (x,y)]
    def det(e):
        r=e[np.isin(e[:,1],SITES)&(a==b)[e[:,0],e[:,1]]]
        return r[np.lexsort((r[:,2],r[:,1],r[:,0]))]
    u,v=det(x),det(y)
    np.testing.assert_array_equal(u[:,:2],v[:,:2])
    return dict(identical=np.array_equal(x,y),all_counts=int(np.all(a==b,axis=1).sum()),
        soma_same=int((a[:,0]==b[:,0]).sum()),matched=len(u),shifted=int(np.sum(u[:,2]!=v[:,2])),
        max_tick=int(np.max(np.abs(u[:,2]-v[:,2]),initial=0)))

def effects(e,v,names,dt,interval):
    # Step-number suffixes are not GABA switches.
    paired=[i for i,name in enumerate(names) if name.endswith('_0')
            and '_step_' not in name and name[:-1]+'1' in names]
    idx=[names.index(names[i][:-1]+'1') for i in paired]
    def deltas(events):
        x=counts(events,len(names),dt,interval)
        return x[idx]-x[paired]
    a,b=deltas(e),deltas(v)
    return dict(pairs=len(idx),effect_same=int(np.all(a==b,axis=1).sum()),
        soma_changed=int(np.sum(a[:,0]!=b[:,0])),nonzero_reference=int(np.sum(a[:,0]!=0)),
        sum_control_soma=int(a[:,0].sum()),sum_trial_soma=int(b[:,0].sum()))

def evaluate(p,anatomy,arc):
    m=read(p)
    f=p.with_suffix('.npz')
    tab=p.with_suffix('.csv')
    assert digest(f)==m['events_sha256'] and digest(tab)==m['cases_sha256']
    with tab.open() as g:rows=list(csv.DictReader(g))
    names=m['case_names']
    n=len(names)
    dt=m['dt_ms']
    label=m['bank']
    assert n==len(set(names)) and len(rows)==len(m['cuts'])*n
    assert m['metadata']['frozen']==digest(HERE/'frozen.json')
    assert m['metadata']['max_boundary_pA']<1e-6 and not any(any(r) for r in m['metadata']['invalid'].values())
    totals=dict(bank=label,dt_ms=dt,distinct_protocols=n,n=len(rows),n_passed=0,physical_pass=0,
        all_count=0,soma_same=0,unavailable=0,matched=0,shifted=0,max_tick=0,
        max_event_ms=0.,average_prediction_fraction=m['metadata']['mean_skip'],failures=[])
    windows={}
    offgrid=[]
    with np.load(f,allow_pickle=False) as data:
        e=data['reference']
        assert e.ndim==2 and e.shape[1]==3
        bank_pass=True
        for k in m['cuts']:
            section=[r for r in rows if int(r['keep'])==k]
            assert len(section)==n and [r['case'] for r in section]==names
            x=data['k'+str(k)]
            for values in (e,x):
                assert np.all((values>=0)&(values<np.array([n,21,m['nsteps']+1]))) and np.all(values[:,2]>=1)
                assert len(np.unique(values,axis=0))==len(values)
            q=compare_events(e,x,n)
            if not q['identical'] and q['all_counts']==n:
                ref,trial=(ar[np.lexsort((ar[:,2],ar[:,1],ar[:,0]))] for ar in (e,x))
                np.testing.assert_array_equal(ref[:,:2],trial[:,:2])
                for ind in np.flatnonzero(ref[:,2]!=trial[:,2]):
                    case,site,tick=map(int,ref[ind])
                    offgrid.append(dict(case=names[case],cut=k,site=m['labels'][site],
                        reference_end_tick=tick,candidate_end_tick=int(trial[ind,2])))
            r=m['groups'][str(k)]
            assert q['matched']==r['matched_detector_events'] and q['shifted']==r['shifted_detector_events']
            assert q['all_counts']==n-r['n_count_mismatch_cases']
            assert abs(q['max_tick']*dt-(r['maxima']['max_detector_tick_time_error_ms'] or 0.))<1e-11
            assert int(sum(a['passed']=='True' for a in section))==r['n_passed']
            assert sum(a['physical_pass']=='True' for a in section)==r['physical_pass']
            for row in section:
                assert bool(row['failed'])==(row['passed']=='False')
                if row['passed']=='True':
                    assert int(row['mismatch_sites'])==0
                    for key,v in GATES.items():
                        if key.startswith('max_') and row[key]:assert -1e-14<=float(row[key])<=v+1e-12
            totals['n_passed']+=r['n_passed']
            totals['physical_pass']+=r['physical_pass']
            totals['all_count']+=q['all_counts']
            totals['soma_same']+=q['soma_same']
            totals['unavailable']+=r['n_nonfinite']
            totals['matched']+=q['matched']
            totals['shifted']+=q['shifted']
            totals['max_tick']=max(totals['max_tick'],q['max_tick'])
            totals['max_event_ms']=max(totals['max_event_ms'],r['maxima']['max_event_error_ms'] or 0.)
            totals['failures']+=[(k,a['case'],a['failed']) for a in section if a['failed']]
            bank_pass=bank_pass and q['identical']
            if label in ('challenge','novel','reserve','long'):
                test_windows=[(105,135)] if label!='long' else [(105+i,135+i) for i in range(0,1100,200)]
                for w in [None,*test_windows]:
                    tag='all' if w is None else str(w[0])
                    a=effects(e,x,names,dt,w)
                    assert a['pairs']=={'challenge':20,'novel':32,'reserve':40,'long':8}[label]
                    if tag not in windows:windows[tag]={j:0 for j in a}
                    for j,v in a.items():windows[tag][j]+=v
            if label=='archive':
                for i,name in enumerate(names):
                    cid=int(name.split('_')[-1])
                    if k!=anatomy[cid]:continue
                    b0=e[e[:,0]==i]
                    b1=x[x[:,0]==i]
                    line=dict(case=name,GrC_ID=cid,dt_ms=dt,cut=k,strict=section[i]['passed']=='True',
                              identical_all_sites=bool(np.array_equal(b0,b1)))
                    for j,arr in zip(['ref','hybrid'],[b0,b1]):
                        times=arr[arr[:,1]==0,2]
                        line[j+'_soma']=len(times)
                        line[j+'_first_ms']=round(float(dt*times[0]),6) if len(times) else ''
                        line[j+'_pre']=int(np.sum(times<round(200/dt)))
                        line[j+'_sensory']=int(np.sum((times>=round(200/dt))&(times<round(230/dt))))
                        line[j+'_post']=int(np.sum(times>=round(230/dt)))
                    arc.append(line)
        totals.update(all_sites_all_ticks_identical=bool(bank_pass),paired_effects=windows,
                      equal_count_groups_shifted_sites=offgrid)
    print(label,dt,totals['n_passed'],'of',len(rows),totals['shifted'],'shifts of',totals['matched'],
          totals['max_event_ms'],'ms',totals['failures'][:2])
    return totals

def summarize(rows):
    summary=dict(comparisons=sum(r['n'] for r in rows),strict_pass=sum(r['n_passed'] for r in rows),
        physical_pass=sum(r['physical_pass'] for r in rows),all_counts=sum(r['all_count'] for r in rows),
        shifted=sum(r['shifted'] for r in rows),matched=sum(r['matched'] for r in rows),
        max_event_ms=max([r['max_event_ms'] for r in rows]+[0.]))
    return summary

def run(folder=RESULTS):
    with (BASE/'results/pf_split_cells.csv').open() as f:anatomy={int(r['GrC_ID']):int(r['exact_keep_PF']) for r in csv.DictReader(f)}
    arc=[]
    rows=[]
    for p in sorted(folder.glob('stress_*.json')):
        if 'groups' not in read(p) or 'events_sha256' not in read(p):continue
        rows.append(evaluate(p,anatomy,arc))
    if arc:writer(folder/'matched_archive.csv',sorted(arc,key=lambda r:(r['dt_ms'],r['case'])))
    anatomy_summary={}
    for dt in sorted(set(r['dt_ms'] for r in arc)):
        v=[r for r in arc if r['dt_ms']==dt]
        assert len(v)==len({r['case'] for r in v})==150
        hz=np.array([[r[j+'_soma']/.3 for r in v] for j in ('ref','hybrid')])
        anatomy_summary[str(dt)]=dict(pairs=len(v),all_ticks=sum(r['identical_all_sites'] for r in v),
             strict=sum(r['strict'] for r in v),soma_totals=[int(sum(r[k+'_soma'] for r in v)) for k in ('ref','hybrid')],
             mean_hz=hz.mean(axis=1).tolist(),sd_hz_ddof0=hz.std(axis=1).tolist(),
             windows_equal=sum(all(r['ref_'+k]==r['hybrid_'+k] for k in ('pre','sensory','post')) for r in v))
    result=dict(banks=rows,historical=summarize([r for r in rows if r['bank'] in ('dev','challenge','archive')]),
                new=summarize([r for r in rows if r['bank'] not in ('dev','challenge','archive')]),anatomy=anatomy_summary,
                gates=digest(BASE/'gates.json'),frozen=digest(HERE/'frozen.json'))
    (folder/'review.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    return result

if __name__=='__main__':run()
