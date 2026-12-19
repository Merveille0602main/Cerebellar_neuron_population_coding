"""Recompute anatomy, denominators and protocol checks from the materialized spec."""
import hashlib,json
from pathlib import Path
import numpy as np
from protocol import (MF,GL,GRC,GOC,DT,STEPS,BG,END,STIM,SEED,SEEDS,INIT_IDS,REST_BG,REST_END,
                      BURST_IDS,BURST_MS,SIM,SPEC,ids_for,positions,anatomy,pairs,plan,token)
HERE=Path(__file__).resolve().parent
ROUTES={'mossy_to_glomerulus':(MF,GL,0),'glomerulus_to_granule':(GL,GRC,2),
        'glomerulus_to_golgi':(GL,GOC,2),'ascending_axon_to_golgi':(GRC,GOC,2),
        'parallel_fiber_to_golgi':(GRC,GOC,1),'golgi_to_granule':(GOC,GRC,1),
        'golgi_to_golgi':(GOC,GOC,1),'gap_goc':(GOC,GOC,0)}


def stats(x):
    return dict(n=len(x),mean=float(np.mean(x)),SD=float(np.std(x)),min=float(np.min(x)),
                median=float(np.median(x)),max=float(np.max(x)),zeros=int(np.sum(x==0)))


def check():
    ids={k:ids_for(k) for k in (MF,GL,GRC,GOC)}
    report={'populations':{k:len(v) for k,v in ids.items()},'routes':{},'dt_ms':DT,
            'SD_definition':'population across all IDs, ddof=0, silent sources retained'}
    assert [len(v) for v in ids.values()]==[117,2336,28615,70]
    rc=contacts=0
    for name,(a,b,nr) in ROUTES.items():
        links=pairs(name)
        assert np.isin(links[:,0],ids[a]).all() and np.isin(links[:,1],ids[b]).all()
        conn,mult=np.unique(links,axis=0,return_counts=True)
        def degree(x,col,k):
            return stats(np.bincount(np.searchsorted(ids[k],x[:,col]),minlength=len(ids[k])))
        report['routes'][name]=dict(records=len(links),ordered_pairs=len(conn),
                                     autaptic_rows=int((links[:,0]==links[:,1]).sum()),
                                     contacts_per_pair=stats(mult),convergence=degree(conn,1,b),
                                     divergence=degree(conn,0,a),contact_in=degree(links,1,b),
                                     contact_out=degree(links,0,a),receptor_rows=nr*len(links))
        rc+=nr*len(links)
        contacts+=(nr>0)*len(links)
    assert rc==623575 and contacts==482745
    report.update(receptor_rows=rc,chemical_contacts=contacts)
    gl=pairs('mossy_to_glomerulus')
    assert np.array_equal(np.sort(gl[:,1]),ids[GL])
    parents=gl[np.argsort(gl[:,1]),0]
    claw=pairs('glomerulus_to_granule')
    mf=parents[np.searchsorted(ids[GL],claw[:,0])]
    unique=np.unique(np.column_stack((mf,claw[:,1])),axis=0)
    np.testing.assert_array_equal(np.unique(unique[:,1],return_counts=True)[1],np.full(28615,4))
    report['GrC_distinct_MF']=4
    stimulated,drive,inner=anatomy()
    assert len(stimulated)==87
    np.testing.assert_array_equal(np.bincount(drive[inner]),[21068,2361,892,164,6])
    report['stimulus']={'MF':BURST_IDS,'pulses_ms':BURST_MS,'glomeruli':len(stimulated),
                        'all_claw_groups':np.bincount(drive).tolist(),
                        'interior_claw_groups':np.bincount(drive[inner]).tolist()}
    go=positions(GOC)
    dist=np.linalg.norm(go[:,None,:]-go[None,:,:],axis=2)
    w=np.zeros_like(dist,dtype=int)
    np.add.at(w,tuple(np.searchsorted(ids[GOC],pairs('gap_goc')).T),1)
    np.testing.assert_array_equal(w,w.T)
    mask=(dist<100)&~np.eye(len(go),dtype=bool)
    direct=mask&(w>0)
    assert (mask.sum(),direct.sum())==(1226,384)
    report['electrical']={'ordered_pairs_lt100um':int(mask.sum()),'direct':int(direct.sum()),
                          'indirect':int((mask&~direct).sum()),'contacts_per_direct':stats(w[direct]),
                          'between_cells':int((w.sum()-w.trace())//2),
                          'same_cell':int(w.trace()//2),'within_cell_rows_excluded_from_pair_analysis':int(w.trace())}
    rest=plan(SEED,False,archived_rest=True)
    report['rest_input']={'hash':token(rest),'background_start_ms':REST_BG,'windows':{}}
    for stop in (REST_BG+500,REST_END):
        rate=np.array([np.sum((t>REST_BG*STEPS)&(t<stop*STEPS))*1000/(stop-REST_BG) for t in rest.values()])
        report['rest_input']['windows'][f'{stop-REST_BG}ms']=stats(rate)
    report['paired_inputs']={}
    for seed in SEEDS:
        stimulus=plan(seed,True)
        base=plan(seed,False)
        for k,x in stimulus.items():
            y=base[k][base[k]<6500*STEPS]
            extra=np.array(BURST_MS)*STEPS if k in BURST_IDS else []
            np.testing.assert_array_equal(x,np.sort(np.r_[y,extra]))
        report['paired_inputs'][seed]=token(stimulus)
    assert len(set(report['paired_inputs'].values()))==10
    return report


def verify_numeric(dir):
    comparisons={'cross_process':json.loads((HERE/'restart_check.json').read_text())}
    for key,left,right in [('clamp','native64','fast64'),('network','circuit_native','circuit_grid'),
                          ('extended_network','circuit_native','circuit_ext'),
                          ('extended_clamp','native64','extended64'),
                          ('before_grid_fix','circuit_native','circuit_fast')]:
        if not (dir/(right+'.npz')).exists():continue
        with np.load(dir/(left+'.npz')) as a,np.load(dir/(right+'.npz')) as b:
            comparisons[key]={}
            for name in a.files:
                x=a[name]
                y=b[name]
                diff=abs(x-y)
                entry={'max_abs':float(diff.max()),'rms':float(np.sqrt(np.mean(diff**2)))}
                if name in ('soma_mV',GRC,GOC):
                    def event(z):
                        return (np.argwhere((z[:-1]<-20)&(z[1:]>=-20))[:,0]+2).tolist()
                    entry['original_ticks']=event(x)
                    entry['observed_ticks']=event(y)
                    if key!='before_grid_fix':
                        np.testing.assert_array_equal(x>=-20,y>=-20)
                        entry['identical_decisions_m20']=True
                comparisons[key][name]=entry
                if key!='before_grid_fix':
                    np.testing.assert_allclose(x,y,atol=1e-9,rtol=0)
    return comparisons


if __name__=='__main__':
    data=check()
    out=HERE/'anatomy.json'
    out.write_text(json.dumps(data,indent=2)+'\n')
    probe=SIM/'runs/bsb_checks'
    if (probe/'circuit_grid.npz').exists():
        (HERE/'integration_check.json').write_text(json.dumps(verify_numeric(probe),indent=2)+'\n')
    print(out, data['electrical'], data['rest_input'])
