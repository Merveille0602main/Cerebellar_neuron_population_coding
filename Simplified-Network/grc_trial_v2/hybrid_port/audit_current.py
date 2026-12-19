"""Independent, clamped-current audit on the real anatomical endpoints.

No use of this script in the cell update. The same measured boundary voltage
drives both the detailed distal equations and the original quadratic predictor.
"""
import argparse,csv,json,hashlib,mmap
from pathlib import Path
import numpy as np
from check_load import compile_load,forward,geometry
from variants import history
from score_lean import discard,digest,sha

def quadratic(v,law,dt):
    # No adjacent voltage used by the predictor. Evaluate the implicit part
    # after the step with the same observed terminal voltage on both sides.
    terms=history(v,dt)
    out=np.full_like(v[1:],law['bias'])
    for (i,j,k),w in zip(law['powers'],law['coef'],strict=True):
        out+=w*(terms[:,:,i]*terms[:,:,j]*terms[:,:,k])
    return out+law['direct']*np.diff(v,axis=0)

def measures(e,dt):
    return dict(rms_pA=float(np.sqrt(np.mean(e*e))),peak_pA=float(np.max(np.abs(e))),
        abs_net_charge_fC=float(abs(e.sum()*dt)),
        worst_interval_abs_charge_fC=float(np.ptp(np.r_[0.,np.cumsum(e)])*dt))

def main(a):
    dt=.025
    a.out.mkdir(exist_ok=True,parents=True)
    solver,init,header=compile_load(a.graph,dt,a.work)
    laws=json.loads(a.laws.read_text())
    assert laws['dt']==dt
    bycut={r['keep']:r for r in laws['variants']}
    with a.cells.open() as f:k_by_id={int(row['GrC_ID']):int(row['exact_keep_PF']) for row in csv.DictReader(f)}
    data=json.loads(a.record.read_text())
    cases=data['case_names']
    cuts=np.array([k_by_id[int(x.split('_')[-1])] for x in cases])
    assert len(cuts)==150 and set(cuts)<=set(range(1,13))
    m=None if a.raw.is_dir() else np.load(a.raw,mmap_mode='r')
    if m is not None:assert m.shape==(14,12001,len(cuts),25) and m.dtype==np.float64
    allrows=[]
    example=None
    for k0 in sorted(set(cuts)):
        k=int(k0)
        indices=np.flatnonzero(cuts==k)
        path=a.raw/(str(k)+'.f64') if m is None else a.raw
        wave=np.memmap(path,mode='r',dtype=np.float64,shape=(12001,len(cuts),25)) if m is None else m[k]
        assert sha(wave)==data['groups'][str(k)]['trace_sha256']
        for start in range(0,len(indices),12):
            s=indices[start:start+12]
            raw=np.array(wave[:,s,7+k:9+k])
            port=raw[:,:,0]
            assert np.allclose(port[0],-65.,rtol=0.,atol=0.)
            exact=forward(solver,init,port.T,k,dt)[:,:,0].T
            hybrid=geometry(k)[0]*(port[1:]-raw[1:,:,1])
            legacy=quadratic(port,bycut[k],dt)
            assert np.isfinite([exact,hybrid,legacy]).all()
            for j,i in enumerate(s):
                row=dict(case=cases[i],cut=k,actual_trajectory_rms_pA=measures(exact[:,j],dt)['rms_pA'])
                for name,values in [('hybrid',hybrid),('quad',legacy)]:
                    for stat,val in measures(values[:,j]-exact[:,j],dt).items():row[name+'_'+stat]=val
                if cases[i]=='arc07_3074':
                    example=row.copy()
                    np.savez_compressed(a.out/'current_3074.npz',v=port[:,j],exact=exact[:,j],
                        hybrid=hybrid[:,j],quad=legacy[:,j],time_ms=dt*np.arange(1,len(port)))
                allrows.append(row)
        print('cut',k,'series',len(indices),flush=True)
        del wave
        if m is not None:m._mmap.madvise(mmap.MADV_DONTNEED)
        discard(path)
    assert len(allrows)==150 and len(set(r['case'] for r in allrows))==150 and example['cut']==3
    with (a.out/'current.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(sorted(allrows,key=lambda r:r['case']))
    summary=dict(scope='All 150 nominal archive trajectories, exactly the 15 physical cuts. '
                 'Both predictions are evaluated along the same free hybrid boundary voltage history. '
                 'The comparator propagates the full hidden state under that voltage. '
                 'The old predictor values are clamped, not a second free simulation.',
                 dt=dt,samples=len(allrows)*12000,case_count=len(allrows),header=header,graph=digest(a.graph),
                 source=digest(__file__),solver=digest(Path(__import__('check_load').__file__).with_name('load.cpp')),
                 laws=digest(a.laws),events_record=digest(a.record),wiring=digest(a.cells),
                 rows_sha256=digest(a.out/'current.csv'),example_sha256=digest(a.out/'current_3074.npz'),example=example)
    for name in ('hybrid','quad'):
        summary[name]=dict(rms_pA=float(np.mean([r[name+'_rms_pA']**2 for r in allrows])**.5),
                worst_rms_pA=max(r[name+'_rms_pA'] for r in allrows),
                peak_pA=max(r[name+'_peak_pA'] for r in allrows),
                worst_interval_fC=max(r[name+'_worst_interval_abs_charge_fC'] for r in allrows))
    (a.out/'current.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary['hybrid'],summary['quad'],summary['example'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('graph','work','laws','raw','record','out','cells'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
