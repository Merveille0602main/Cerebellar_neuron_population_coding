"""Exhaustive matched-input, same-grid readout. Use NumPy only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
sys.path.insert(0,str(HERE.parent/'grc20_paired'))
from analyze import first_shape
GATES=json.loads((HERE/'gates.json').read_text())
LIMITS={k:v for k,v in GATES.items() if k.startswith('max_')}


def read(work,key):
    meta=json.loads((work/(key+'.json')).read_text())
    v=np.load(work/(key+'.npy'),mmap_mode='r')
    if hashlib.sha256(v).hexdigest()!=meta['traces_sha256']:
        raise ValueError('Corrupt data')
    if v.dtype!=np.float64 or v.shape!=(round(meta['duration_ms']/meta['dt_ms'])+1,
                                     len(meta['cases']),len(meta['labels'])):
        raise ValueError('Unexpected trace format')
    return meta,v


def crossings(y,dt,level):
    labels=[]
    for v in y.T:
        k=np.flatnonzero((v[:-1]<level)&(v[1:]>=level))
        labels.append((k+1,(k+(level-v[k])/(v[k+1]-v[k]))*dt))
    return labels


def compare(a,b,x,y,stem,output):
    for key in ('cases','input_sha256','dt_ms','labels','duration_ms','receptor_rows','device','jax','braincell'):
        if a[key]!=b[key]:
            raise ValueError(key)
    assert a['n_cv']==64 and a['model']=='ref'
    dt=a['dt_ms']
    t=np.arange(len(x))*dt
    sites=a['labels'][:-4]
    assert sites[6]=='aa63' and sites[8:]==['pf'+str(10+20*k) for k in range(13)]
    detector=[6]+list(range(8,len(sites)))
    details=[]
    case_rows=[]
    rest=a['cases'][0]['kind']=='control'
    all_tick=[]
    failed=[]
    counter={key:0 for key in ('soma','aa63','pf','other')}
    matched={key:0 for key in counter}
    gates={k:0. for k in LIMITS}
    worst={k:None for k in gates}
    for i,case in enumerate(a['cases']):
        name=case['name']
        xx,yy=(np.array(v[:,i]) for v in (x,y))
        if not all(np.isfinite(w).all() for w in (xx,yy)):
            raise ValueError('Nonfinite traces')
        errors={k:0. for k in LIMITS}
        why=[]
        threshold=GATES['threshold_mV']
        sx,sy=(crossings(v[:,:-4],dt,threshold) for v in (xx,yy))
        for j,(s,((p,ta),(q,tb))) in enumerate(zip(sites,zip(sx,sy))):
            group='pf' if s.startswith('pf') else s if s in ('soma','aa63') else 'other'
            equal=len(p)==len(q)
            counter[group]+=len(p)
            tick=err=None
            if not equal:
                why.append('count_'+s)
            elif len(p):
                matched[group]+=len(p)
                err=float(np.max(abs(ta-tb)))
                tick=int(np.max(abs(p-q)))
                errors['max_event_error_ms']=max(errors['max_event_error_ms'],err)
                if j in detector:
                    all_tick.extend(abs(p-q).tolist())
                    errors['max_detector_tick_time_error_ms']=max(errors['max_detector_tick_time_error_ms'],tick*dt)
            details.append(dict(case=name,site=s,ref=len(p),test=len(q),tick_max=tick,error_ms=err))
        c1,c2=sx[0][1],sy[0][1]
        if len(c1) and len(c2):
            peak,w=first_shape(xx[:,0],t,c1)
            pq,z=first_shape(yy[:,0],t,c2)
            errors['max_first_peak_error_mV']=float(abs(peak-pq))
            if w is None or z is None:
                why.append('missing_halfwidth')
            else:
                errors['max_first_halfwidth_relative']=float(abs(z/w-1.))
        elif not len(c1) and not len(c2):
            errors['max_silent_somatic_error_mV']=float(np.max(abs(xx[:,0]-yy[:,0])))
            if rest and case['kind'] in ('syn','paired'):
                ma=float(np.max(xx[:,0]-x[:,0,0]))
                mb=float(np.max(yy[:,0]-y[:,0,0]))
                if ma>=1.:
                    errors['max_epsp_relative_above_1mV']=abs(mb/ma-1.)
        # Same post-step dendritic calcium readout and units as bsb_validation/record.py.
        ia,ib=[v[1:,-4:].sum(axis=0)*dt for v in (xx,yy)]
        if np.any(ia<=0) or np.any(ib<=0):
            raise ValueError('Invalid calcium integral')
        errors['max_dendrite_calcium_auc_relative']=float(np.max(abs(ib/ia-1.)))
        for key,value in errors.items():
            if value>LIMITS[key]+1e-12:
                why.append(key)
            if value>gates[key]:
                worst[key]=name
                gates[key]=value
        if why:failed.append(name)
        case_rows.append(dict(case=name,kind=case['kind'],ref_soma=len(c1),trial_soma=len(c2),
            ref_pf250=len(sx[-1][0]),trial_pf250=len(sy[-1][0]),
            max_abs_soma_mV=float(np.max(abs(xx[:,0]-yy[:,0]))),
            mean_abs_soma_mV=float(np.mean(abs(xx[:,0]-yy[:,0]))),
            **errors,failed=' '.join(why)))
    def warm(meta):
        return float(np.median(meta['scan_seconds'][2:]))
    counts={k:sum(d['ref']!=d['test'] for d in details if d['site'].startswith(k))
            for k in ('soma','aa63','pf')}
    result=dict(reference=a['model'],model=b['model'],cv=b['n_cv'],n=len(case_rows),
         dt_ms=dt,device=b['device'],n_passed=len(case_rows)-len(failed),failures=failed,
         passed=not failed,count_mismatch_cases_sites=counts,
         reference_events=counter,matched_count_events=matched,
         detector_ticks_when_counts_match=dict(total=len(all_tick),same=all_tick.count(0),
                       worst=max(all_tick,default=None)),maxima=gates,worst_case=worst,
         reference_warm_block_s=warm(a),trial_warm_block_s=warm(b),omit_initial_blocks=2,
         warm_ratio=warm(a)/warm(b),input_sha256=a['input_sha256'],receptor_rows=a['receptor_rows'],
         reference_sha256=a['traces_sha256'],trial_sha256=b['traces_sha256'],
         source_versions_agree=a['sources']==b['sources'],
         matched_only='Time errors exclude unmatched counts, which always fail.',
         gates_sha256=hashlib.sha256((HERE/'gates.json').read_bytes()).hexdigest())
    output.mkdir(parents=True,exist_ok=True)
    for suffix,rows in [('cases',case_rows),('events',details)]:
        with (output/f'{stem}_{suffix}.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (output/f'{stem}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(stem,'passed',result['n_passed'],'/',result['n'],'mismatches',counts,'tick',result['detector_ticks_when_counts_match'],
          'max ms',round(gates['max_event_error_ms'],6),'warm ratio',round(result['warm_ratio'],3),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,default=OUT/'raw')
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--keys',nargs='*')
    args=p.parse_args()
    keys=args.keys or sorted(f.stem for f in args.work.glob('*.json') if not f.stem.endswith('_ref'))
    for key in keys:
        ref=key.rsplit('_',1)[0]+'_ref'
        a,x=read(args.work,ref)
        b,y=read(args.work,key)
        compare(a,b,x,y,key,args.output)
