"""Re-use the original frozen validator, add whole-wave differences and archive checks."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import compare as base

HERE=Path(__file__).resolve().parent


def wave(x,y):
    err=np.zeros(x.shape[-1])
    ss=np.zeros_like(err)
    for i in range(0,len(x),64):
        d=np.abs(x[i:i+64]-y[i:i+64])
        err=np.maximum(err,d.max(axis=(0,1)))
        ss+=np.square(d).sum(axis=(0,1))
    return dict(peak_mV=float(max(err[:-4])),peak_dend_mM=float(max(err[-4:])),
        peak_by_site=err.tolist(),rmse_by_site=np.sqrt(ss/(x.shape[0]*x.shape[1])).tolist())


def historic(x,info,old,key):
    with np.load(old,allow_pickle=False) as z:
        idx,ofs,ticks=z['index'],z['offsets'],z['ticks']
    rows={(str(case),str(site)):ticks[ofs[i]:ofs[i+1]] for i,(name,case,site) in enumerate(idx) if name==key}
    absent=0
    bad=[]
    for i,c in enumerate(info['cases']):
        for j,s in enumerate(info['labels'][:-4]):
            q=(c['name'],s)
            if q not in rows:
                absent+=1
                continue
            v=x[:,i,j]
            ev=np.flatnonzero((v[:-1]<-20.)&(v[1:]>=-20.))+1
            if not np.array_equal(ev,rows[q]):bad.append(q)
    return dict(absent=absent,mismatch_count=len(bad),example=bad[:3],sites=len(rows))


def main(a):
    reports={}
    a.output.mkdir(parents=True,exist_ok=True)
    for dt in a.dt:
        for label in a.banks:
            name=f'{label}_{dt}_'
            ref,x=base.read(a.work,name+'ref')
            new,y=base.read(a.work,name+a.method)
            if not (ref['n_cv']==64 and new['n_cv']==64 and x.shape==y.shape):raise ValueError('Site layout changed')
            summary=base.compare(ref,new,x,y,name+a.method,a.output)
            if not summary['source_versions_agree']:raise ValueError('Original code version mismatch')
            summary['wave']=wave(x,y)
            if a.events is not None and label in ('dev','challenge','archive'):
                summary['prior_reference']=historic(x,ref,a.events,name+'ref')
            summary['kernel']=new['gate_support']
            summary['labels']=ref['labels']
            reports[name+a.method]=summary
            print('worst',summary['wave']['peak_mV'],summary['wave']['peak_dend_mM'],summary.get('prior_reference'),flush=True)
    out=dict(grades=reports,total=sum(z['n'] for z in reports.values()),passed=sum(z['n_passed'] for z in reports.values()),
        soma_events=sum(z['reference_events']['soma'] for z in reports.values()),
        detector_events=sum(z['detector_ticks_when_counts_match']['total'] for z in reports.values()),
        detector_identical=sum(z['detector_ticks_when_counts_match']['same'] for z in reports.values()),
        max_abs_mV=max(z['wave']['peak_mV'] for z in reports.values()),
        max_abs_mM=max(z['wave']['peak_dend_mM'] for z in reports.values()),
        max_ms=max(z['maxima']['max_event_error_ms'] for z in reports.values()),
        max_auc_relative=max(z['maxima']['max_dendrite_calcium_auc_relative'] for z in reports.values()),
        scoring_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest())
    print({k:v for k,v in out.items() if k!='grades'})
    (a.output/'report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',default='packed')
    p.add_argument('--events',type=Path)
    p.add_argument('--dt',type=float,nargs='+',default=[.025,.0125])
    p.add_argument('--banks',nargs='+',default=['dev','challenge','archive'])
    main(p.parse_args())
