"""Grid sensitivity of fixed full-cell detectors. No fitting or revised reference."""
from pathlib import Path
import json,argparse
from hashlib import sha256
import numpy as np
from rate_score import spikes,LABELS


def inspect(raw,events):
    from scipy.signal import find_peaks
    rows=[]
    for tag,name in [('dev','step70'),('challenge','long65'),('challenge','input07_0'),('challenge','input15_0')]:
        for dt in [.025,.0125]:
            base=f'{tag}_{dt}_ref'
            m=json.loads((raw/(base+'.json')).read_text())
            idx=next(j for j,r in enumerate(m['cases']) if r['name']==name)
            data=np.load(raw/(base+'.npy'),mmap_mode='r')
            record=dict(case=name,dt_ms=dt,drive=m['cases'][idx].get('clamp'),sites={},hash=m['traces_sha256'])
            for site in ('soma','ais','aa63','pf10','pf250'):
                x=np.array(data[:,idx,m['labels'].index(site)])
                ticks=np.flatnonzero((x[:-1]<-20.)&(x[1:]>=-20.))+1
                if site in LABELS:np.testing.assert_array_equal(ticks,events[base,name,site])
                # Secondary diagnostic only. Do not relabel discharges or terminal events.
                loc,p=find_peaks(x,prominence=10.,height=-40.,distance=round(1./dt))
                z=dict(n_minus20=len(ticks),n_0=int(np.sum((x[:-1]<0)&(x[1:]>=0))),
                    peaks_10mV_prominence=len(loc),peak_range_mV=[float(min(x[loc])),float(max(x[loc]))] if len(loc) else [],
                    n_of_these_peaks_below_threshold=int(np.sum(x[loc]<-20.)))
                record['sites'][site]=z
            rows.append(record)
            print(name,dt,[(site,d['n_minus20'],d['n_0'],d['peaks_10mV_prominence']) for site,d in record['sites'].items()])
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for f in ('events','raw','out'):p.add_argument('--'+f,type=Path,required=True)
    a=p.parse_args()
    events=spikes(a.events)
    info=dict(reference_sha256=sha256(a.events.read_bytes()).hexdigest(),
       scope='Same stimulus definitions, native 64-CV implementation on two grids. Sensitivity diagnostic only. '
             'Peaks use 10 mV prominence, height at least -40 mV and spacing at least 1 ms. '
             'The frozen detector is always an upward -20 mV crossing.',
       grids={},site_comparison=inspect(a.raw,events))
    for bank in ['dev','challenge','archive']:
        for tag in ['soma','aa63','pf250']:
            x,y=f'{bank}_0.025_ref',f'{bank}_0.0125_ref'
            data={c:(len(v),len(events[y,c,s])) for (k,c,s),v in events.items() if k==x and s==tag}
            info['grids'][bank+'/'+tag]=dict(n=len(data),coarse=sum(i for i,j in data.values()),
                fine=sum(j for i,j in data.values()),absolute_error=sum(abs(i-j) for i,j in data.values()),
                differing={k:v for k,v in data.items() if v[0]!=v[1]})
    a.out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
