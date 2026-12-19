"""Rank developmental grids and interpolate one resistance per design.

No challenge / archive data used here. Interpolation of a sign change is
only a proposal. Grid-level failures are recorded alongside proposals.
"""
import argparse
from pathlib import Path
import json
import numpy as np


def proposals(path):
    d=json.loads(path.read_text())['models']
    truth=d['ref']['step10_pf250_ms']
    families={}
    for k,r in d.items():
        if k=='ref':continue
        m,n=k.split('R')
        if len(r['step10_pf250_ms'])!=len(truth):continue
        delta=np.array(r['step10_pf250_ms'])-truth
        families.setdefault(m,[]).append((int(n),delta,r))
    selected=[]
    for m,rows in families.items():
        rows.sort()
        n,delta,near=min(rows,key=lambda t:t[2]['maxima']['max_event_error_ms'])
        roots=[]
        for (i,x,a),(j,y,b) in zip(rows,rows[1:]):
            if x[-1]*y[-1]>0:continue
            fraction=-x[-1]/(y[-1]-x[-1])
            factor=round(i+fraction*(j-i))
            roots.append((factor, max(abs(x*(1-fraction)+y*fraction))))
        roots.sort(key=lambda z:z[1])
        record=dict(family=m,cv=near['cv'],r=n,nearest_abs_ms=near['maxima']['max_event_error_ms'],
           nearest_failed=near['failures'],proposed=[dict(r=int(r),interpolated_peak_ms=float(pk)) for r,pk in roots])
        selected.append(record)
    return selected


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    a=p.parse_args()
    table=proposals(a.path)
    for r in table:
        print(r['family'],r['cv'],r['r'],round(r['nearest_abs_ms'],6),
              [(q['r'],round(q['interpolated_peak_ms'],5)) for q in r['proposed']])
    (a.path.parent/'proposals.json').write_text(json.dumps(table,indent=2)+'\n')
