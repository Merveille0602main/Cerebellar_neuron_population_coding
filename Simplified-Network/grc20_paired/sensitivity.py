"""Holdout conduction delays and time step sensitivity. Uses only saved traces."""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from analyze import metrics, travel, predict, write_csv, MODELS, crossing


def diagnose(out, dt, data, cases, ts, cal):
    """Exploratory checks after observing the first grid. Do not change the pass criteria."""
    t=data["t"]
    names=[c["name"] for c in cases]
    iti=names.index("step30")
    strong=names.index("step70")
    spatial={}
    for site in ("soma","ais","aa63","aa117","pf10","pf30"):
        spatial[site]={}
        for m in MODELS:
            k=m+"_"+site
            y=data[k][:,iti]
            first=ts[k][iti][0]
            p=np.searchsorted(t,first)+np.argmax(y[(t>=first)&(t<first+1.5)])
            trough=np.min(y[(t>=t[p])&(t<t[p]+4)])
            spatial[site][m]=dict(
                blank_end_mV=float(data[k][-1,0]),step30_first_peak_mV=float(y[p]),
                step30_post_peak_min_4ms_mV=float(trough),
                step70_counts_by_threshold_mV={v:len(crossing(data[k][:,strong],t,v)) for v in (-30,-20,-10,0)})
    # Isolate distal rule error over all test trains, even if the reduced model misfired.
    rule={}
    for x in cal:
        e,constant,skipped=[],[],[]
        ncases=0
        for i,c in enumerate(cases):
            if c["name"].startswith("isi"): continue
            src,ref=ts["full_pf30"][i],ts["full_pf"+str(x)][i]
            if len(src)!=len(ref):
                skipped.append(c["name"])
            elif len(src):
                ncases+=1
                e.extend(abs(predict(src,cal[x])-ref))
                constant.extend(abs(predict(src,cal[x],True)-ref))
        rule[x]=dict(matched_cases=ncases,ref_count_mismatches=skipped,n=len(e),
                     interval_worst_ms=float(max(e)),interval_mean_ms=float(np.mean(e)),
                     constant_worst_ms=float(max(constant)),constant_mean_ms=float(np.mean(constant)))
    result=dict(spatial=spatial,full_source_rule=rule,
                soma_times_ms={c["name"]:{m:ts[m+"_soma"][i].tolist() for m in MODELS}
                               for i,c in enumerate(cases)})
    (out/f"diagnosis_{dt}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


def read(out, dt):
    meta=json.loads((out/f"protocol_{dt}.json").read_text(encoding="utf8"))
    with np.load(out/f"traces_{dt}.npz", allow_pickle=False) as file:
        data=dict(file)
    t=data["t"]
    cases=meta["cases"]
    ts,rows=metrics(t,data,cases)
    cal,_=travel(cases,ts,meta["sites_um"][2:])
    diagnose(out,dt,data,cases,ts,cal)
    delays=[]
    for i,c in enumerate(cases):
        if c["name"].startswith("isi"): continue
        for x in [30,*cal]:
            source=10 if x==30 else 30
            a=ts[f"full_pf{source}"][i]
            b=ts[f"reduced_pf{source}"][i]
            target=ts[f"full_pf{x}"][i]
            estimate=ts["reduced_pf30"][i] if x==30 else predict(b,cal[x])
            if len(a)==len(b)==len(target)==len(estimate) and len(a):
                for k,(s0,s1,d0,d1) in enumerate(zip(a,b,target,estimate),start=1):
                    delays.append(dict(protocol=c["name"],source_um=source,site_um=x,event=k,
                         method="voltage" if x==30 else "event_model",full_lag_ms=d0-s0,
                         reduced_lag_ms=d1-s1,lag_error_ms=(d1-s1)-(d0-s0),arrival_error_ms=d1-d0))
    if delays: write_csv(out/f"transit_{dt}.csv",delays)
    stats={}
    for x in [30,*cal]:
        subset=[r for r in delays if r["site_um"]==x]
        if not subset: continue
        lag_err=np.array([abs(r["lag_error_ms"]) for r in subset])
        arr_err=np.array([abs(r["arrival_error_ms"]) for r in subset])
        stats[x]=dict(n=len(subset),matched_cases=len(set(r["protocol"] for r in subset)),
                      median_full_ms=float(np.median([r["full_lag_ms"] for r in subset])),
                      median_reduced_ms=float(np.median([r["reduced_lag_ms"] for r in subset])),
                      worst_lag_ms=float(lag_err.max()),mean_abs_lag_ms=float(lag_err.mean()),
                      worst_arrival_ms=float(arr_err.max()),mean_abs_arrival_ms=float(arr_err.mean()),
                      worst_case=subset[arr_err.argmax()]["protocol"])
    return meta,ts,rows,stats


def contrast(out):
    coarse,a,_,s0=read(out,.025)
    fine,b,_,s1=read(out,.0125)
    assert coarse["cases"]==fine["cases"] and coarse["sources"]==fine["sources"]
    names=[c["name"] for c in fine["cases"]]
    changes={}
    for site in ("full_soma","reduced_soma","full_pf30","reduced_pf30","full_pf990"):
        times=[(x,y) for x,y in zip(a[site],b[site]) if len(x)==len(y) and len(x)]
        changes[site]=dict(count_mismatches=[name for name,x,y in zip(names,a[site],b[site]) if len(x)!=len(y)],
                          max_abs_first_ms=max((float(abs(x[0]-y[0])) for x,y in times),default=None),
                          max_abs_matched_ms=max((float(np.max(abs(x-y))) for x,y in times),default=None))
    result=dict(same_protocols=True,step_sensitivity=changes,holdout_transit={"0.025":s0,"0.0125":s1})
    (out/"sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(changes))
    print(json.dumps(s1.get(990)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results")
    contrast(p.parse_args().output)
