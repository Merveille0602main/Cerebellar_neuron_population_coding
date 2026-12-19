"""Offline comparison. Calibration is restricted to forced 1 ms pulse pairs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("full","reduced")


def crossing(v,t,threshold=-20.):
    i=np.flatnonzero((v[:-1]<threshold)&(v[1:]>=threshold))
    return t[i]+(t[i+1]-t[i])*(threshold-v[i])/(v[i+1]-v[i])


def first_shape(y,t,tsp):
    """Full width at half height above the local pre-spike minimum, ms."""
    if not len(tsp): return None,None
    k=np.searchsorted(t,tsp[0])
    lo=max(0,np.searchsorted(t,tsp[0]-1.5))
    hi=min(len(t),np.searchsorted(t,tsp[0]+2.5))
    p=k+int(np.argmax(y[k:hi]))
    half=(y[lo:k].min()+y[p])/2
    up=crossing(y[lo:p+1],t[lo:p+1],half)
    dn=crossing(-y[p:hi],t[p:hi],-half)
    return float(y[p]), (float(dn[0]-up[-1]) if len(dn) and len(up) else None)


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def metrics(t, v, cases):
    times={key:[crossing(y,t) for y in val.T] for key,val in v.items()
           if key.startswith(("full_","reduced_")) and not key.endswith("_nS")}
    rows=[]
    for i,c in enumerate(cases):
        kind=c["kind"]
        row={"protocol":c["name"],"type":kind}
        for m in MODELS:
            y=v[m+"_soma"][:,i]
            spikes=times[m+"_soma"][i]
            peak,width=first_shape(y,t,spikes)
            peak_epsp=None
            if kind=="syn" and not len(spikes):
                evoked=y-v[m+"_soma"][:,0]
                peak_epsp=float(evoked[(t>=20)&(t<65)].max())
            for label,val in (("count",len(spikes)),("first_ms",float(spikes[0]) if len(spikes) else None),
                              ("first_peak_mV",peak),("first_width_ms",width),
                              ("EPSP_mV",peak_epsp),("pf30_count",len(times[m+"_pf30"][i]))):
                row[m+"_"+label]=val
        for feature in ("count","first_ms","first_peak_mV","first_width_ms","EPSP_mV","pf30_count"):
            x,y=row["full_"+feature],row["reduced_"+feature]
            row["delta_"+feature]=None if x is None or y is None else y-x
        for key in ("first_width_ms","EPSP_mV"):
            row["relative_"+key]=(row["delta_"+key]/row["full_"+key]
                                  if row["full_"+key] and row["delta_"+key] is not None else None)
        e=v["reduced_soma"][:,i]-v["full_soma"][:,i]
        row["soma_rmse_mV"]=float(np.mean(e**2)**.5)
        for tap in ("soma","ais","aa117","pf10","pf30"):
            a,b=times["full_"+tap][i],times["reduced_"+tap][i]
            row[tap+"_max_abs_time_ms"]=float(np.max(abs(b-a))) if len(a) and len(a)==len(b) else None
        rows.append(row)
    return times,rows


def calibrate(cases, times, sites):
    """Teacher-only calibration, no test event used in fitting. No dependence on future ISI."""
    by_site={}
    for x in sites:
        first=[]
        pairs=[]
        for i,c in enumerate(cases):
            if not c["name"].startswith("isi"): continue
            a=times["full_pf30"][i]
            b=times["full_pf"+str(x)][i]
            if len(a) and len(b): first.append(float(b[0]-a[0]))
            if len(a)==len(b)==2:
                pairs.append([float(a[1]-a[0]),float(b[1]-a[1])])
        if not first: raise ValueError("No calibration spikes")
        by_site[x]=dict(first=float(np.median(first)),pairs=sorted(pairs))
    return by_site


def predict(source,calibration,constant=False):
    """Map a causal PF30 event train to one distal site. Times exclude chemical delay."""
    lag=np.full(len(source),calibration["first"])
    if not constant and len(lag)>1 and calibration["pairs"]:
        intervals, delays=np.asarray(calibration["pairs"]).T
        lag[1:]=np.interp(np.diff(source),intervals,delays)
    return np.asarray(source)+lag


def travel(cases,times,sites):
    cal=calibrate(cases,times,sites)
    pairs=[]
    for i,c in enumerate(cases):
        for x in sites:
            a=times["full_pf30"][i]
            b=times["reduced_pf30"][i]
            ref=times["full_pf"+str(x)][i]
            if not (len(a) or len(b) or len(ref)): continue
            ok=len(a)==len(b)==len(ref) and len(a)>0
            def summary(e):
                return (float(np.mean(abs(e))),float(np.max(abs(e)))) if ok else (None,None)
            true_delay=ref-a if ok else None
            estimated=predict(b,cal[x])
            if ok:
                start=b-a
                total=estimated-ref
                lag_only=predict(a,cal[x])-ref
                const=predict(b,cal[x],True)-ref
            else:
                start=total=lag_only=const=None
            row=dict(protocol=c["name"],group="calibration" if c["name"].startswith("isi") else "test",
                     type=c["kind"],distance_um=x,ref_source=len(a),pred_source=len(b),
                     ref_arrivals=len(ref),matched=ok,
                     first_transit_ms=float(true_delay[0]) if ok else None,
                     first_predicted_transit_ms=float(estimated[0]-b[0]) if ok else None,
                     causal=bool(np.all(np.diff(estimated)>0)))
            for k,e in (("source",start),("lag_only",lag_only),("constant",const),("total",total)):
                row[k+"_mae_ms"],row[k+"_worst_ms"]=summary(e)
            pairs.append(row)
    return cal,pairs

def compare(out,dt):
    meta=json.loads((out/f"protocol_{dt}.json").read_text(encoding="utf8"))
    with np.load(out/f"traces_{dt}.npz",allow_pickle=False) as data:
        v=dict(data)
    cases=meta["cases"]
    limits=meta["limits"]
    times,rows=metrics(v["t"],v,cases)
    cal,pairs=travel(cases,times,meta["sites_um"][2:])
    write_csv(out/f"cell_{dt}.csv",rows)
    write_csv(out/f"propagation_{dt}.csv",pairs)
    def maximum(items,k):
        return max((abs(r[k]) for r in items if r[k] is not None),default=None)
    def group(kind):
        subset=[r for r in rows if r["type"]==kind]
        events=[r for r in subset if r["full_count"]]
        f=maximum(subset,"delta_first_ms")
        peak=maximum(subset,"delta_first_peak_mV")
        width=maximum(subset,"relative_first_width_ms")
        eps=maximum(subset,"relative_EPSP_mV")
        counts=sum(r["delta_count"]==0 for r in subset)
        return dict(cases=len(subset),counts_equal=counts,
                    full_spikes=sum(r["full_count"] for r in subset),
                    reduced_spikes=sum(r["reduced_count"] for r in subset),
                    max_first_ms=f,max_first_peak_mV=peak,max_first_width_rel=width,
                    matched_subthreshold=sum(r["relative_EPSP_mV"] is not None for r in subset),
                    max_epsp_rel=eps,max_all_spike_ms_matched=maximum(subset,"soma_max_abs_time_ms"),
                    passed=bool(counts==len(subset) and events and f is not None and f<=limits["first_spike_ms"]
                        and peak is not None and peak<=limits["peak_mV"] and width is not None
                        and width<=limits["width_relative"]
                        and all(r["relative_first_width_ms"] is not None for r in events)
                        and (kind!="syn" or (eps is not None and eps<=limits["epsp_relative"]))))
    def site(x):
        subset=[r for r in pairs if r["group"]=="test" and r["distance_um"]==x]
        ok=[r for r in subset if r["matched"]]
        m=maximum(ok,"total_worst_ms")
        return dict(active_cases=len(subset),matched_cases=len(ok),
                    max_source_ms=maximum(ok,"source_worst_ms"),
                    max_lag_only_ms=maximum(ok,"lag_only_worst_ms"),
                    max_constant_ms=maximum(ok,"constant_worst_ms"),
                    max_total_ms=m,passed=bool(ok and len(ok)==len(subset) and
                                             all(r["causal"] for r in ok) and m<=limits["pf_ms"]))
    direct=[r for r in rows if r["protocol"]!="rest"]
    report={"dt_ms":dt,"limits":limits,"calibration":cal,
            "rest_max_error_mV":float(abs(v["full_soma"][:,0]-v["reduced_soma"][:,0]).max()),
            "step":group("step"),"pulse":group("pulse"),"syn":group("syn"),
            "pf30_max_matched_ms":maximum(direct,"pf30_max_abs_time_ms"),
            "pf30_count_mismatch":[r["protocol"] for r in direct if r["delta_pf30_count"]],
            "distal":{x:site(x) for x in cal}}
    report["passed"]=bool(report["rest_max_error_mV"]<=limits["voltage_mV"] and
        all(report[k]["passed"] for k in ("step","pulse","syn")) and
        report["pf30_max_matched_ms"] is not None and report["pf30_max_matched_ms"]<=limits["pf_ms"]
        and not report["pf30_count_mismatch"] and all(i["passed"] for i in report["distal"].values()))
    (out/f"metrics_{dt}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE/"results")
    p.add_argument("--dt",nargs="+",type=float,default=[.025,.0125])
    args=p.parse_args()
    for step in args.dt: compare(args.output,step)
