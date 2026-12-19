"""Quantify timing sensitivity of the two records without phase alignment."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
directory=here/"intrinsic64"


def spikes(dt,p):
    with np.load(directory/f"voltage_{dt}.npz") as data:
        v,t=data[p+"_mV"],data["time_ms"]
    i=np.flatnonzero((v[:-1]<0)&(v[1:]>=0))
    return t[i]-dt*v[i]/(v[i+1]-v[i])


def run():
    meta=json.loads((directory/"summary.json").read_text())
    runs=meta["runs"]
    steps=[r["dt_ms"] for r in runs]
    if steps!=[.05,.025]:
        raise ValueError(steps)
    report=dict(dt_ms=steps, convention="Interpolated soma crossings at 0 mV. Fine minus coarse by order, "
        "only if counts agree within an epoch. No time shifting.", populations={})
    for p in runs[0]["cells"]:
        a,b=[spikes(dt,p) for dt in steps]
        out=dict(all_spike_ms=[a.tolist(),b.tolist()],epochs={})
        for i,s in enumerate((a,b)):
            if len(s)!=runs[i]["cells"][p]["reported_events"]:
                raise ValueError(f"Count mismatch in {p}")
        for window,start,end in [["initial",0,100],*meta["epochs_ms"]]:
            x,y=[s[(s>=start)&(s<end)] for s in (a,b)]
            row=dict(count=[len(x),len(y)])
            if len(x)==len(y) and len(x):
                row.update(first_delta_ms=float(y[0]-x[0]),max_abs_delta_ms=float(np.max(np.abs(y-x))),
                           median_abs_delta_ms=float(np.median(np.abs(y-x))))
                if len(x)>1:
                    row.update(median_isi_ms=[float(np.median(np.diff(t))) for t in (x,y)])
            out["epochs"][window]=row
        report["populations"][p]=out
        print(p,[(k,d["count"],round(d.get("first_delta_ms",0),4),round(d.get("max_abs_delta_ms",0),4))
                 for k,d in out["epochs"].items()])
    (here/"clamp_comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
