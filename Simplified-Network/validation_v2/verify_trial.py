"""Independently check saved chunks against soma events, including across boundaries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from trial import GRC, GOC, MUTES, ticks


def verify(root,exclude=0.):
    meta=json.loads((root/"summary.json").read_text())
    if meta["status"]!="completed":
        raise ValueError("Incomplete run")
    design=meta["design"]
    dt=design["dt_ms"]
    first=ticks(exclude,dt) if exclude else 0
    n=ticks(design["duration_ms"],dt)
    size=ticks(design["chunk_ms"],dt)
    if (first>=n or n!=meta["steps"] or n%size or [(x["first_tick"],x["n"]) for x in meta["chunks"]]
        !=[(i,size) for i in range(0,n,size)]):
        raise ValueError("Bad chunk grid or analysis window")
    token=sha256(json.dumps(json.loads((root/"mf_ticks.json").read_text()),sort_keys=True).encode()).hexdigest()
    if token!=design["mf_ticks_sha256"]:
        raise ValueError("MF schedule mismatch")
    with np.load(root/"members.npz") as d:
        members={p:d[p] for p in (GRC,GOC)}
    peaks=meta["peak_g_nS"]
    if design["record_g"]:
        if len(peaks)!=9 or not np.all(np.isfinite(list(peaks.values()))):
            raise ValueError("Incomplete peak measurements")
        for k,g in peaks.items():
            silenced=any(k.startswith(c+"_") for c in MUTES[meta["condition"]])
            if (silenced and g!=0) or (not silenced and design["protocol"]=="dispersed" and
                                      meta["condition"]=="intact" and g<=0):
                raise ValueError("Unexpected peak for "+k)
    out={"exclude_ms":exclude,"observed_ms":(n-first)*dt,"condition":meta["condition"],
         "design":design,"verification":"Pre-step voltages vs left-labelled soma events. "
         "Final tick excluded from crossing check only. All reported events included in counts.",
         "populations":{}}
    for p,ids in members.items():
        core=np.array(meta["readout"][p])
        previous=None
        observed=[]
        expected=[]
        all_counts=np.zeros(len(ids),dtype=int)
        kept=np.zeros(len(ids),dtype=int)
        vmin,vmax=np.inf,-np.inf
        for tick in range(0,n,size):
            with np.load(root/f"chunk_{tick:08d}.npz") as d:
                v=d[p+"_core_mV"]
                lo,hi=d[p+"_range_mV"]
                t=d[p+"_ticks"]
                src=d[p+"_ids"]
            if (v.shape!=(size,len(core)) or not np.isfinite(v).all() or not np.isin(src,ids).all()
                or not np.all((t>=tick)&(t<tick+size)) or lo>v.min() or hi<v.max()):
                raise ValueError("Invalid chunk "+str(tick))
            vmin,vmax=min(vmin,float(lo)),max(vmax,float(hi))
            block=v if previous is None else np.vstack((previous,v))
            i,j=np.nonzero((block[:-1]<0)&(block[1:]>=0))
            expected.extend(zip(i+tick-int(previous is not None),core[j]))
            previous=v[-1]
            mask=np.isin(src,core)&(t<n-1)
            observed.extend(zip(t[mask],src[mask]))
            np.add.at(all_counts,np.searchsorted(ids,src),1)
            np.add.at(kept,np.searchsorted(ids,src[t>=first]),1)
        if sorted(observed)!=sorted(expected):
            raise ValueError("Soma threshold/event mismatch "+p)
        indices=np.searchsorted(ids,core)
        if meta["spikes"][p]!=dict(total=int(all_counts.sum()),core=int(all_counts[indices].sum()),
                                   active=int(np.count_nonzero(all_counts))):
            raise ValueError("Soma count mismatch "+p)
        result=dict(all_somatic_range_mV=[vmin,vmax],matched_core_crossings=len(observed))
        for key,counts in (("population",kept),("core",kept[indices])):
            row=dict(n=len(counts),spikes=int(counts.sum()),silent=int(np.sum(counts==0)),
                     mean_spikes_per_cell=float(counts.mean()),max_spikes=int(counts.max()))
            if design["protocol"]=="background":
                rates=counts*1000/out["observed_ms"]
                row.update(mean_hz=float(rates.mean()),p10_median_p90_hz=np.percentile(rates,[10,50,90]).tolist())
            result[key]=row
        out["populations"][p]=result
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--exclude-ms",type=float,default=0)
    args=parser.parse_args()
    report=verify(args.root,args.exclude_ms)
    file=args.root/f"verified_from_{args.exclude_ms:g}ms.json"
    file.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["populations"])
