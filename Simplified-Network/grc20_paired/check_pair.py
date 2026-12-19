"""Verify trial identity and raw outputs independently of the equivalence decision."""
from pathlib import Path
import numpy as np
import json
from hashlib import sha256
from argparse import ArgumentParser
from analyze import metrics, travel, predict

HERE = Path(__file__).resolve().parent


def check(out,dt):
    s=json.loads((out/f"protocol_{dt}.json").read_text(encoding="utf8"))
    with np.load(out/f"traces_{dt}.npz",allow_pickle=False) as z:
        d=dict(z)
    for source in ("grc20.py","run_pair.py"):
        assert sha256((HERE/source).read_bytes()).hexdigest()==s["sources"][source]
    cases=s["cases"]
    names=[x["name"] for x in cases]
    assert len(set(names))==len(cases)==25
    t=d["t"]
    np.testing.assert_allclose(t,np.arange(0.,120.,dt),atol=1.e-8,rtol=0)
    ts,rows=metrics(t,d,cases)
    for m in ("full","reduced"):
        soma=d[m+"_soma"]
        assert soma.shape == (len(t),25) and soma.dtype == np.float64
        np.testing.assert_allclose(soma[0],-65.,atol=1.e-7)
        assert np.isfinite(soma).all() and -180 < soma.min() and soma.max()<140
        assert len(ts[m+"_soma"][0])==0
        for i,c in enumerate(cases):
            start=min([x[0] for x in c["clamp"]] + [x[0] for x in c["exc"]+c["inh"]] + [120])
            np.testing.assert_allclose(soma[t<start,i],soma[t<start,0],atol=1.e-7,rtol=0)
        assert np.max(soma[(t>=10)&(t<100),names.index("step45")])>0
        assert np.max(soma[(t>=20)&(t<50),names.index("mf1")] - soma[(t>=20)&(t<50),0])>0.1
    # Verify every receptor's group assignment and first effective delivery.
    syn=[c for c in cases if c["kind"]=="syn"]
    starts={}
    for key,kind in (("ampa","exc"),("nmda","exc"),("gaba","inh")):
        g=d["full_"+key+"_nS"]
        assert g.shape==(len(t),len(syn))
        np.testing.assert_allclose(g,d["reduced_"+key+"_nS"],rtol=0,atol=1.e-9)
        starts[key]={}
        for j,c in enumerate(syn):
            # Diffusion-only NMDA starts many orders of magnitude below 1e-10 nS.
            # Check the first positive sample, and store the time at 1e-10 separately.
            ix=np.flatnonzero(g[:,j]>0.)
            if not len(c[kind]):
                assert not len(ix)
            else:
                actual=float(t[ix[0]])
                assert 0 <= actual-min(x[0] for x in c[kind])+1.e-8 <= 3*dt+1.e-8
                starts[key][c["name"]]=dict(first_positive=actual,
                    above_1e_10_nS=float(t[np.flatnonzero(g[:,j]>1.e-10)[0]]))
    g=d["full_ampa_nS"]
    for k in (2,3,4):
        np.testing.assert_allclose(g[:,k-1],k*g[:,0],atol=1.e-8,rtol=0)
    # Optional regression against the previously recorded two-pulse run.
    archived=HERE.parent/"design_v3/results/grid.json"
    differences={}
    if archived.exists():
        data=json.loads(archived.read_text(encoding="utf8"))
        control=next(x for x in data["results"] if x["mode"]=="base" and x["dt_ms"]==dt)
        for site in ("soma","ais","aa117","pf10","pf230","pf990"):
            old=control["probes"][site]["up_ms"]
            now=ts["full_"+site][names.index("historical")]
            np.testing.assert_allclose(now,old,atol=1.e-5,rtol=0)
            differences[site]=float(np.max(abs(now-old)))
    cal,pairs=travel(cases,ts,s["sites_um"][2:])
    positions=list(cal)
    events=[]
    for i,c in enumerate(cases):
        b=ts["reduced_pf30"][i]
        for x in positions:
            simulated=ts["full_pf"+str(x)][i]
            inferred=predict(b,cal[x])
            for key,times in (("reference_threshold",simulated),("estimated_from_reduced_pf30",inferred)):
                events.append(dict(protocol=c["name"],site_um=x,method=key,
                                   split="fit" if c["name"].startswith("isi") else "test",
                                   ms=times.tolist()))
    (out/f"arrivals_{dt}.json").write_text(json.dumps(events,indent=2,allow_nan=False)+"\n")
    audit=dict(grid_ms=dt,protocols_verified=len(cases),onsets_ms=starts,
               control_discrepancy_ms=differences,causal_event_prediction=all(p["causal"] for p in pairs))
    (out/f"checks_{dt}.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(dt,"OK",differences)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--dt",nargs="+",type=float,default=[.025,.0125])
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    for dt in args.dt: check(args.output,dt)
