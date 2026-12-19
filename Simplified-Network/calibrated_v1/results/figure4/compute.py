"""Recalculate Fig. 4 from previously downloaded BSB extracts and local calibrated events.
Run python -B draw.py. Only NumPy and matplotlib are required. No simulation or downloads.

Reference: De Schepper et al., Commun Biol 5, 1240 (2022) doi:10.1038/s42003-022-04213-y.
Algorithms follow plots/rev1.py in Helveg/deschepper-etal-2022-source at
897eb74e942ce64a90b67090cae0da7e467978f8. The four source blob hashes are checked below.
The main analysis indexes cells by ID and uses the real no-gap recording in C.
The companion panels evaluate the public script's enumeration and no-cache behavior.
"""
import csv
import heapq
import json
import hashlib
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PAIRED = OUT.parent / "paired"
AUTH = ROOT / "runs/bsb_reference"
CAL = ROOT / "runs/paired-verification-1218/calibrated-v1-1218a"
AUDIT = ROOT / "bsb_validation/results/archive"
SPEC = ROOT / "data/full-v2/spec"
SEED = 706
METHODS = {
    "goc_sync_dist": "99b0f444feeec0ab43b4367aaa41b40f4ad983c3",
    "goc_sync_hist": "9d9e61d8e9f9338e2e3bf414096c4705134ac5d4",
    "goc_nsync": "f63239d404ec24cf6a0e690a3e40ff7bbef7012e",
    "goc_nspos": "77f52ac7103031f64d6124fb62d797425ff10ba9"}
SETS = ["figure4_archive", "bsb_rest", "calibrated_rest"]
WIDTHS = np.arange(0.,5.5,.5)
AXIS = np.linspace(-300,300,50)
IDS = np.arange(70)
LEX = np.array(sorted(IDS,key=str))
FILE_INFO = {}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph():
    for source, expected in METHODS.items():
        s=(AUTH/f"plots/{source}.py").read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha1(b"blob "+str(len(s)).encode()+b"\0"+s).hexdigest()==expected
    with np.load(SPEC/"populations/golgi_cell.npz") as z:
        np.testing.assert_array_equal(z["source_ids"],IDS)
        xyz=z["positions_um"].astype(float)
    with np.load(SPEC/"connectivity/gap_goc.npz") as z:
        a,b=z["cell_pairs"].astype(int).T
    n=np.zeros((70,70),int)
    np.add.at(n,(a,b),1)
    assert len(a)==2082 and np.array_equal(n,n.T)
    diff=xyz[None,:,:]-xyz[:,None,:]
    dist=np.linalg.norm(diff,axis=-1)
    near=(dist<100)&(~np.eye(70,dtype=bool))
    direct=near & (n>0)
    indirect=near & (n==0)
    assert (near.sum(),direct.sum(),indirect.sum())==(1226,384,842)
    # Each directed edge has length equal to 1 / contact count.
    # Reproduce weighted single-source Dijkstra addition order. Roundoff
    # at an open window boundary would otherwise move individual pairs.
    cost=np.full(n.shape,np.inf)
    for i in IDS:
        cost[i,i]=0.
        todo=[(0.,i)]
        while todo:
            weight,j=heapq.heappop(todo)
            if weight>cost[i,j]:continue
            for k in np.flatnonzero(n[j]):
                alt=weight+1./n[j,k]
                if alt<cost[i,k]:
                    cost[i,k]=alt
                    heapq.heappush(todo,(alt,k))
    with np.load(AUDIT/"fig4_increased.npz") as check:
        np.testing.assert_array_equal(cost,check["observed_electrotonic"])
        np.testing.assert_array_equal(direct,check["observed_direct"])
        np.testing.assert_array_equal(near,check["observed_near"])
    assert np.all(np.isfinite(cost))
    return diff[:,:,[0,2]],near,direct,indirect,cost


def series(ms, ix, paper):
    keep=(((ms>5500)&(ms<6000))|(ms>6500)) if paper else ((ms>4000)&(ms<8000))
    t=ms[keep] if paper else ms[keep]-4000.
    assert len(ms)==len(ix) and len(t)>0 and t.max()<=8000
    return [np.sort(t[ix[keep]==i]) for i in IDS]


def archive(name, paper):
    fp=AUTH/"events"/(name+".npz")
    m=read_json(fp.with_suffix(".json"))
    assert m["output_sha256"]==sha(fp)
    if not m["whole_hash_verified"]:
        assert name=="results_gapx2.5_go"
        v=read_json(AUDIT/"gap_range_check.json")
        assert v["all_consumed_ranges_equal"] and v["source_events_sha256"]==m["output_sha256"]
    cfg=next(iter(m["config"]["simulations"].values()))
    bg=cfg["devices"]["background"]["parameters"]
    assert cfg["duration"]==8000 and bg["interval"]==250 and bg["start"]==(5500 if paper else 4000)
    with np.load(fp) as z:
        np.testing.assert_array_equal(z["golgi_cell_ids"],IDS)
        t=series(z["golgi_cell_ms"],z["golgi_cell_index"],paper)
    FILE_INFO[name]=dict(file=m["file"],zenodo=m["zenodo"],extract_sha256=m["output_sha256"],
                         full_archive_verified=m["whole_hash_verified"],retained_spikes=sum(map(len,t)),
                         targets=cfg["devices"]["mossy_fiber_sensory_burst"]["targets"])
    return t


def calibrated(arm):
    folder=CAL/arm
    meta=read_json(folder/"summary.json")
    info=read_json(PAIRED/f"rest_calibrated_{arm}.json")
    assert meta["sessions"]["rest"]["complete"] and meta["sessions"]["rest"]["seed"]==318
    assert not meta["sessions"]["rest"]["stimulated"] and meta["dt_ms"]==.025
    assert meta["arm"]==arm and meta["model"]["muted"]==[]
    gap=meta["model"]["gap"]
    if arm=="control":
        assert gap["conductance_nS_per_contact"]==1 and gap["physical_contacts"]==1041
    else:
        assert not gap
    with np.load(folder/"members.npz") as z: np.testing.assert_array_equal(z["golgi_cell"],IDS)
    h=sha(folder/"rest/input.json")
    assert h==info["input_sha256"]
    ts,ix=[],[]
    for at in range(4000,8000,100):
        with np.load(folder/"rest"/f"block_{at:05d}.npz") as d:
            assert int(d["a"])==at and int(d["b"])==at+100 and int(d["every"])==1
            use=(d["go_mask"]&2)>0
            ts.append(d["go_at"][use].astype(float)/40.)
            ix.append(d["go_ix"][use])
    t=series(np.concatenate(ts),np.concatenate(ix),False)
    assert sum(map(len,t))==info["rate"]["golgi_cell"]["total"]
    FILE_INFO["calibrated_"+arm]=dict(input_sha256=h,retained_spikes=sum(map(len,t)),seed=318,
                                        gap_nS=1 if gap else 0)
    return t


def overlap(trains,width,step,span):
    """Vectorized sum of the per-bin minimum counts, as in goc_sync_dist/hist."""
    offsets=np.arange(0,2*span,step)
    lens=np.array(list(map(len,trains)))
    rows=np.flatnonzero(lens)
    first=(np.cumsum(lens)-lens)[rows]
    spikes=np.concatenate(trains)
    maxbin=int((spikes.max()+2*span)/width)+4
    fixed=np.array([np.bincount(((s+span)/width).astype(int),minlength=maxbin)
                    for s in trains],dtype=np.int16)
    counts=np.zeros((70,70,len(offsets)),np.int16)
    for start in range(0,len(offsets),80):
        block=offsets[start:start+80]
        bins=((spikes[None,:]+block[:,None])/width).astype(np.int32)
        change=np.ones_like(bins,bool)
        change[:,1:]=bins[:,1:]!=bins[:,:-1]
        change[:,first]=True
        k=np.arange(len(spikes),dtype=np.int32)
        rank=k-np.maximum.accumulate(np.where(change,k,0),axis=1)
        for j in IDS:
            counts[rows,j,start:start+len(block)]=np.add.reduceat(
                fixed[j,bins]>rank,first,axis=1,dtype=np.int16).T
    # Cross-check selected entries with the literal operation in the released code.
    for i,j in [(0,11),(12,24),(39,56),(65,16)]:
        for k in (0,len(offsets)//2,len(offsets)-1):
            a=np.bincount(((trains[i]+offsets[k])/width).astype(int),minlength=maxbin)
            assert counts[i,j,k]==np.minimum(a,fixed[j]).sum()
    return offsets-span,counts


def zscore(c):
    sd=c.std(axis=-1,keepdims=True)
    return np.divide(c-c.mean(axis=-1,keepdims=True),sd,
                     out=np.full(c.shape,np.nan),where=sd>0)


def correlations(trains,near,direct,indirect,cache):
    lag,c=overlap(trains,5.,.5,100.)
    zmax=zscore(c)[:,:,(lag>=-2.5)&(lag<2.5)].max(axis=-1)
    lag,c=overlap(trains,.5,.1,5.)
    z=zscore(c)
    out={"peak":zmax,"lag":lag}
    with np.load(cache) as saved:
        np.testing.assert_allclose(zmax,saved["observed_znear"],rtol=1e-10,atol=1e-11,equal_nan=True)
        for name,mask in (("direct",direct),("indirect",indirect),("all_near",near)):
            sub=z[mask]
            out[name]=np.nanmean(sub,axis=0)
            out["n_"+name]=int(np.isfinite(sub[:,0]).sum())
            np.testing.assert_allclose(out[name],saved["observed_cc_"+name],atol=1e-11)
    return out


def random_peaks(trains, duration):
    """A draws independent controls per ordered pair, preserving each spike count."""
    rng=np.random.RandomState(SEED)
    lengths=np.array(list(map(len,trains)))
    result=np.full((70,70),np.nan)
    shift=np.arange(0.,200.,.5)[:,None]
    nb=int(duration/5.)+42
    for i in IDS:
        for j in IDS:
            a=np.sort(rng.random_sample(lengths[i])*duration)
            b=rng.random_sample(lengths[j])*duration
            if not (len(a) and len(b)) or i==j: continue
            hist=np.bincount(((b+100.)/5.).astype(int),minlength=nb)
            idx=((a+shift)/5.).astype(np.int32)
            rank=np.arange(len(a))
            reset=np.ones_like(idx,bool)
            reset[:,1:]=idx[:,1:]!=idx[:,:-1]
            order=rank-np.maximum.accumulate(np.where(reset,rank,0),axis=1)
            c=(hist[idx]>order).sum(axis=1)
            if c.std()>0:
                result[i,j]=(c[195:205].max()-c.mean())/c.std()
    return result


def trend(cost,values):
    x=np.linspace(cost[cost>0].min(),cost.max(),100)
    vals=[values[(cost>0)&(cost>=p-.2)&(cost<p+.2)&np.isfinite(values)] for p in x]
    return x,np.array([np.mean(v) for v in vals]),np.array([len(v) for v in vals])


def coincidence(trains):
    lens=np.array(list(map(len,trains)))
    hits=np.zeros((70,70,len(WIDTHS)),dtype=int)
    for i,a in enumerate(trains):
        if not len(a):continue
        for j,b in enumerate(trains):
            if not len(b):continue
            # Blockwise minimum distance to a spike of the target cell.
            h=np.abs(a[:,None]-b[None,:]).min(axis=1)
            hits[i,j,:]=(h[:,None]<=WIDTHS).sum(axis=0)
    return hits,lens


def window_summary(pair, mask):
    hits,lengths=pair
    den=lengths[:,None]*np.ones_like(mask,int)
    sel=mask&(den>0)
    numer=hits[sel]
    div=den[sel,None]
    count=len(div)
    values=numer.sum(axis=0)/div.sum()*100.
    # Released code uses the unweighted SD of pair fractions to draw error bars.
    sem=(numer/div).std(axis=0)/np.sqrt(count)*100.
    return dict(percent=values,sem=sem,n=count,hits=numer.sum(axis=0),n_source=int(div.sum()))


def spatial(diff,pair,cache=None):
    """SciPy gaussian_kde equivalent, weighted by the per-pair coincidence fraction."""
    num,lens=pair
    use=(~np.eye(70,dtype=bool))&(lens[:,None]>0)
    pts=diff[use]
    fractions=np.divide(num[:,:,-1],lens[:,None],out=np.zeros((70,70)),where=lens[:,None]>0)
    w=fractions[use]
    assert (w>=0).all() and (w<=1).all()
    w=w/w.sum()
    centered=pts-np.sum(pts*w[:,None],axis=0)
    cov=(centered.T*w)@centered/(1.-w@w)
    # d=2. Scott's factor squared equals neff ** (-1/3).
    kernel=cov*(w@w)**(1./3.)
    inv=np.linalg.inv(kernel)
    norm=1./(2*np.pi*np.sqrt(np.linalg.det(kernel)))
    def value(target):
        ans=[]
        for block in np.array_split(target,max(1,int(np.ceil(len(target)/150)))):
            u=block[:,None,0]-pts[None,:,0]
            v=block[:,None,1]-pts[None,:,1]
            dist=inv[0,0]*u*u+2*inv[0,1]*u*v+inv[1,1]*v*v
            ans.append(np.sum(np.exp(-.5*dist)*w,axis=1)*norm)
        return np.concatenate(ans)
    if cache:
        with np.load(cache) as z:
            check=np.column_stack((z["observed_kde_x"].ravel(),z["observed_kde_z"].ravel()))[::47]
            np.testing.assert_allclose(value(check),z["observed_density"].ravel()[::47],rtol=1.e-10,atol=1.e-14)
    grid=np.stack(np.meshgrid(AXIS,AXIS),axis=-1)
    return value(grid.reshape(-1,2)).reshape(50,50)*1.e6

def save_table(name,headers,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(headers)
        writer.writerows(rows)


def calculate():
    diff,near,direct,indirect,cost=graph()
    paper=[archive(name,True) for name in ("results_gapx2.5_go","results_gap_knockout_go","golgi_spike_example_go")]
    bsb=[archive(name,False) for name in ("oscillations_4Hz","oscillations_4Hz_noGap")]
    cal=[calibrated(arm) for arm in ("control","no_gap")]
    assert FILE_INFO["calibrated_control"]["input_sha256"]==FILE_INFO["calibrated_no_gap"]["input_sha256"]
    panels=[]; arows=[]; brows=[]; crows=[]; drows=[]; overview={}
    for col,(source,trains) in enumerate(zip(SETS,(paper,bsb,cal))):
        print("Processing",source,flush=True)
        on,off=trains[:2]
        dur=2000 if col==0 else 4000
        ctl=trains[2] if col==0 else on
        if col==0:
            paths=[AUDIT/("fig4_"+name+".npz") for name in ("increased","disabled")]
        else:
            paths=[PAIRED/f"rest_{source.split('_')[0]}_{arm}.npz" for arm in ("control","no_gap")]
        corr=[correlations(t,near,direct,indirect,p) for t,p in zip((on,off),paths)]
        a=[trend(cost,z) for z in (corr[0]["peak"],corr[1]["peak"],random_peaks(on,dur))]
        for k in (0,1):
            with np.load(paths[k]) as saved:
                np.testing.assert_allclose(a[k][1],saved["observed_znear_trend"],atol=1e-11)
        for name,(x,y,n) in zip(("coupled","no_gap","uniform"),a):
            arows.extend((source,name,f,m,k) for f,m,k in zip(x,y,n))
        b=[corr[i][key] for i,key in ((0,"direct"),(0,"indirect"),(1,"all_near"))]
        nb=[corr[i]["n_"+key] for i,key in ((0,"direct"),(0,"indirect"),(1,"all_near"))]
        actual=corr[0]["lag"]
        displayed=np.linspace(-5,5,100)
        for name,v,n in zip(("direct","indirect","no_gap"),b,nb):
            brows.extend((source,name,s,t,m,n) for s,t,m in zip(actual,displayed,v))
        peaks=[]
        for lo,hi in ((-2.5,-.4),(.4,2.5)):
            sel=np.flatnonzero((actual>=lo)&(actual<=hi))
            peak=sel[np.argmax(b[0][sel])]
            peaks.append([round(float(actual[peak]),2),float(b[0][peak])])
        co=coincidence(ctl)
        ko=coincidence(off)
        rng=np.random.default_rng(SEED)
        null=coincidence([rng.random(len(t))*dur for t in ctl])
        c=[window_summary(p,near) for p in (co,ko,null)]
        for k,(mode,w) in enumerate(zip(("control","no_gap","uniform"),c)):
            crows.extend((source,mode,h,p,se,w["n"],hits,w["n_source"])
                         for h,p,se,hits in zip(WIDTHS,w["percent"],w["sem"],w["hits"]))
            if col and k<2:
                with np.load(paths[k]) as saved:
                    np.testing.assert_allclose(w["percent"],saved["observed_weighted"]*100.,atol=1.e-10)
        pair=coincidence(on) if col==0 else co
        d=spatial(diff,pair,paths[0])
        drows.extend((source,x,z,d[r,q]) for r,z in enumerate(AXIS) for q,x in enumerate(AXIS))
        panels.append((a,b,c,d))
        overview[source]={"time_ms":dur,"n_direct_indirect_off":nb,"b_direct_side_maxima_ms_z":peaks,
            "c_percent_at_5ms":[float(w["percent"][-1]) for w in c],"c_valid_pairs":[w["n"] for w in c],
            "d_max_per_mm2":float(d.max()),"a_first_last":[[float(v[1][0]),float(v[1][-1])] for v in a]}
        print(overview[source],flush=True)

    def permuted(t):return [t[i] for i in LEX]
    # Script-parity sensitivity. Only the last panel uses these deliberately
    # misindexed values. They are never presented as physiological knockout data.
    lexical=coincidence(permuted(paper[2]))
    lexko=coincidence(permuted(paper[1]))
    lexhigh=coincidence(permuted(paper[0]))
    rng=np.random.default_rng(SEED)
    lexrandom=coincidence([rng.random(len(t))*2000 for t in permuted(paper[2])])
    variants=[window_summary(lexical,near),window_summary(lexko,near),
              window_summary(lexical,near|np.eye(70,dtype=bool)),window_summary(lexrandom,near)]
    with np.load(AUDIT/"sync_estimator_audit.npz") as z:
        for a,k in zip([*variants[:3],*panels[0][2][:2]],["standard_lexical","disabled_lexical",
                "standard_lexical_script_KO","standard_by_cell_id","disabled_by_cell_id"]):
            np.testing.assert_allclose(a["percent"],z[k]*100.,atol=1e-10)
    lexmap=spatial(diff,lexhigh)
    cr=[]
    for name,w in zip(("lex_standard","lex_real_off","lex_standard_with_self_script_KO","lex_random"),variants):
        cr.extend((name,h,p,se,w["n"],hits,w["n_source"]) for h,p,se,hits in
                  zip(WIDTHS,w["percent"],w["sem"],w["hits"]))
    save_table("audit_c",["variant","halfwidth_ms","percent","sem_pp","active_ordered_pairs","hits","opportunities"],cr)
    save_table("audit_d",["x_um","z_um","lex_density_per_mm2"],
               ((x,z,lexmap[r,q]) for r,z in enumerate(AXIS) for q,x in enumerate(AXIS)))
    save_table("a_distance",["dataset","group","electrotonic_distance","mean_zmax","valid_pairs"],arows)
    save_table("b_lag",["dataset","group","actual_lag_ms","paper_axis_ms","mean_z","valid_pairs"],brows)
    save_table("c_coincidence",["dataset","group","halfwidth_ms","percent","sem_pp","active_ordered_pairs","hits","opportunities"],crows)
    save_table("d_density",["dataset","x_um","z_um","density_per_mm2"],drows)
    overview["script_sensitivity"]={"lex_5ms_pct":[float(x["percent"][-1]) for x in variants],
                                    "lex_d_max_per_mm2":float(lexmap.max())}
    print(overview["script_sensitivity"],flush=True)
    metadata=dict(method="De Schepper et al. 2022, Fig. 4",doi="10.1038/s42003-022-04213-y",
        script_repository="https://github.com/Helveg/deschepper-etal-2022-source/tree/897eb74e942ce64a90b67090cae0da7e467978f8/plots",
        checked_source_blobs=METHODS,seed=SEED,files=FILE_INFO,results=overview)
    (OUT/"validation.json").write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8")
    return panels,variants,lexmap


if __name__=="__main__":
    calculate()
