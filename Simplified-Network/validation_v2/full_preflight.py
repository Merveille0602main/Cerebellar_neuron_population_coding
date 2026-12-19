"""Compare the full granular-layer export with the original BSB file before GPU runs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from trial import SIM, GRC, GOC, GL, MF, FF, AA, PF, INH, GG, MUTES, load_design, schedule
from cerebellar_reproduction.reference import PUBLISHED_MD5, verify_published_reference
from cerebellar_reproduction.bsb_legacy import read_published_network
from cerebellar_reproduction.validation import validate_export

HERE=Path(__file__).resolve().parent
FULL=SIM/"data/full-v2/spec"
SUB=SIM/"data/feedback-v1/spec"
EXC,RELAY,GAP="glomerulus_to_granule","mossy_to_glomerulus","gap_goc"


def require(ok,label):
    if not ok:
        raise ValueError(label)


def spec_hash(spec):
    h=sha256()
    for f in [SIM/"data/morphologies.hdf5",spec/"manifest.json",*sorted(spec.glob("*/*.npz"))]:
        h.update(f.name.encode())
        h.update(sha256(f.read_bytes()).digest())
    return h.hexdigest()


def preflight(path):
    verify_published_reference(path)
    src=read_published_network(path)
    validate_export(FULL)
    manifest,ids,core=load_design(FULL,SUB)
    sizes={k:len(p.source_ids) for k,p in src.populations.items()}
    for k in ids:
        pop=src.populations[k]
        with np.load(FULL/f"populations/{k}.npz") as saved:
            np.testing.assert_array_equal(saved["source_ids"],pop.source_ids)
            if pop.positions is not None:
                np.testing.assert_array_equal(saved["positions_um"],pop.positions)
    pairs,counts={},{}
    for k in (RELAY,EXC,FF,AA,PF,INH,GG,GAP):
        route=src.connectivity[k]
        with np.load(FULL/f"connectivity/{k}.npz") as saved:
            for field in ("cell_pairs","compartment_pairs","morphology_pairs"):
                raw=getattr(route,field)
                if raw is not None:
                    np.testing.assert_array_equal(saved[field],raw)
        pairs[k]=route.cell_pairs
        counts[k]=len(route.cell_pairs)
        require(counts[k]==manifest["connectivity"][k]["n_contact"],k)
    np.testing.assert_array_equal(np.sort(pairs[RELAY][:,1]),ids[GL])
    parent={g:m for m,g in pairs[RELAY]}
    np.testing.assert_array_equal(np.sort(pairs[EXC][:,1]),np.repeat(ids[GRC],4))
    require(len({(parent[g],i) for g,i in pairs[EXC]})==4*len(ids[GRC]),"MF fan-in")
    glomeruli={}
    for (g,i),(_,tip) in zip(pairs[EXC],src.connectivity[EXC].compartment_pairs,strict=True):
        glomeruli[i,tip]=g
    traced={(go,glomeruli[gr,tip+1]) for (go,gr),(_,tip) in
            zip(pairs[INH],src.connectivity[INH].compartment_pairs,strict=True)}
    scaffold=set(map(tuple,src.connectivity["golgi_to_glomerulus"].cell_pairs))
    require(traced==scaffold,"Mismatch between GoC scaffold and inhibitory claw contacts")
    gap=Counter(((int(a),int(x)),(int(b),int(y))) for (a,b),(x,y) in
                zip(pairs[GAP],src.connectivity[GAP].compartment_pairs,strict=True))
    require(all(a!=b and n==gap[b,a] for (a,b),n in gap.items()),"Asymmetric electrical contact")
    mapping=json.loads((HERE/"mapping.json").read_text())
    require(mapping["h5_sha256"]==sha256((SIM/"data/morphologies.hdf5").read_bytes()).hexdigest(),"morphology")
    motif=json.loads((HERE/"motif.json").read_text())
    expected=[]
    receivers=0
    for k in (EXC,FF,AA,PF,INH,GG):
        placement=mapping["folded"]["placement"][k]
        require(placement["native_target_cv_verified"] and placement.get("native_midpoint_detector_verified",True),k)
        expected.extend(k+"_"+r for r in placement["receptors"])
        receivers+=counts[k]*len(placement["receptors"])
    require(len(expected)==9 and receivers==623575,"chemical rows")
    for cond in ("intact","neither"):
        g=motif[cond]["peaks_nS"]
        require(set(expected)==set(g) and all((g[k]==0 if k.rsplit("_",1)[0] in MUTES[cond] else g[k]>0)
            for k in expected),"archived receptor smoke test")
        require(all(motif[cond]["events"][k]>0 for k in (AA,PF,INH,GG)),"archived axonal smoke test")
    old=HERE/"cloud/results/paired-2003123/intact"
    design=json.loads((old/"summary.json").read_text())
    require(design["readout"]=={k:a.tolist() for k,a in core.items()},"readout mismatch")
    mf={str(k):v.tolist() for k,v in schedule(ids[MF],"dispersed",318,.05,18).items()}
    require(mf==json.loads((old/"mf_ticks.json").read_text()),"unmatched drive")
    return dict(bsb_md5=PUBLISHED_MD5,original_populations=sizes,matched_populations={k:len(a) for k,a in ids.items()},
                route_rows=counts,scaffold_pairs_verified=len(traced),chemical_receivers=receivers,
                directed_gaps=counts[GAP],physical_gaps=counts[GAP]//2,
                intercellular_gaps=int(np.sum(pairs[GAP][:,0]!=pairs[GAP][:,1]))//2,
                grc_per_goc=sizes[GRC]/sizes[GOC],unmodeled_routes=sorted(set(src.connectivity)-set(counts)),
                grc_no_goc_input=len(np.setdiff1d(ids[GRC],pairs[INH][:,1])),
                grc_no_output_to_goc=len(np.setdiff1d(ids[GRC],np.r_[pairs[AA][:,0],pairs[PF][:,0]])),
                sha256=spec_hash(FULL),same_drive_and_core_as_job=2003123,
                functional_evidence="Rechecked archived full-v2 chemical pilot and native placement checks. "
                "Static verification covers all selected contacts. A GPU trial is required for full dynamics.",
                resource_conservation=json.loads((HERE/"synapse_assay.json").read_text())["resource_conservation_verdict"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    report=preflight(parser.parse_args().source)
    Path(__file__).with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)
