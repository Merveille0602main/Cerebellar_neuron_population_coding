"""Whole-layer structural paths. Distinct partner sequences, no gain assumptions."""
from pathlib import Path
import json
import numpy as np
from circuit_audit import Graph, DATA, GR, GO, AA, PF, FF, INH, GAP, REC, MF_GO, MF_GR, AX, isolation


def closure(mat):
    a=mat.astype(bool,copy=True)
    for i in range(len(a)):
        a |= a[:,i:i+1] & a[i:i+1,:]
    return a


def layer(root):
    graph=Graph(root)
    go=graph.ids[GO]
    h=graph.matrix(INH).T>0
    f=(graph.matrix(AA)+graph.matrix(PF))>0
    ff=graph.matrix(MF_GO)>0
    direct=graph.matrix(MF_GR)>0
    # For each GrC, at least one parent MF also drives one of its GoCs.
    shared=np.zeros(len(h),dtype=bool)
    for mf,start in zip(direct,ff,strict=True):
        shared|=mf & h[:,start].any(1)
    raw=graph.matrix(REC+"_between_cells")>0
    gap=graph.matrix(GAP+"_between_cells")>0
    # Each directed GoC pair in via_gr is separated by a common GrC.
    via_gr=h.T.astype(np.int32)@f.astype(np.int32)>0
    bridge=closure(via_gr)
    side=closure(via_gr | raw | gap)
    reciprocal=h & f
    def recurrent_grc(reach):
        # A return walk may go directly back via one GoC (length two).
        reaches=reach | np.eye(len(go),dtype=bool)
        return int(np.sum(np.any((f.astype(np.int32) @ reaches.astype(np.int32)>0)&h,axis=1)))
    reachability=dict(isolation=isolation(graph,graph.ids[GR]),
                      same_mf_direct_and_ff_grc=int(shared.sum()),
                      reciprocal_grc=int(reciprocal.any(1).sum()),reciprocal_pairs=int(reciprocal.sum()),
                      any_alternating_return_grc=recurrent_grc(bridge),
                      any_return_including_goc_side_routes_grc=recurrent_grc(side),
                      mutually_reachable_goc_pairs=int(np.triu(side & side.T,k=1).sum()),
                      possible_goc_pairs=len(go)*(len(go)-1)//2)
    side_position=graph.xyz[GO][:,[0,2]]
    edge=np.minimum(side_position,[300,200]-side_position).min(1)<30.
    groups={"outer_30um":edge,"interior":~edge,"all":np.ones(len(go),bool)}
    report={}
    for group,use in groups.items():
        row={"n":int(use.sum())}
        for key in (FF,MF_GO,AA,PF,AX,REC+"_between_cells",GAP+"_between_cells",INH):
            values=graph.degree[key,int(key!=INH),"partners"][use]
            row[key]=dict(mean=float(values.mean()),zero=int((values==0).sum()),
                          min=int(values.min()),max=int(values.max()))
        report[group]=row
    return dict(grc=len(h),goc=len(go),grc_per_goc=len(h)/len(go),
                reachability=reachability,goc_degrees=report)


if __name__=="__main__":
    result=dict(scope="Partner reachability, not propagation. GrC return walks may revisit IDs. "
                      "GoC inputs except golgi_to_granule (outputs). Ignore self-pairs for lateral edges. "
                      "Outer 30 um from any x or z face of BSB slab, exploratory split only.")
    for name in ("full-v2","feedback-v1"):
        s=result[name]=layer(DATA/name/"spec")
        print(name,s["reachability"])
    Path(__file__).with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
