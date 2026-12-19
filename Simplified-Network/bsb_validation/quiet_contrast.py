"""One-factor test of the effective maximal GoC-GoC GABA.0 conductance.

The reference program and the input-free target are exactly the same as for
quiet_extension.py. This alternate setting is the one written in the DBBS
template. No parameter is fitted to the observed spikes.
"""
from pathlib import Path
import argparse,hashlib,json
import go_recurrent as circuit
from quiet_extension import run,write_result

HIGH=3200.
NATIVE=918.807


def contrast(root,target,out):
    normal=circuit.inhibition
    seen=[]
    keep_cells=[]
    def explicit(cells,chem):
        syn=normal(cells,chem)
        rows=[r for r,n in syn]
        if len(rows)!=49182 or sum(r.gmax_factor for r in rows)!=181476:raise ValueError('Contacts')
        if any(r.gmaxA1!=NATIVE for r in rows):raise ValueError('Unexpected native conductance')
        for s in rows:s.gmaxA1=HIGH
        if any(r.gmaxA1!=HIGH for r in rows):raise ValueError('Binding failure')
        seen.extend(rows)
        keep_cells.extend(cells)
        return syn
    if out.name!='long_gmax_3200':raise ValueError('Use an independent output name')
    try:
        circuit.inhibition=explicit
        temp=out.with_name(out.name+'_stage')
        run(root,target,temp)
        if len(seen)!=49182 or any(r.gmaxA1!=HIGH for r in seen):raise ValueError('Conductance changed')
        info=json.loads(temp.with_suffix('.json').read_text())
        info.update(gmaxA1_pS=HIGH,native_pS=NATIVE,changed_property='GABA.0.gmaxA1',
                    tested_rows=len(seen),counterfactual=True)
        source=Path(__file__)
        info['sha256'][source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
        temp.with_suffix('.npz').replace(out.with_suffix('.npz'))
        write_result(out.with_suffix('.json'),info)
    finally:
        circuit.inhibition=normal


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    contrast(a.root,a.target,a.out)
