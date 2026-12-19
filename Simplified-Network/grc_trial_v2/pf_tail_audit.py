"""Trace PF contact reach, not electrical independence. No model edits.

From a machine with h5py and NumPy:
python -B pf_tail_audit.py /path/to/BSB/balanced.hdf5
The current graph is authenticated against the finished calibrated_v1 run.
The complete published file supplies the projections omitted from that run.
"""
from pathlib import Path
from hashlib import sha256, md5
import argparse
import csv
import json

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
SIM=HERE.parent
SPEC=SIM/'data/full-v2/spec'
RUN=SIM/'runs/paired-verification-1218/calibrated-v1-1218a/control'
MORPH=SIM/'data/morphologies.hdf5'
PF='parallel_fiber_to_golgi'
AA='ascending_axon_to_golgi'


def ring_coordinates(h5):
    # Same global segment numbering as morphology_mapping._load_bsb_branches
    branches=h5['morphologies/GranuleCell/branches']
    coords=[]
    for ordinal in sorted(map(int,branches)):
        z=branches[str(ordinal)]['z'][:].astype(float)
        coords.extend(((z[1:]+z[:-1])/2).tolist())
    z=np.asarray(coords)
    assert len(z)==149
    arms=np.arange(10,1000,20)
    np.testing.assert_array_equal(z[13:63],-arms)
    np.testing.assert_array_equal(z[63:113],arms)
    return z


def checked_ids(arr,ids):
    indices=np.searchsorted(ids,arr)
    np.testing.assert_array_equal(ids[indices],arr)
    return indices


def summarize_tail(array):
    # Column 0 represents the proximal 20 um on either arm.
    length=array.shape[1]
    end=np.max(array*np.arange(1,length+1),axis=1)
    tail=length-end
    hist=np.bincount(end,minlength=length+1)
    direct=int(array.sum())
    interior=int(end.sum())-direct
    assert int(tail.sum())+direct+interior==array.size
    return end,dict(total=int(array.size),direct=direct,noncontact_inside=interior,
        distal_no_contact=int(tail.sum()),all_cells_common_tail=int((length-end.max())*len(end)),
        mean_tail=float(tail.mean()),median_tail=float(np.median(tail)),
        mean_tail_if_connected=float(tail[end>0].mean()),farthest_segment_1_based=int(end.max()),
        farthest_centre_um=int(20*end.max()-10),cells_by_farthest_segment_0_if_none=hist.tolist())


def main(source):
    m=json.loads((SPEC/'manifest.json').read_text(encoding='utf8'))
    r=json.loads((RUN/'summary.json').read_text(encoding='utf8'))
    assert r['phase']=='complete' and r['arm']=='control' and r['model']['n_cv']['granule_cell']==64
    h=sha256()
    for file in [MORPH,SPEC/'manifest.json',*sorted(SPEC.glob('*/*.npz'))]:
        h.update(file.name.encode())
        h.update(sha256(file.read_bytes()).digest())
    assert h.hexdigest()==r['hashes']['spec']
    published=md5(source.read_bytes()).hexdigest()
    assert published==m['source_md5']
    assert {k for k,x in m['connectivity'].items() if x['pre_population']=='granule_cell'}=={PF,AA}
    ids=np.sort(np.load(SPEC/'populations/granule_cell.npz')['source_ids'])
    np.testing.assert_array_equal(ids,np.load(RUN/'members.npz')['granule_cell'])
    n=len(ids)
    assert n==28615
    with h5py.File(MORPH,'r') as shape:
        z=ring_coordinates(shape)
    with h5py.File(source,'r') as full:
        np.testing.assert_array_equal(z,ring_coordinates(full))
        con=full['cells/connections']
        site=full['cells/connection_compartments']
        for key in (PF,AA):
            with np.load(SPEC/'connectivity'/(key+'.npz')) as local:
                np.testing.assert_array_equal(local['cell_pairs'],con[key][:])
                np.testing.assert_array_equal(local['compartment_pairs'],site[key][:])
                assert len(local['cell_pairs'])==r['model']['contacts'][key]
        aa=np.bincount(checked_ids(con[AA][:,0],ids),minlength=n)
        projections=sorted(k for k in con if k.startswith('parallel_fiber_to_'))
        assert set(projections)=={'parallel_fiber_to_'+s for s in ('golgi','basket','purkinje','stellate')}
        routes={}
        positions={}
        curves={'centre_um':np.arange(10,1000,20)}
        for key in projections:
            cell=checked_ids(con[key][:,0],ids)
            sg=site[key][:,0].astype(int)
            assert np.all((sg>=13)&(sg<113))
            dist=z[sg]
            j=(abs(dist)//20).astype(int)
            hit=np.zeros((n,2,50),bool)
            hit[cell,(dist>0).astype(int),j]=True
            positions[key]=hit
            curves[key]=np.bincount(j,minlength=50)
            routes[key]=dict(contacts=len(cell),source_cells=int(hit.any((1,2)).sum()),
                first_centre_um=int(min(abs(dist))),last_centre_um=int(max(abs(dist))),
                negative_extent_um=int(-min(dist)),positive_extent_um=int(max(dist)),
                contacts_beyond_segment_13=int((j>=13).sum()),
                distinct_anatomical_source_segments=int(len(np.unique(sg))),
                distinct_folded_source_positions=int(hit.any((0,1)).sum()))
            if key==PF:
                counts=np.bincount(cell,minlength=n)
    go=positions[PF]
    total=np.logical_or.reduce(list(positions.values()))
    folded=go.any(1)
    end,stats=summarize_tail(folded)
    orig_end,orig_stats=summarize_tail(total.any(1))
    arms=[summarize_tail(go[:,i]) for i in range(2)]
    neither=(end==0)&(aa==0)
    assert int(neither.sum())==json.loads((SIM/'validation_v2/full_preflight.json').read_text())['grc_no_output_to_goc']
    assert np.all(orig_end>=end)
    net_cv=sum(r['model']['n_cv'][k]*r['model']['neurons'][k] for k in r['model']['n_cv'])
    report=dict(scope='Finite BSB tissue only. PF sites are presynaptic. No absence of axial coupling inferred.',
        published_md5=published,calibrated_spec_sha256=h.hexdigest(),control_job=r['job'],
        GrC=n,network_cv=int(net_cv),complete_BSB_PF_routes=routes,
        published_any_target_folded_for_comparison=orig_stats,
        extra_tail_due_to_target_removal=int((orig_end-end).sum()),
        current_folded=stats,current_separate_arms_if_unfolded=[a[1] for a in arms],
        connectivity_classes=dict(only_AA=int(((end==0)&(aa>0)).sum()),
            only_PF=int(((end>0)&(aa==0)).sum()),both=int(((end>0)&(aa>0)).sum()),
            neither=int(neither.sum())),
        PF_CVs_on_GrCs_without_any_path_to_GoC=int(neither.sum()*50),
        distal_CVs_on_GrCs_with_path_to_GoC=int((50-end[~neither]).sum()),
        counts_note='Without a PF target the whole PF counts as distal. The separate-arm columns are not extra computed CVs. No claim about runtime or GrC readout equivalence.')
    prefix=OUT/'pf_tail'
    prefix.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (OUT/'pf_tail_by_cell.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['GrC_ID','PF_to_GoC_contacts','AA_to_GoC_contacts','negative_last_1based_or0',
            'positive_last_1based_or0','last_folded_1based_or0','farthest_GoC_um_or0',
            'tail_CVs','direct_CVs','interior_without_contact','original_last_any_target_1based_or0',
            'no_GoC_output'])
        touched=folded.sum(1)
        w.writerows(zip(ids,counts,aa,arms[0][0],arms[1][0],end,np.maximum(0,end*20-10),
                        50-end,touched,end-touched,orig_end,neither.astype(int),strict=True))
    with (OUT/'pf_tail_by_distance.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow([*curves.keys(),'GrC_with_farthest_GoC_here','GrC_with_farthest_any_target_here'])
        w.writerows(zip(*curves.values(),np.bincount(end,minlength=51)[1:],
                        np.bincount(orig_end,minlength=51)[1:],strict=True))
    print(stats,orig_stats,report['connectivity_classes'],routes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    main(parser.parse_args().source)
