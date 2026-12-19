"""Assign GrC cut sites and original edge indices for a future paired test.

This is a structural plan. No dynamics, load approximation or replay is run.
All IDs in output are original global IDs. An edge row is zero-based in the
named contact table, not a detector, receptor or runtime delivery ring index.
"""
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
SIM=HERE.parent
sys.path.insert(0,str(SIM/'bsb_validation'))
from protocol import BURST_IDS
SPEC=SIM/'data/full-v2/spec'
RUN=SIM/'runs/paired-verification-1218/calibrated-v1-1218a/control'
MORPH=SIM/'data/morphologies.hdf5'
PF='parallel_fiber_to_golgi'
AA='ascending_axon_to_golgi'


def write_table(name,header,cols):
    with (OUT/name).open('w',newline='',encoding='utf8') as h:
        w=csv.writer(h)
        w.writerow(header.split())
        w.writerows(zip(*cols,strict=True))


def edges(name):
    with np.load(SPEC/'connectivity'/(name+'.npz'),allow_pickle=False) as z:
        return z['cell_pairs'],z['compartment_pairs']


def main():
    digest=sha256()
    for f in [MORPH,SPEC/'manifest.json',*sorted(SPEC.glob('*/*.npz'))]:
        digest.update(f.name.encode())
        digest.update(sha256(f.read_bytes()).digest())
    summary=json.loads((RUN/'summary.json').read_text())
    assert digest.hexdigest()==summary['hashes']['spec']
    manifest=json.loads((SPEC/'manifest.json').read_text())
    assert {k for k,v in manifest['connectivity'].items() if v['pre_population']=='granule_cell'}=={AA,PF}
    with np.load(RUN/'members.npz') as f:
        ids=f['granule_cell']
    assert np.all(np.diff(ids)>0)
    n=len(ids)
    def index(a):
        i=np.searchsorted(ids,a)
        np.testing.assert_array_equal(ids[i],a)
        return i

    p,sites=edges(PF)
    a,_=edges(AA)
    segment=sites[:,0]
    assert np.all((13<=segment)&(segment<=112))
    side=(segment>=63).astype(int)
    position=(segment-13)%50+1
    arms=np.zeros((n,2),int)
    np.maximum.at(arms,(index(p[:,0]),side),position)
    last=arms.max(axis=1)
    pf=np.bincount(index(p[:,0]),minlength=n)
    aa=np.bincount(index(a[:,0]),minlength=n)
    no=(aa+pf)==0
    only_aa=(aa>0)&(pf==0)
    old=np.loadtxt(OUT/'pf_tail_by_cell.csv',skiprows=1,delimiter=',',dtype=int)
    np.testing.assert_array_equal(old[:,:6],np.column_stack([ids,pf,aa,arms,last]))
    g,c=edges('golgi_to_granule')
    m,d=edges('glomerulus_to_granule')
    gi=index(g[:,1])
    mi=index(m[:,1])
    inh=np.bincount(gi,minlength=n)
    assert np.all(np.bincount(mi,minlength=n)==4)
    label=np.select([no&(inh==0),no,only_aa],['independent','replay_GoC','AA_only'],default='PF_output')
    cut=np.where(no,-1,last)
    grouped=np.array([0,3,6,9,13])
    bucket=np.where(no,-1,grouped[grouped.searchsorted(last)])
    assert np.all(cut[index(p[:,0])]>=position)
    assert np.all(bucket>=cut) and not no[index(a[:,0])].any()
    write_table('pf_split_cells.csv',
        'GrC_ID class PF_out AA_out GoC_in last_negative last_positive exact_keep_PF grouped_keep_PF',
        [ids,label,pf,aa,inh,*arms.T,cut,bucket])

    with np.load(SPEC/'connectivity/mossy_to_glomerulus.npz') as f:
        links=f['cell_pairs']
        parent={gl:mf for mf,gl in links}
        assert len(parent)==len(links)
    burst=set(BURST_IDS)
    gm=np.flatnonzero(no[gi])
    mm=np.flatnonzero(no[mi])
    mf=np.array([parent[s] for s in m[mm,0]])
    separate=np.isin(mf,list(burst))
    write_table('pf_replay_gaba.csv',
       'golgi_to_granule_row GoC_ID GoC_axon_segment GrC_ID GrC_dendrite_segment',
       [gm,g[gm,0],c[gm,0],g[gm,1],c[gm,1]])
    write_table('pf_replay_glom.csv',
       'glomerulus_to_granule_row MF_ID glomerulus_ID GrC_ID GrC_dendrite_segment separate_burst_device',
       [mm,mf,m[mm,0],m[mm,1],d[mm,1],separate.astype(int)])
    assert len(gm)==int(inh[no].sum())
    np.testing.assert_array_equal(np.unique(gi[gm]),np.flatnonzero(no&(inh>0)))
    assert len(mm)==4*no.sum() and separate.sum()==383
    info=dict(scope='Static split. No GrC removal, reduced model or replay validated.',
        spec_sha256=digest.hexdigest(),cut_rule='1-based folded PF last contact. 0 means load at AA tip. -1 means full template outside feedback loop.',
        class_counts={str(k):int((label==k).sum()) for k in np.unique(label)},
        core=dict(GrC=int(sum(~no)),GoC=70,AA=int(aa.sum()),PF=int(pf.sum()),
          inputs_to_GoC_from_AA_only=int(aa[only_aa].sum()),exact_PF_CVs=int(last.sum()),
          grouped_PF_CVs=int(bucket[~no].sum()),templates={int(i):int((bucket==i).sum()) for i in grouped},
          explicit_CVs_before_load_states=int(last.sum()+14*(~no).sum()+317*70)),
        replay=dict(total_grc=int(no.sum()),original_GrC_cv=int(no.sum()*64),
          inhibitory_contacts=len(gm),GrC_with_GoC=int((no&(inh>0)).sum()),GoC_sources=len(np.unique(g[gm,0])),
          glomerular_contacts=len(mm),MF_sources=len(np.unique(mf)),additional_burst_contacts=int(separate.sum()),
          requires='Run-specific terminal arrivals, background and burst drives and correct state through warmup or full history.'))
    (OUT/'pf_split_plan.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__=='__main__':
    main()
