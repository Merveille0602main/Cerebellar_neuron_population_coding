"""Independent audit of dendrite labels and the transient GoC startup stimulus."""
import numpy as np
from pathlib import Path
from collections import defaultdict
from protocol import GOC,GRC,SPEC,SIM,ids_for
from streams import write_result


def inspect(cell):
    from network import layer
    from examples.neuron_compare.cell.goc_ma2020.parameters import dend_region_name
    mapping=layer.build_morphology_mapping(SIM/'data/morphologies.hdf5','GolgiCell',cell.morphology)
    branches=np.asarray([i for i,b in enumerate(cell.morphology.branches) if b.type=='dendrite'])
    labels=defaultdict(set)
    for m in mapping.locations.values():labels[m.branch_id].update(m.labels)
    apical=np.array([dend_region_name(i)=='dend_apical' for i in range(len(branches))])
    np.testing.assert_array_equal(apical,['apical_dendrites' in labels[b] for b in branches])
    np.testing.assert_array_equal(~apical,['basal_dendrites' in labels[b] for b in branches])
    return mapping,branches,apical


def report():
    import brainstate as bs
    from network import layer
    bs.environ.set(precision=64)
    cells,_=layer._make_cells(SIM/'assets/braincell',{GRC:[0],GOC:[0]},32.,-65.,fold_pf=True)
    m,b,mask=inspect(cells[GOC])
    ids=ids_for(GOC)
    targets=np.random.default_rng(11502).choice(b,size=len(ids))
    apical=np.isin(targets,b[mask])
    result=dict(apical=int(mask.sum()),basal=int((~mask).sum()),seed=11502,drawn=targets,ids=ids,
          eligible_ids=ids[apical],basal_draw_ids=ids[~apical],n_eligible=int(apical.sum()),routes={})
    for k,expect_apical in [('glomerulus_to_golgi',False),('golgi_to_golgi',False),
                             ('parallel_fiber_to_golgi',True),('ascending_axon_to_golgi',False)]:
        with np.load(SPEC/f'connectivity/{k}.npz') as d:
            post=d['compartment_pairs'][:,1]
            assigned,x=layer._locations(m,post)
            matches=np.isin(assigned,b[mask])
            mismatch=matches!=expect_apical
            if not np.isin(assigned,b).all():raise ValueError('Non-dendritic location')
            result['routes'][k]=dict(apical=int(matches.sum()),basal=int((~matches).sum()),
                unexpected_count=int(mismatch.sum()),unexpected_cells=d['cell_pairs'][mismatch][:10],
                unexpected_compartments=d['compartment_pairs'][mismatch][:10],unexpected_branch=assigned[mismatch][:10])
    return result


if __name__=='__main__':
    y=report()
    print(y['apical'],y['basal'],y['n_eligible'],y['routes']['glomerulus_to_golgi'])
    write_result(Path(__file__).with_suffix('.json'),y)
