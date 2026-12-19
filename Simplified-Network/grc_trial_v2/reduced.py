"""Active PF stubs and tapered control volumes for the folded GrC.

All lengths in the fold are electrical. The first 13 PF CVs retain the
original 20 um anatomical sampling per arm. Never extrapolate a detector.
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
SIM = HERE.parent
ROOT = SIM.parent
sys.path[:0] = [str(p) for p in (ROOT/'vendor/braincell', ROOT/'src', SIM/'assets/braincell',
    SIM/'bsb_validation', SIM/'bsb_validation/acceleration', SIM/'calibrated_v1',
    SIM/'grc20_paired', SIM, ROOT/'Cerebellar_Temporal_Binding')]
import numpy as np
import braincell as bc
import brainunit as u
from braincell.filter import branch_in
from cerebellar_reproduction.paper_granule_cell import (
    PaperGranuleCell, _axon_line, build_paper_granule_morphology, PAPER_ASCENDING_AXON_NSEG)

def layout(model):
    """cutN retains N PF CVs. taperKxM adds M active CVs after K exact ones.

    The tapered grid spans the remaining length with a geometric progression
    starting after a unit CV. All areas and axial resistances are conserved.
    """
    if 'R' in model and model.startswith('taper'):
        model = model.split('R')[0]
    if model == 'ref':
        return np.ones(50)
    if model.startswith('cut'):
        n = int(model[3:])
        if not 13 <= n <= 50:
            raise ValueError('All 13 synaptic PF locations are mandatory')
        return np.ones(n)
    if model.startswith('taper'):
        k, m = map(int, model[5:].split('x'))
        if not (k >= 13 and m >= 1 and k+m < 50):
            raise ValueError(model)
        powers = np.arange(1, m+1)
        lo, hi = 1., 50.
        for _ in range(70):
            mid = (lo+hi)/2
            if (mid**powers).sum() < 50-k:
                lo = mid
            else:
                hi = mid
        w = np.r_[np.ones(k), mid**powers]
        np.testing.assert_allclose(w.sum(), 50., rtol=1.e-12)
        return w
    raise ValueError(model)


def resistance(model):
    w=layout(model)
    out=np.ones_like(w)
    if 'R' in model:
        factor=int(model.split('R')[1])/10000.
        if not 0.4<=factor<=2.:
            raise ValueError(model)
        out[w>1.]=factor
    return out


def builder(model):
    if model == 'ref':
        return PaperGranuleCell
    widths = layout(model)

    class ActiveGrC(PaperGranuleCell):
        def build(self):
            if not self.fold_pf:
                raise ValueError('Requires unforced, symmetric, output-only PF arms')
            src = build_paper_granule_morphology(fold_pf=True)
            by = {b.name:b for b in src.branches}
            self.morpho = bc.Morphology.from_root(by['soma'].branch, name='soma')
            groups = dict(soma=['soma'], dend=[f'dendrite_{i}' for i in range(4)],
                          hilock=['axon_hillock'], ais=['axon_initial_segment'],
                          aa=['ascending_axon'], pf=[])
            for names in list(groups.values())[1:]:
                for name in names:
                    b = by[name]
                    self.morpho.attach(parent=b.parent.name, child_branch=b.branch,
                                       child_name=name, parent_x=b.parent_x)
            parent = 'ascending_axon'
            tip = np.asarray(by[parent].points_distal.to_decimal(u.um))[-1]
            for i, width in enumerate(widths):
                name = f'parallel_fiber_{i}'
                end = tip + np.array([0., 0., 40.*width])
                branch = by[name].branch if width == 1. else _axon_line(tuple(tip),tuple(end),diameter_um=.15)
                self.morpho.attach(parent=parent, parent_x=1., child_name=name, child_branch=branch)
                groups['pf'].append(name)
                parent, tip = name, end
            counts = tuple(PAPER_ASCENDING_AXON_NSEG if b.name=='ascending_axon' else 1
                           for b in self.morpho.branches)
            self.cell = bc.Cell(self.morpho, pop_size=self.pop_size, cv_policy=bc.CVPerBranchList(counts),
                V_init=self.v_init_mV*u.mV, solver='staggered', cache_ion_total_current=True,
                ion_channel_update_order='family', name=self.name)
            assert self.cell.n_cv == 14 + len(widths)
            self.regions = {k:branch_in('name',tuple(names)) for k,names in groups.items()}
            self._paint_cable()
            if 'R' in model:
                from cerebellar_reproduction.paper_granule_cell import LEAK_E_MV, RA_OHM_CM
                ratios=resistance(model)
                names=tuple(groups['pf'][j] for j in np.flatnonzero(widths>1.))
                region=branch_in("name",names)
                self.cell.paint(region,bc.mech.CableProperty(resting_potential=LEAK_E_MV*u.mV,
                    membrane_capacitance=self.params.pf.cm_uF_cm2*(u.uF/u.cm**2),
                    axial_resistivity=(RA_OHM_CM/4*ratios[-1])*(u.ohm*u.cm)))
            self._paint_ions()
            self._paint_channels()
            return self

    return ActiveGrC
