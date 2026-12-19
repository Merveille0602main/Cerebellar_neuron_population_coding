"""A 20-CV GrC. PF x=10/30 um are active taps. The last four CVs are passive loads."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
ROOT = SIM.parent
sys.path[:0] = [str(ROOT / "vendor/braincell"), str(ROOT / "src"), str(SIM / "assets/braincell")]

import numpy as np
import braincell as bc
import brainunit as u
from braincell.filter import branch_in
from cerebellar_reproduction.paper_granule_cell import (
    LEAK_E_MV, PaperGranuleCell, PAPER_ASCENDING_AXON_NSEG, _axon_line,
    build_paper_granule_morphology,
)

# Equivalent cylinder lengths (um) and resistivities (ohm cm), not anatomical lengths.
# The first two folded PF CVs are each equivalent to two biological 20 um segments.
LOAD = ((52.92999375928383, 21.27709364936162),
        (136.8858998417681, 21.489317976298064),
        (412.07381150276285, 21.600595399673406),
        (1318.1102948961852, 20.398447947779236))


class ReducedGrC20(PaperGranuleCell):
    """Preserve the original core and proximal PF densities. No active channels on load CVs."""

    def __init__(self, **kwargs):
        super().__init__(fold_pf=True, **kwargs)

    def build(self):
        original = build_paper_granule_morphology(fold_pf=True)
        source = {b.name: b for b in original.branches}
        self.morpho = bc.Morphology.from_root(source["soma"].branch, name="soma")
        groups = {"soma": ["soma"], "dend": [f"dendrite_{i}" for i in range(4)],
                  "hilock": ["axon_hillock"], "ais": ["axon_initial_segment"],
                  "aa": ["ascending_axon"], "pf": ["parallel_fiber_0", "parallel_fiber_1"]}
        for names in list(groups.values())[1:]:
            for name in names:
                b = source[name]
                self.morpho.attach(parent=b.parent.name, child_branch=b.branch,
                                   child_name=name, parent_x=b.parent_x)
        tip = np.asarray(source["parallel_fiber_1"].points_distal.to_decimal(u.um))[-1]
        parent = "parallel_fiber_1"
        for i, (length, _) in enumerate(LOAD):
            end = tip + np.array([0., 0., length])
            self.morpho.attach(parent=parent, parent_x=1., child_name=f"load_{i}",
                               child_branch=_axon_line(tuple(tip), tuple(end), diameter_um=0.15))
            parent, tip = f"load_{i}", end
        counts = tuple(PAPER_ASCENDING_AXON_NSEG if b.name == "ascending_axon" else 1
                       for b in self.morpho.branches)
        if len(counts) != 14 or sum(counts) != 20:
            raise RuntimeError("Unexpected reduced morphology")
        self.cell = bc.Cell(self.morpho, pop_size=self.pop_size, cv_policy=bc.CVPerBranchList(counts),
                            V_init=self.v_init_mV*u.mV, solver="staggered",
                            cache_ion_total_current=True, ion_channel_update_order="family",
                            name=self.name)
        self.regions = {k: branch_in("name", tuple(names)) for k, names in groups.items()}
        self._paint_cable()
        for i, (_, ra) in enumerate(LOAD):
            self.cell.paint(branch_in("name", f"load_{i}"), bc.mech.CableProperty(
                resting_potential=LEAK_E_MV*u.mV, membrane_capacitance=self.params.pf.cm_uF_cm2*u.uF/u.cm**2,
                axial_resistivity=ra*u.ohm*u.cm))
        self._paint_ions()
        self._paint_channels()
        self.cell.paint(branch_in("name", tuple(f"load_{i}" for i in range(4))),
                        bc.mech.Channel("IL", name="IL_tail",
                                        g_max=self.params.pf.leak*u.siemens/u.cm**2, E=LEAK_E_MV*u.mV))
        return self
