"""Check mirrored contact pairing and current delivery through BrainCell."""

import unittest
from unittest.mock import patch

import braincell as bc
import brainstate
import brainunit as u
import numpy as np
from braincell.network._testing import make_soma_tree

from junction import NativeJunction, reciprocal_contacts


class JunctionTest(unittest.TestCase):
    def test_reciprocal_rows_preserve_parallel_and_same_cell_contacts(self):
        cells = np.array([[2, 1], [1, 2], [1, 2], [2, 1], [2, 2], [2, 2]])
        compartments = np.array([[8, 7], [7, 8], [7, 8], [8, 7], [8, 9], [9, 8]])
        expected = [[[1, 7], [2, 8]], [[1, 7], [2, 8]], [[2, 8], [2, 9]]]
        np.testing.assert_array_equal(reciprocal_contacts(cells, compartments), expected)
        with self.assertRaisesRegex(ValueError, "reciprocally mirrored"):
            reciprocal_contacts(cells[1:], compartments[1:])

    def test_network_delivers_equal_and_opposite_current(self):
        # Only the anatomical lookup is synthetic. Bind one native contact
        # and recover both end currents independently from the charge change.
        with brainstate.environ.context(precision=64):
            initial = np.array([-70.0, -50.0])
            cell = bc.Cell(make_soma_tree(), cv_policy=bc.CVPerBranch(), pop_size=(2,),
                           V_init=initial[:, None] * u.mV, solver="staggered")
            net = bc.Network()
            net.add_population("golgi", cell)
            pair = (np.array([[[0, 0], [1, 0]]]), np.array([[0, 1]]),
                    np.zeros((1, 2), int), np.full((1, 2), 0.5))
            with patch("junction.mapped_contacts", return_value=pair):
                NativeJunction.install(net, cell, None, None, record_voltage=False)
            dt_ms = 0.05
            cap_pf = float((cell.cvs[0].cm * cell.cvs[0].area).to_decimal(u.pF))
            net.run(dt=dt_ms * u.ms, duration=dt_ms * u.ms)
            voltage = np.asarray(cell.V.value.to_decimal(u.mV))[:, 0]
            current_pa = cap_pf * (voltage - initial) / dt_ms
            # One 1 nS contact, solved at the end of the implicit step.
            expected_pa = 20.0 / (1.0 + 2.0 * dt_ms / cap_pf)
            np.testing.assert_allclose(current_pa, [expected_pa, -expected_pa], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
