"""Regression for opposite ASC soma traversal with fixed dendrite coordinates."""
from types import SimpleNamespace

import numpy as np
import pytest

from cerebellar_reproduction import morphology_mapping as mapping


@pytest.mark.parametrize("reverse", (False, True))
def test_soma_origin_is_global(monkeypatch, reverse):
    soma = np.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]])
    dendrite = np.array([[2., 1., 0.], [2., 3., 0.]])
    missing = dendrite + [0., 0., 4.]
    source = (mapping.BSBBranch(0, ("soma",), soma, 0),
              mapping.BSBBranch(1, ("dendrites",), dendrite, 2),
              mapping.BSBBranch(2, ("dendrites",), missing, 3))
    monkeypatch.setattr(mapping, "_load_bsb_branches", lambda *a: source)
    target = SimpleNamespace(branches=(
        SimpleNamespace(index=0, name="soma", type="soma",
                        points=(soma[::-1] if reverse else soma) + 11.),
        SimpleNamespace(index=1, name="dend", type="dendrite", points=dendrite + 11.)))
    result = mapping.build_morphology_mapping("unused", "PurkinjeCell", target)
    assert result.transform_name == ("identity_last_soma" if reverse else "identity")
    assert result.branch_matches == {0: 0, 1: 1}
    assert result.location(2).point == (1, 0.5)
    assert result.location(0).x == pytest.approx(5/6 if reverse else 1/6)
    assert result.unmapped_compartments == (3,)
