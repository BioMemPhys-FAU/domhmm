"""
Unit tests for the helper functions in domhmm.analysis.helpers.
"""
import numpy as np
import pytest

import domhmm
from ..analysis import helpers
from . import utils


@pytest.fixture(scope="module", name="universe")
def fixture_universe():
    """
    MDA universe of test environment
    """
    return utils.make_universe()


class TestHelpers:
    """
    Tests for periodic centering, HMM state ordering and residue index lookup.
    """

    def test_pbc_center(self, universe):
        """
        Center of a group that straddles the box edge must match the center of the unwrapped group
        """
        box = universe.dimensions
        po4 = universe.select_atoms("name PO4")
        edge = po4[np.argmin(po4.positions[:, 0])]
        group = po4.select_atoms(f"around 10 index {edge.index}", periodic=True) + edge
        group = group[np.abs(group.positions[:, 2] - edge.position[2]) < 15]
        d = group.positions - edge.position
        d -= box[:3] * np.round(d / box[:3])
        expected = (edge.position + d.mean(axis=0)) % box[:3]
        center = helpers.pbc_center(group) % box[:3]
        assert np.allclose(center[:2], expected[:2], atol=1e-3)

    def test_pbc_center_single_atom(self, universe):
        """
        The center of a single atom is its position
        """
        atom = universe.select_atoms("name PO4")[:1]
        assert np.allclose(helpers.pbc_center(atom), atom.positions[0])

    def test_hmm_diff_checker_flips(self):
        """
        If state 0 has the lower area per lipid (ordered), the 0/1 predictions are swapped
        """
        means = np.array([[60.0, 0.6], [70.0, 0.3]])
        prediction = np.array([[0, 1, 1], [1, 0, 0]])
        assert np.array_equal(helpers.hmm_diff_checker(means, prediction), 1 - prediction)

    def test_hmm_diff_checker_keeps(self):
        """
        If state 0 has the higher area per lipid (disordered), the predictions are unchanged
        """
        means = np.array([[70.0, 0.3], [60.0, 0.6]])
        prediction = np.array([[0, 1, 1], [1, 0, 0]])
        assert np.array_equal(helpers.hmm_diff_checker(means, prediction), prediction)

    def test_get_residue_idx(self):
        """
        Residue ids are mapped to their indexes in the given order, including repeated ids
        """
        resids_index_map = {10: 0, 25: 1, 7: 2}
        idx = helpers.get_residue_idx(resids_index_map, np.array([7, 10, 25, 7]))
        assert idx.tolist() == [2, 0, 1, 2]

    def test_get_residue_idx_unknown_resid(self):
        """
        A residue id that is not part of the membrane selection raises a KeyError
        """
        with pytest.raises(KeyError):
            helpers.get_residue_idx({10: 0}, np.array([11]))

    @pytest.mark.parametrize("name", ["get_leaflet_step_order", "get_leaflet_step_order_index",
                                      "get_leaflet_step_index_to_resid"])
    def test_leaflet_step_functions_are_methods(self, name):
        """
        The leaflet step functions of helpers.py remain methods of PropertyCalculation (self.<name>(...) works)
        """
        assert getattr(domhmm.PropertyCalculation, name) is getattr(helpers, name)
