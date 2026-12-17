"""
Unit tests for the helper functions in domhmm.analysis.helpers.
"""
import numpy as np
import pytest

import domhmm
from ..analysis import base, helpers
from . import utils


@pytest.fixture(scope="module", name="universe")
def fixture_universe():
    """
    MDA universe of test environment
    """
    return utils.make_universe()


@pytest.fixture(scope="module", name="leaflets")
def fixture_leaflets():
    """
    Upper ("0") and lower ("1") leaflet head groups of the test membrane, assigned by LeafletFinder
    """
    analysis = base.LeafletAnalysisBase(universe_or_atomgroup=utils.make_universe(), **utils.default_inputs())
    return analysis.leaflet_selection_no_sterol


class TestHelpers:
    """
    Tests for periodic centering, HMM state ordering, residue index lookup, leaflet geometry along z and the leaflet
    step functions.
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

    # ------------------------------ LEAFLET GEOMETRY ALONG Z ---------------------------------------------------- #
    def test_z_period(self, universe):
        """
        The z-period is the z-length of a rectangular box, and None without box dimensions
        """
        atoms = universe.atoms[:3]
        assert np.isclose(helpers.z_period(atoms), universe.dimensions[2])
        no_box = universe.copy()
        no_box.dimensions = None
        assert helpers.z_period(no_box.atoms[:3]) is None

    def test_leaflet_z_center_pbc(self, leaflets):
        """
        The periodic mean z of a leaflet must be invariant under translation along z
        """
        leaflet = leaflets["0"]
        lz = leaflet.universe.dimensions[2]
        z_ref = helpers.leaflet_z_center(leaflet)
        shifted = leaflet.universe.copy()
        shifted.atoms.positions = shifted.atoms.positions + np.array([0, 0, 0.5 * lz], dtype=np.float32)
        shifted.atoms.wrap()
        z_shifted = helpers.leaflet_z_center(shifted.atoms[leaflet.indices])
        assert np.isclose((z_shifted - z_ref) % lz, 0.5 * lz, atol=1e-3)

    def test_leaflet_z_center_without_box(self, leaflets):
        """
        Without box dimensions, the plain mean z is returned
        """
        no_box = leaflets["0"].universe.copy()
        no_box.dimensions = None
        leaflet = no_box.atoms[leaflets["0"].indices]
        assert np.isclose(helpers.leaflet_z_center(leaflet), leaflet.positions[:, 2].mean())

    def test_leaflet_separation_sign(self, leaflets):
        """
        The separation is positive if leaflet "0" is the upper leaflet and changes sign if the leaflets are swapped
        """
        dz = helpers.leaflet_separation(leaflets)
        assert dz > 0
        swapped = {"0": leaflets["1"], "1": leaflets["0"]}
        assert np.isclose(helpers.leaflet_separation(swapped), -dz)

    @pytest.mark.parametrize("dz", [27.0, 47.5])
    def test_leaflet_separation_across_z_boundary(self, leaflets, dz):
        """
        The separation (minimum image convention) must not change if the bilayer (dz=47.5) or only the upper leaflet
        (dz=27) is split across the periodic boundary in z
        """
        reference = helpers.leaflet_separation(leaflets)
        shifted = utils.make_universe(utils.shift_z(dz))
        shifted_leaflets = {key: shifted.atoms[leaflet.indices]  # pylint: disable=unsubscriptable-object
                            for key, leaflet in leaflets.items()}
        assert np.isclose(helpers.leaflet_separation(shifted_leaflets), reference, atol=1e-3)

    # ------------------------------ CLUSTERING TASK ------------------------------------------------------------- #
    def test_process_frame_leaflet(self):
        """
        One clustering task assigns the core lipids, clusters them and maps the leaflet indexes to residue ids
        """
        # Linear chain 0-1-2-3: lipids 0 and 1 are core lipids, lipid 3 is a single core lipid without neighbours
        weights = np.zeros((4, 4))
        weights[0, 1] = weights[1, 0] = weights[1, 2] = weights[2, 1] = 1.0
        frame_data = {"weight_matrix_f": weights,
                      "g_star_i_f": np.array([3.0, 3.0, -3.0, 3.0]),
                      "order_states_f": np.array([1, 1, 0, 1]),
                      "w_ii_f": np.full(4, 0.5),
                      "z_score": {"z1_a": 2.0, "z_a": -2.0},
                      "leaflet_index_resid_map": {0: 11, 1: 12, 2: 13, 3: 14},
                      "frame_number": 42}
        leaflet, frame_number, clusters = helpers.process_frame_leaflet((5, 1, frame_data))
        assert leaflet == 1
        assert frame_number == 42
        assert sorted(sorted(cluster) for cluster in clusters) == [[11, 12], [14]]


    def test_pack_valid_sequences(self):
    
        # Two lipid trajectories, each containing eight frames
        # and two structural features.
        data = np.ones((2, 8, 2))
    
        # Introduce one invalid observation in the first lipid.
        data[0, 4, :] = np.nan
    
        # Introduce two consecutive invalid observations
        # in the second lipid.
        data[1, 3:5, :] = np.nan
    
        X, lengths, valid = helpers.pack_valid_sequences(data)
    
        # Independent contiguous sequences must be preserved.
        assert lengths == [4, 3, 3, 3]
    
        # Three invalid observations have been removed.
        assert X.shape == (13, 2)
    
        # The sequence lengths must cover all valid observations.
        assert sum(lengths) == len(X)
    
        # The Boolean mask must preserve the observation indices.
        np.testing.assert_array_equal(X, data[valid])
    
        # The resulting training data must contain no NaN values.
        assert np.isfinite(X).all()
