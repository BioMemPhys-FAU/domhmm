"""
Unit tests for the calculation functions in domhmm.analysis.algorithms: order parameter, area per lipid,
Voronoi weight matrix, Getis-Ord statistic, core lipid assignment and hierarchical clustering.
"""
import os
import pickle

import numpy as np
import pytest
from scipy.sparse import csr_array

import domhmm
from ..analysis import algorithms
from . import utils

from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture

from domhmm.analysis import domhmm as hmm_module

from types import SimpleNamespace

ERROR_TOLERANCE = 0.001


def load_test_data(file_name):
    """
    Load a pickled reference result from the test data directory
    """
    with open(os.path.join(utils.DATA_DIR, file_name), "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module", name="apl_results")
def fixture_apl_results():
    """
    Area per lipid reference data of the first frame
    """
    return {f"test_{leaflet}_{name}": load_test_data(f"first_{leaflet}_{name}.pickle")
            for leaflet in ("upper", "lower") for name in ("vor", "apl", "pbc_idx")}


@pytest.fixture(scope="module", name="weight_results")
def fixture_weight_results():
    """
    Weight matrix reference data of the first frame
    """
    return {f"test_{leaflet}_weight": load_test_data(f"first_{leaflet}_weight.pickle")
            for leaflet in ("upper", "lower")}


@pytest.fixture(scope="module", name="order_parameters_results")
def fixture_order_parameters_results():
    """
    Order parameter reference data of the first frame
    """
    return load_test_data("first_order_parameters.pickle")


class TestAlgorithms:
    """
    Tests for the stateless calculation functions, partly on the coarse-grained DPPC/DIPC/CHOL test membrane.
    """

    @pytest.fixture(scope="function")
    def analysis(self):
        """
        Standard analysis options, used for its atom selections and leaflet assignment
        """
        return domhmm.PropertyCalculation(universe_or_atomgroup=utils.make_universe(),
                                          **utils.default_inputs())

    # ------------------------------ ORDER PARAMETER ------------------------------------------------------------- #
    def test_calc_order_parameter(self, analysis, order_parameters_results):
        """
        Unit test of calculation of order parameter function
        """
        tails = list(analysis.resid_tails_selection.values()) + list(analysis.sterol_tails_selection.values())
        result = [algorithms.calc_order_parameter(tail) for tail in tails]
        assert np.allclose(order_parameters_results["SCC_0"], result[0], atol=ERROR_TOLERANCE, rtol=0)
        assert np.allclose(order_parameters_results["SCC_1"], result[1], atol=ERROR_TOLERANCE, rtol=0)
        assert np.allclose(order_parameters_results["CHOL"], result[2], atol=ERROR_TOLERANCE, rtol=0)

    def test_calc_order_parameter_pbc(self, analysis):
        """
        S_cc must not change when molecules are broken across periodic boundaries
        """
        tails = list(analysis.resid_tails_selection.values()) + list(analysis.sterol_tails_selection.values())
        whole = [algorithms.calc_order_parameter(tail) for tail in tails]
        analysis.universe.atoms.wrap(compound="atoms")
        broken = [algorithms.calc_order_parameter(tail) for tail in tails]
        for s_whole, s_broken in zip(whole, broken):
            assert np.allclose(s_whole, s_broken, atol=1e-5)

    # ------------------------------ AREA PER LIPID AND WEIGHT MATRIX -------------------------------------------- #
    def test_area_per_lipid_vor(self, analysis, apl_results):
        """
        Unit test of calculation of area per lipid function
        """
        boxdim = analysis.universe.trajectory.ts.dimensions[0:3]
        analysis.leaflet_selection_no_sterol = analysis.get_leaflets()
        analysis.leaflet_selection = analysis.get_leaflets_sterol()
        for leaflet_index, leaflet in enumerate(("upper", "lower")):
            coor_xy = analysis.leaflet_selection[str(leaflet_index)].positions
            vor, apl, pbc_idx = algorithms.area_per_lipid_vor(coor_xy=coor_xy, boxdim=boxdim, frac=analysis.frac)
            assert np.allclose(apl_results[f"test_{leaflet}_vor"].points, vor.points, atol=ERROR_TOLERANCE, rtol=0)
            assert np.allclose(apl_results[f"test_{leaflet}_apl"], apl, atol=ERROR_TOLERANCE, rtol=0)
            assert np.allclose(apl_results[f"test_{leaflet}_pbc_idx"], pbc_idx, atol=ERROR_TOLERANCE, rtol=0)

    def test_weight_matrix(self, analysis, apl_results, weight_results):
        """
        Unit test of calculation of weight matrix function
        """
        analysis.leaflet_selection_no_sterol = analysis.get_leaflets()
        analysis.leaflet_selection = analysis.get_leaflets_sterol()
        for leaflet_index, leaflet in enumerate(("upper", "lower")):
            coor_xy = analysis.leaflet_selection[str(leaflet_index)].positions
            weight = algorithms.calc_weight_matrix(apl_results[f"test_{leaflet}_vor"],
                                                   pbc_idx=apl_results[f"test_{leaflet}_pbc_idx"],
                                                   coor_xy=coor_xy)
            assert np.allclose(weight_results[f"test_{leaflet}_weight"], weight, atol=ERROR_TOLERANCE, rtol=0)

    # ------------------------------ GETIS-ORD STATISTIC --------------------------------------------------------- #
    def test_getis_ord(self):
        """
        Re-calculate the example from Trollmann & Böckmann (2024). Note, this test uses a higher precision
        than the illustrative example in the book chapter.
        """

        # Generate a toy weight matrix
        # wij = 1 if lipid i & j are directly neighbored, else 0
        # wii = 1

        # Use 64 lipids as in the book chapter
        n = 8
        sites = np.arange(n * n).reshape(n, n)
        weights = np.zeros((n * n, n * n), dtype=int)

        # Add neighbors
        for axis in (0, 1):
            for shift in (-1, 1):
                neighbors = np.roll(sites, shift, axis=axis)
                weights[sites, neighbors] = 1
        # Add self-interaction
        weights += np.eye(64).astype(np.int64)

        # Create order states for 64 lipids. One of them is set to ordered.
        order_states = np.zeros(64)
        order_states[32] += 1

        # Calculate the Getis-Ord statistic for classic scheme
        go_stat = algorithms.calc_getis_ord(weight_matrix=weights, order_states=order_states, use_average=True)
        assert np.allclose(go_stat.min(), -0.2888279940890279)
        assert np.allclose(go_stat.max(), 3.4081703302505293)

        # Calculate the Getis-Ord statistic for modified scheme
        go_stat = algorithms.calc_getis_ord(weight_matrix=weights, order_states=order_states, use_average=False)
        assert np.allclose(go_stat.min(), -9.242495810848892)
        assert np.allclose(go_stat.max(), -5.545497486509336)

    # ------------------------------ CLUSTERING ------------------------------------------------------------------ #
    @staticmethod
    def chain_weights(n_lipids, bonds):
        """
        Symmetric toy weight matrix with weight 1 between the given lipid pairs and 0 otherwise
        """
        weights = np.zeros((n_lipids, n_lipids))
        for i, j in bonds:
            weights[i, j] = weights[j, i] = 1.0
        return weights

    def test_assign_core_lipids(self):
        """
        Core lipids grow from a strongly autocorrelated lipid over ordered, connected lipids with mid-range
        autocorrelation. Disordered, anticorrelated or unconnected lipids are not added.
        """
        # Linear chain 0-1-2-3-4-5
        weights = self.chain_weights(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
        w_ii = np.full(6, 0.5)
        z_score = {"z1_a": 2.0, "z_a": -2.0}
        # Lipid 0 is a core lipid, lipid 4 is anticorrelated
        g_star = np.array([3.0, 0.0, 0.0, 0.0, -3.0, 0.0])
        # Lipid 3 is disordered, so the growth stops there and never reaches the ordered lipid 5
        order_states = np.array([1, 1, 1, 0, 1, 1])

        core_lipids = algorithms.assign_core_lipids(weight_matrix_f=weights, g_star_i_f=g_star,
                                                    order_states_f=order_states, w_ii_f=w_ii, z_score=z_score)
        assert core_lipids.tolist() == [True, True, True, False, False, False]

    def test_assign_core_lipids_without_core(self):
        """
        Without any strongly autocorrelated lipid, no lipid becomes a core member
        """
        weights = self.chain_weights(3, [(0, 1), (1, 2)])
        core_lipids = algorithms.assign_core_lipids(weight_matrix_f=weights, g_star_i_f=np.zeros(3),
                                                    order_states_f=np.ones(3), w_ii_f=np.full(3, 0.5),
                                                    z_score={"z1_a": 2.0, "z_a": -2.0})
        assert not np.any(core_lipids)

    @pytest.mark.parametrize("sparse", [False, True])
    def test_hierarchical_clustering(self, sparse):
        """
        Directly connected core lipids are merged into one cluster, core lipids that are only connected over a
        non-core lipid stay separate clusters. Dense and sparse weight matrices give the same result.
        """
        # Core lipids 0 and 2 are only connected via the non-core lipid 1, core lipids 4 and 5 are neighbors
        weights = self.chain_weights(6, [(0, 1), (1, 2), (4, 5)])
        core_lipids = np.array([True, False, True, False, True, True])
        if sparse:
            weights = csr_array(weights)

        clusters = algorithms.hierarchical_clustering(weight_matrix_f=weights, w_ii_f=np.full(6, 0.5),
                                                      core_lipids=core_lipids)
        assert sorted(sorted(int(lipid) for lipid in cluster) for cluster in clusters.values()) == [[0], [2], [4, 5]]

    def test_hierarchical_clustering_merges_chain(self):
        """
        Clusters merge iteratively until a chain of connected core lipids forms one cluster
        """
        weights = self.chain_weights(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
        clusters = algorithms.hierarchical_clustering(weight_matrix_f=weights, w_ii_f=np.full(5, 0.5),
                                                      core_lipids=np.ones(5, dtype=bool))
        assert len(clusters) == 1
        assert sorted(int(lipid) for lipid in next(iter(clusters.values()))) == [0, 1, 2, 3, 4]

    def test_hierarchical_clustering_without_core(self):
        """
        Without core lipids there are no clusters
        """
        clusters = algorithms.hierarchical_clustering(weight_matrix_f=np.zeros((3, 3)), w_ii_f=np.full(3, 0.5),
                                                      core_lipids=np.zeros(3, dtype=bool))
        assert not clusters

