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

    # ------------------------------ TEST HMM ------------------------------------------------------------- #
    @pytest.fixture
    def analysis():
        # fit_hmm only needs the RNG; no MDAnalysis Universe or trajectory needed.
        instance = object.__new__(hmm_module.PropertyCalculation)
        instance._rng = np.random.default_rng(42)
        return instance


    @pytest.fixture
    def lipid_data():
        #Generate synthetic order states and mean values
        rng = np.random.default_rng(19)
        states = np.tile(np.repeat([0, 1, 0, 1], 6), (3, 1))
        states[1] = 1 - states[1]
        centers = np.array([[-2.0, 1.0], [3.0, -1.0]])
        return centers[states] + rng.normal(0, 0.3, size=(3, 24, 2))


    @pytest.mark.parametrize("kind", ["full", "diag", "tied", "spherical"])
    def test_freezing_emissions_preserves_gmm_parameters(analysis, lipid_data, kind):

        """
        If no update of the mean and covariance matrix is requested, they must be equal to their
        initial settings after the HMM training has finished.
        """

        
        gmm = GaussianMixture(n_components=2, covariance_type=kind, random_state=5)
        gmm.fit(lipid_data.reshape(-1, 2))
        means = gmm.means_.copy()
        covars = gmm.covariances_.copy()

        model = analysis.fit_hmm(
            lipid_data,
            gmm,
            dict(covariance_type=kind, init_params="st", params="st", n_iter=8),
            n_repeats=1,
        )
    
        # Compare full matrices independently of hmmlearn's fill_covars function.
        if kind == "diag":
            expected = np.stack([np.diag(row) for row in covars])
        elif kind == "tied":
            expected = np.stack([covars, covars])
        elif kind == "spherical":
            expected = covars[:, None, None] * np.eye(2)
        else:
            expected = covars
        np.testing.assert_array_equal(model.means_, means)
        np.testing.assert_array_equal(model.covars_, expected)
        np.testing.assert_array_equal(gmm.means_, means)
        np.testing.assert_array_equal(gmm.covariances_, covars)
        assert not np.shares_memory(model.means_, gmm.means_)
        assert np.isfinite(model.score(lipid_data.reshape(-1, 2), lengths=[24] * 3))


    @pytest.mark.parametrize(
        "init_params, params",
        [("st", "stmc"), ("stmc", "stmc"), ("stmc", "st"), ("stc", "st")],
    )
    def test_initialization_and_training_flags(analysis, lipid_data, monkeypatch, init_params, params):

        """
        Check which GMM parameters DomHMM passes to hmmlearn before fitting.
        Check for init_params="st" and params="stmc" if the training actually updates mean vector and covariance matrix.
        """
        
        class InspectHMM(GaussianHMM):
            def fit(self, X, lengths=None):
                # Observe the parameters supplied before hmmlearn initializes itself.
                self.initial_means = getattr(self, "means_", None)
                self.initial_covars = getattr(self, "_covars_", None)
                return super().fit(X, lengths=lengths)
    
        monkeypatch.setattr(hmm_module, "GaussianHMM", InspectHMM)
        # Different GMM type is valid when the HMM initializes its own covariance.
        gmm_kind = "full" if "c" not in init_params else "diag"
        gmm = GaussianMixture(n_components=2, covariance_type=gmm_kind, random_state=5)
        gmm.fit(lipid_data.reshape(-1, 2))
    
        model = analysis.fit_hmm(
            1.5 * lipid_data + 0.75,
            gmm,
            dict(covariance_type="full", init_params=init_params, params=params, n_iter=8),
            n_repeats=1,
        )
    
        if "m" in init_params:
            assert model.initial_means is None
        else:
            np.testing.assert_array_equal(model.initial_means, gmm.means_)
        if "c" in init_params:
            assert model.initial_covars is None
        else:
            np.testing.assert_array_equal(model.initial_covars, gmm.covariances_)
        if init_params == "st" and params == "stmc":
            assert not np.allclose(model.means_, gmm.means_)
            assert not np.allclose(model.covars_, gmm.covariances_)


    def test_rejects_zero_restarts(analysis, lipid_data):
        """
        .fit_hmm() should reject n_repeat<1, since only positive non-zero integer should be used to request multiple hmm fitting.
        """
        with pytest.raises(ValueError, match="positive integer"):
            analysis.fit_hmm(lipid_data, None, {}, n_repeats=0)
    
    
    def test_rejects_covariance_updates_with_fixed_means(analysis, lipid_data):
        """
        hmmlearn raises un-catched errors if covariance update is requested but no mean update.
        """
        with pytest.raises(ValueError, match="covariances with fixed means"):
            analysis.fit_hmm(
                lipid_data, None, dict(init_params="stmc", params="stc"), n_repeats=1
            )
    
    def test_rejects_incompatible_gmm_covariance_when_seeding(analysis, lipid_data):
        """
        DomHMM expects that the same covariance type is used for the GMM and the GHMM.
        """
        gmm = SimpleNamespace(
            means_=np.zeros((2, 2)), covariance_type="diag", covariances_=np.ones((2, 2))
        )
        with pytest.raises(ValueError, match="Covariance type mismatch"):
            analysis.fit_hmm(
                lipid_data, gmm, dict(init_params="st", covariance_type="full"), n_repeats=1
            )

    @pytest.fixture
    def fake_restarts(monkeypatch):
        """Control scores and covariance shapes without relying on numerical failures."""
        # Each construction consumes one predetermined outcome. fit() and score()
        # record the inputs so we can check that the wrapper passes the same sequence
        # boundaries to both. FakeHMM does not estimate parameters or probabilities.
        def install(scores, covariance_shapes=None):
            attempts = []
            outcomes = iter(scores)
            shapes = iter(covariance_shapes or [(2, 2, 2)] * len(scores))
    
            class FakeHMM:
                def __init__(self, n_components, **kwargs):
                    self.n_components = n_components
                    self.covariance_type = kwargs["covariance_type"]
                    self.init_params = kwargs["init_params"]
                    self.params = kwargs["params"]
                    self.random_state = kwargs["random_state"]
                    self.log_likelihood = next(outcomes)
                    self.covars_ = np.zeros(next(shapes))
                    attempts.append(self)
    
                def fit(self, X, lengths=None):
                    self.fit_input = (X, lengths)
                    return self
    
                def score(self, X, lengths=None):
                    self.score_input = (X, lengths)
                    return self.log_likelihood
    
            monkeypatch.setattr(hmm_module, "GaussianHMM", FakeHMM)
            return attempts
    
        return install
    
    
    def test_selects_best_finite_restart(analysis, lipid_data, fake_restarts):
        """Return the highest-scoring model with a finite log-likelihood."""
        # The highest finite score is -4.0. Positive infinity must be ignored
        # even though it compares greater, and the final finite score is worse.
        scores = [np.nan, -np.inf, -9.0, -4.0, np.inf, -6.0]
        attempts = fake_restarts(scores)
        kwargs = dict(covariance_type="full", init_params="stmc", params="stmc")
    
        winner = analysis.fit_hmm(lipid_data.reshape(-1, 2), None, kwargs, n_repeats=len(scores))
    
        assert len(attempts) == len(scores)
        assert winner is attempts[3]
        # Check that all restarts get different generated seeds for this RNG and
        # that the caller's keyword arguments were not modified in place.
        assert len({model.random_state for model in attempts}) == len(attempts)
        assert "random_state" not in kwargs
    
    
    @pytest.mark.parametrize("separate_lipids", [True, False], ids=["3d", "2d"])
    def test_preserves_sequence_boundaries_for_fit_and_score(analysis, lipid_data, fake_restarts, separate_lipids):
        """Every restart must use the same observations and boundaries for fitting and scoring."""
        # Use two unremarkable finite scores: selection is tested separately.
        attempts = fake_restarts([-9.0, -4.0])
        flat = lipid_data.reshape(-1, 2)
        data = lipid_data if separate_lipids else flat
        kwargs = dict(covariance_type="full", init_params="stmc", params="stmc")
    
        analysis.fit_hmm(data, None, kwargs, n_repeats=2)
    
        assert len(attempts) == 2
        for model in attempts:
            for X, lengths in (model.fit_input, model.score_input):
                np.testing.assert_array_equal(X, flat)
                if separate_lipids:
                    # The row order is lipid-major. lengths tells hmmlearn not
                    # to learn a transition across the boundary between two lipids.
                    np.testing.assert_array_equal(lengths, [24, 24, 24])
                else:
                    # A 2D input is treated as one continuous sequence.
                    assert lengths is None
    
    
    def test_raises_when_no_restart_has_finite_score(analysis, lipid_data, fake_restarts):
        """Try every restart, then raise RuntimeError instead of returning None."""
        attempts = fake_restarts([np.nan, -np.inf, np.inf])
        kwargs = dict(covariance_type="full", init_params="stmc", params="stmc")
        with pytest.raises(RuntimeError, match="No HMM restart produced a finite"):
            analysis.fit_hmm(lipid_data, None, kwargs, n_repeats=3)
        assert len(attempts) == 3
    
    
    @pytest.mark.parametrize("bad_winner", [False, True], ids=["quiet", "warns-once"])
    def test_spherical_warning_depends_on_winning_model(
        analysis, lipid_data, fake_restarts, capsys, bad_winner
    ):
        # Expected: one 2x2 matrix per hidden state. Inject the historical
        # spherical shape problem rather than requiring hmmlearn to reproduce it.
        good, bad = (2, 2, 2), (4, 2, 2)
        # The second fit always wins. Swap which one has the bad shape so we
        # detect either a missing warning or a spurious warning for a rejected fit.
        shapes = [good, bad] if bad_winner else [bad, good]
        attempts = fake_restarts([-20.0, -10.0], shapes)
        kwargs = dict(covariance_type="spherical", init_params="stmc", params="stmc")
        winner = analysis.fit_hmm(lipid_data, None, kwargs, n_repeats=2)
    
        assert winner is attempts[1]
        # The warning is printed, not raised. capsys captures stdout.
        output = capsys.readouterr().out
        if bad_winner:
            assert output.count("Warning:") == 1
            assert str(bad) in output and str(good) in output
        else:
            assert "Warning:" not in output
