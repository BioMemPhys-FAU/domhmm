"""
Tests for the reproducibility of DomHMM via the seed parameter.
"""
import copy
import os
import pickle

import numpy as np
import pytest

import domhmm
from . import utils

N_FRAMES_SEED = 10
# Relative tolerance for fitted model parameters of two runs with the same seed
MODEL_RTOL = 1e-6


def _seeded_analysis(seed=None, **kwargs):
    """
    PropertyCalculation on a fresh universe with the given seed
    """
    inputs = {**utils.default_inputs(), "leaflet_select": "auto", **kwargs, "seed": seed}
    return domhmm.PropertyCalculation(universe_or_atomgroup=utils.make_universe(),
                                      leaflet_kwargs={"select": "name PO4", "pbc": True},
                                      **inputs)


def _snapshot(analysis):
    """
    Deep copy of all results that depend on random numbers: Gaussian mixture models, hidden Markov models,
    predicted order states, permutations and significance thresholds of the Getis-Ord statistic, and domains
    """
    results = analysis.results
    snapshot = {"gmm": {}, "hmm": {},
                "hmm_pred": copy.deepcopy(dict(results["HMM_Pred"])),
                "permut": [np.array(results["Getis_Ord"][f"Permut_{i}"]) for i in range(2)],
                "z_score": copy.deepcopy(results["z_score"]),
                "clustering": copy.deepcopy(results["Clustering"])}
    for resname, gmm in results["GMM"].items():
        snapshot["gmm"][resname] = [gmm.means_.copy(), gmm.covariances_.copy(), gmm.weights_.copy()]
    for resname, hmm in results["HMM"].items():
        snapshot["hmm"][resname] = [hmm.means_.copy(), hmm.covars_.copy(), hmm.transmat_.copy(),
                                    hmm.startprob_.copy()]
    return snapshot


def _assert_identical(snap_a, snap_b):
    """
    Two snapshots must agree. Model parameters are compared with a tight relative tolerance, because multithreaded
    linear algebra (BLAS/OpenMP) can change the summation order and thereby the last digits of the fitted parameters.
    All discrete results (order states, permutations, significance thresholds and domains) must agree exactly.
    """
    assert snap_a["gmm"].keys() == snap_b["gmm"].keys()
    for resname in snap_a["gmm"]:
        for array_a, array_b in zip(snap_a["gmm"][resname], snap_b["gmm"][resname]):
            np.testing.assert_allclose(array_a, array_b, rtol=MODEL_RTOL, atol=0)
    assert snap_a["hmm"].keys() == snap_b["hmm"].keys()
    for resname in snap_a["hmm"]:
        for array_a, array_b in zip(snap_a["hmm"][resname], snap_b["hmm"][resname]):
            np.testing.assert_allclose(array_a, array_b, rtol=MODEL_RTOL, atol=0)
    assert snap_a["hmm_pred"].keys() == snap_b["hmm_pred"].keys()
    for resname in snap_a["hmm_pred"]:
        np.testing.assert_array_equal(snap_a["hmm_pred"][resname], snap_b["hmm_pred"][resname])
    for permut_a, permut_b in zip(snap_a["permut"], snap_b["permut"]):
        np.testing.assert_array_equal(permut_a, permut_b)
    assert snap_a["z_score"] == snap_b["z_score"]
    assert snap_a["clustering"] == snap_b["clustering"]


@pytest.fixture(scope="module", name="seeded_runs")
def fixture_seeded_runs():
    """
    Runs shared by the reproducibility tests (training the models is the expensive part):

    * "first": seed=42, global NumPy RNG seeded with 0 beforehand
    * "rerun": the same object as "first", run a second time
    * "second": a new object with seed=42, global NumPy RNG seeded with 1 beforehand
    * "other": a new object with seed=43
    * "unseeded": a new object without a seed, together with the global NumPy RNG state before and after its run
    """
    runs = {}
    np.random.seed(0)
    analysis = _seeded_analysis(seed=42)
    analysis.run(start=0, stop=N_FRAMES_SEED)
    runs["first"] = _snapshot(analysis)
    runs["first_analysis"] = analysis
    analysis.run(start=0, stop=N_FRAMES_SEED)
    runs["rerun"] = _snapshot(analysis)

    np.random.seed(1)
    analysis = _seeded_analysis(seed=42)
    analysis.run(start=0, stop=N_FRAMES_SEED)
    runs["second"] = _snapshot(analysis)

    analysis = _seeded_analysis(seed=43)
    analysis.run(start=0, stop=N_FRAMES_SEED)
    runs["other"] = _snapshot(analysis)

    analysis = _seeded_analysis()
    state_before = np.random.get_state()
    analysis.run(start=0, stop=N_FRAMES_SEED)
    runs["global_state"] = (state_before, np.random.get_state())
    runs["unseeded"] = _snapshot(analysis)
    runs["unseeded_analysis"] = analysis
    return runs


class TestSeed:
    """
    Tests for the reproducibility of DomHMM via the seed parameter
    """

    def test_same_seed_identical_results(self, seeded_runs):
        """
        Two analyses with the same seed give identical models, thresholds and domains, independent of the state
        of NumPy's global random number generator
        """
        _assert_identical(seeded_runs["first"], seeded_runs["second"])

    def test_rerun_identical_results(self, seeded_runs):
        """
        Calling run() twice on the same object gives identical results
        """
        _assert_identical(seeded_runs["first"], seeded_runs["rerun"])

    def test_different_seed_different_results(self, seeded_runs):
        """
        Different seeds lead to different permutations of the Getis-Ord statistic (the models themselves may
        converge to the same optimum)
        """
        assert not np.array_equal(seeded_runs["first"]["permut"][0], seeded_runs["other"]["permut"][0])
        assert seeded_runs["first"]["z_score"] != seeded_runs["other"]["z_score"]

    def test_seed_stored_in_results(self, seeded_runs):
        """
        The used seed is stored in the results, also when it was drawn automatically
        """
        assert seeded_runs["first_analysis"].results["seed"] == 42
        unseeded = seeded_runs["unseeded_analysis"]
        assert unseeded.results["seed"] == unseeded.seed
        assert isinstance(unseeded.seed, int) and 0 <= unseeded.seed < 2 ** 32

    def test_unseeded_run_can_be_repeated(self, seeded_runs):
        """
        A run without a user seed is repeated exactly with the stored seed
        """
        seed = seeded_runs["unseeded_analysis"].results["seed"]
        analysis = _seeded_analysis(seed=seed)
        analysis.run(start=0, stop=N_FRAMES_SEED)
        _assert_identical(seeded_runs["unseeded"], _snapshot(analysis))

    def test_global_rng_not_used(self, seeded_runs):
        """
        The analysis neither uses nor changes the state of NumPy's global random number generator
        """
        state_before, state_after = seeded_runs["global_state"]
        assert state_before[0] == state_after[0]
        np.testing.assert_array_equal(state_before[1], state_after[1])
        assert state_before[2:] == state_after[2:]

    def test_models_get_distinct_random_states(self, seeded_runs):
        """
        Every trained model gets its own integer random_state from the analysis' generator
        """
        results = seeded_runs["first_analysis"].results
        states = [model.random_state for model in results["GMM"].values()]
        states += [model.random_state for model in results["HMM"].values()]
        assert all(isinstance(state, int) for state in states)
        assert len(set(states)) == len(states)

    def test_seeded_kwargs(self):
        """
        Unit test of _seeded_kwargs: deterministic for a seed, different for every model (so that the n_init_hmm
        repeats start differently), user-provided random_state is kept and the input dictionary is not modified
        """
        # pylint: disable=protected-access
        analysis_a = _seeded_analysis(seed=7)
        analysis_b = _seeded_analysis(seed=7)
        kwargs = {"tol": 1E-4}
        states_a = [analysis_a._seeded_kwargs(kwargs)["random_state"] for _ in range(5)]
        states_b = [analysis_b._seeded_kwargs(kwargs)["random_state"] for _ in range(5)]
        assert states_a == states_b
        assert len(set(states_a)) == len(states_a)
        assert kwargs == {"tol": 1E-4}
        assert analysis_a._seeded_kwargs({"random_state": 123})["random_state"] == 123

    def test_reuse_hmm_model_reproducible(self):
        """
        With pre-trained HMMs only the Getis-Ord permutations are random; they are reproducible with a seed
        """
        test_dir = os.path.dirname(__file__)
        with open(os.path.join(test_dir, "data/symmetric_hmm.pickle"), "rb") as f:
            trained_hmm = pickle.load(f)
        z_scores = []
        for _ in range(2):
            analysis = _seeded_analysis(seed=5, trained_hmms=copy.deepcopy(trained_hmm), do_clustering=False)
            analysis.run(start=0, stop=N_FRAMES_SEED)
            z_scores.append(copy.deepcopy(analysis.results["z_score"]))
        assert z_scores[0] == z_scores[1]
