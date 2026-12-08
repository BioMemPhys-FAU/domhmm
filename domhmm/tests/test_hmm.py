"""Regression tests for fit_hmm, without loading a molecular trajectory.

Real GaussianMixture and GaussianHMM fits check how DomHMM supplies and
preserves the Gaussian emission parameters. A small fake HMM lets us
choose restart scores and covariance shapes, so we can test the error and
warning paths without relying on numerical accidents during optimization.

That isolates the fitting helper. It does not test the full DomHMM workflow
or whether the inferred states describe a real membrane.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture

from domhmm.analysis import domhmm as hmm_module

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
