"""Regression tests for the synthetic DPPC packing and tail-order switches.

The topology remains DPPC in every frame. The membrane switches globally
between dense, DPPC-shaped lipids and loose, DIPC-shaped lipids. Known
state labels are used to check the features and score held-out predictions,
not to train the models. There is no spatial domain boundary to detect.

Place this file in tests/ and extract the ZIP under tests/data/SyntheticExamples/.
"""

from pathlib import Path
from shutil import copyfile

import MDAnalysis as mda
import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

import domhmm
from domhmm.analysis.helpers import hmm_diff_checker


STEM = (
    Path(__file__).resolve().parent
    / "data/SyntheticExamples/DomHMM_DPPC_packing_tail_switch_p005/trajectory"
    / "dppc_packing_tail_switch_p005"
)


@pytest.fixture(scope="module")
def dppc_data(tmp_path_factory):
    """Load ground truth and compute the real DomHMM features once.

    Returns the model, per-lipid features, matching Boolean state labels,
    and the first frame excluded from training. The module-scoped fixture
    lets all three tests reuse the same feature calculation.
    """
    # Pair each truth row with its residue ID before comparing with DomHMM.
    with np.load(STEM.with_name(f"{STEM.name}_truth.npz"), allow_pickle=False) as t:
        ordered_by_resid = dict(zip(t["resid"], t["ordered"], strict=True))
        train_stop = int(t["train_stop"])

    # Keep any MDAnalysis trajectory cache out of the repository.
    xtc = tmp_path_factory.mktemp("dppc") / f"{STEM.name}.xtc"
    copyfile(STEM.with_suffix(".xtc"), xtc)
    universe = mda.Universe(str(STEM.with_suffix(".pdb")), str(xtc))
    try:
        model = domhmm.PropertyCalculation(
            universe_or_atomgroup=universe,
            membrane_select="resname DPPC",
            leaflet_select=["chainID A and name PO4", "chainID B and name PO4"],
            heads={"DPPC": "PO4"},
            tails={"DPPC": [[f"C{i}{tail}" for i in range(1, 5)] for tail in "BA"]},
            seed=42,
            result_plots=False,
            parallel_clustering=False,
        )

        # The normal conclusion fits the whole trajectory and runs spatial
        # analysis. Do only feature preparation here so the HMM test can
        # control the train/test split. Neither Getis–Ord nor clustering runs.
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(model, "_conclude", model.prepare_train_data)
            model.run(verbose=False)

        resids, features, *_ = model.results["train_data_per_type"]["DPPC"]
    finally:
        universe.trajectory.close()

    # Reorder the truth to match DomHMM's lipid rows. Both arrays now share
    # the first two axes: lipid, then frame. True means ordered.
    ordered = np.stack([ordered_by_resid[r] for r in resids]).astype(bool)
    assert features.shape == (*ordered.shape, 3)
    return model, features, ordered, train_stop


def test_packing_and_tail_order_change(dppc_data):
    """Check that the two known states differ in APL and in both tails.

    The expected values come from the benchmark geometries. Checking both
    tails catches a trajectory where the box changes but the lipid shape
    accidentally stays fixed.
    """
    _, features, ordered, _ = dppc_data
    # DomHMM orders the features as APL, Scc of tail B, Scc of tail A.
    for mask, apl, scc in [
        (ordered, 50.0, [0.777, 0.847]),
        (~ordered, 64.0, [-0.096, 0.518]),
    ]:
        mean = features[mask].mean(axis=0)
        np.testing.assert_allclose(mean[0], apl, atol=0.05, rtol=0)
        np.testing.assert_allclose(mean[1:], scc, atol=0.02, rtol=0)


@pytest.mark.parametrize("use_apl", [True, False], ids=["apl-and-scc", "scc-only"])
def test_hmm_recovers_held_out_states(dppc_data, use_apl):
    """Check held-out state recovery and learned transition probabilities.

    Run once with APL plus both Scc features and once with Scc only.
    This is a recovery test, not a test that an HMM beats a framewise model.
    """
    model, features, ordered, stop = dppc_data
    if not use_apl:
        features = features[:, :, 1:]  # Can tail order alone recover the labels?
    # Split by time: frames 0–599 train both models; frames 600–999
    # are used only for decoding and scoring.
    train, test = features[:, :stop], features[:, stop:]
    n_lipids, test_frames, n_features = test.shape
    # The GMM supplies starting means and covariances. Flattening is fine
    # for the GMM because it treats observations independently.
    gmm = GaussianMixture(
        n_components=2, covariance_type="full", n_init=5, random_state=42,
    ).fit(train.reshape(-1, n_features))
    # Pass 3D data to fit_hmm so it sees a separate time sequence per lipid.
    # init_params="st" preserves the GMM means/covariances at initialization;
    # params="stmc" allows all four parameter groups to update during training.
    hmm = model.fit_hmm(
        train, gmm,
        dict(covariance_type="full", init_params="st", params="stmc",
             random_state=42),
        n_repeats=1,
    )

    # Map each raw HMM state ID to 0 (disordered) or 1 (ordered), without
    # looking at the held-out labels. Applying the helper to [0, 1] instead
    # of the full predictions gives us the mapping itself.
    raw_states = np.arange(hmm.n_components)
    if use_apl:
        labels_by_state = hmm_diff_checker(hmm.means_, raw_states)
    else:
        # The helper expects APL in column 0. With only Scc features,
        # the component with the higher mean tail order is ordered.
        ordered_state = hmm.means_.mean(axis=1).argmax()
        labels_by_state = (raw_states == ordered_state).astype(int)

    # Reorder the transition matrix from raw IDs to [disordered, ordered].
    state_order = np.argsort(labels_by_state)

    # All lipids switch together, so there is only one independent state
    # sequence. Count its actual training transitions and normalize each
    # row. Compare with the realized rates, not the nominal 5% switch rate.
    state = ordered[0, :stop].astype(int)
    counts = np.zeros((2, 2), dtype=int)
    np.add.at(counts, (state[:-1], state[1:]), 1)
    np.testing.assert_allclose(
        hmm.transmat_[np.ix_(state_order, state_order)],
        counts / counts.sum(axis=1, keepdims=True),
        atol=0.01, rtol=0,
    )

    # The held-out window does not start at frame 0, where every lipid is
    # ordered. Decode it with the stationary start distribution implied
    # by the fitted transition matrix. No held-out labels are used here.
    p01, p10 = hmm.transmat_[0, 1], hmm.transmat_[1, 0]
    hmm.startprob_ = np.array([p10, p01]) / (p01 + p10)
    # Flatten the observations for hmmlearn, but tell it where each
    # lipid sequence ends so it never sees a transition between lipids.
    raw_predicted = hmm.predict(
        test.reshape(-1, n_features),
        lengths=np.full(n_lipids, test_frames, dtype=int),  # one sequence per lipid
    ).reshape(n_lipids, test_frames)
    predicted = labels_by_state[raw_predicted]

    # Score the two states separately so that good recovery of one state
    # cannot hide poor recovery of the other.
    expected = ordered[:, stop:]
    for state in (False, True):
        mask = expected == state
        assert np.mean(predicted[mask] == expected[mask]) >= 0.99

