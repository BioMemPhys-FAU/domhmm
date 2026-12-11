"""Regression checks for the four synthetic DomHMM circles.

Put this file next to SyntheticExamples/, or set DOMHMM_SYNTHETIC_ROOT
to the absolute path of that directory. Run:
    python -m pytest -v test_synthetic_circles.py

SyntheticExamples/ should contain the four update_10_12_<mol%>/results.pkl
files and the extracted benchmark archives. Only load pickles you trust.

"fitted" checks saved fitted results; it does not refit the HMM.
"known" replaces the fitted labels and reruns Getis–Ord and clustering.
Both modes use the same scoring code; only the expectations change.
"""
import os
import pickle
from pathlib import Path

import numpy as np
import pytest


N_FRAMES = 100
SPATIAL_SEED = 42

# One (lower, upper) bound per leaflet, in order 0, 1.
FITTED_DOMAIN_BOUNDS = {
    25: ((1, 2), (1, 3)),
    50: ((1, 3), (1, 3)),
    60: ((1, 1), (1, 1)),
    75: ((0, 1), (0, 1)),
}
FITTED_MINIMUMS = (0.80, 0.80, 0.85)
KNOWN_MINIMUMS = (1.0, 1.0, 1.0)


def run_domhmm(frac, path):
    path2xtc = f"{path}/circle_DPPC{frac}_jitter010.xtc"
    path2tpr = f"{path}/circle_DPPC{frac}_jitter010.pdb"

    uni = mda.Universe(path2tpr, path2xtc)

    membrane_select = "resname DPPC DIPC"

    heads = {
        "DPPC": "PO4",
        "DIPC": "PO4"
    }

    tails = {
        "DPPC": [
            ["C1B", "C2B", "C3B", "C4B"],
            ["C1A", "C2A", "C3A", "C4A"]
        ],
        "DIPC": [
            ["C1B", "D2B", "D3B", "C4B"],
            ["C1A", "D2A", "D3A", "C4A"]
        ]
    }

    model = domhmm.PropertyCalculation(
        universe_or_atomgroup=uni,
        seed=42,
        membrane_select=membrane_select,
        leaflet_select=[
            "chainID A and name PO4",
            "chainID B and name PO4"
        ],
        heads=heads,
        tails=tails,
        parallel_clustering=False,
        use_average_getis_ord=True,
        frac=0.2,
        gmm_kwargs={
            "tol": 1E-4,
            "init_params": "k-means++",
            "verbose": 0,
            "max_iter": 10000,
            "n_init": 5,
            "warm_start": False,
            "covariance_type": "full"
        },
        hmm_kwargs={
            "verbose": False,
            "tol": 1E-6,
            "n_iter": 2000,
            "algorithm": "viterbi",
            "covariance_type": "full",
            "init_params": "st",
            "params": "stmc"
        },
        verbose=True,
        result_plots=True
    )

    model.run(verbose=True)

    return model


def synthetic_root():
    default = Path(__file__).resolve().parent / "SyntheticExamples/trajectory"
    return Path(os.environ.get("DOMHMM_SYNTHETIC_ROOT", default)).expanduser().resolve()


def read_truth(root, composition):
    filename = f"circle_DPPC{composition}_jitter010_truth.npz"
    archives = [root / "DomHMM_circles_DPPC25_50_60_jitter010"]
    if composition == 75:
        # The 75% benchmark was delivered in a separate archive. It can
        # also be copied into the common trajectory folder.
        archives.append(root / "DomHMM_circle_DPPC75_jitter010")
    candidates = [folder / "trajectory" / filename for folder in archives]
    for path in candidates:
        if path.is_file():
            with np.load(path, allow_pickle=False) as truth:
                resids = truth["resid"]
                leaflets = truth["leaflet"]
                ordered = truth["ordered"]
            assert resids.ndim == 1 and leaflets.shape == ordered.shape == resids.shape
            assert np.unique(resids).size == resids.size, f"Duplicate residue IDs in {path}"
            assert set(leaflets) == {0, 1}, f"Expected two leaflets in {path}"
            assert np.isin(ordered, (0, 1)).all(), f"Non-binary order labels in {path}"
            return resids, leaflets, ordered.astype(bool)

    pytest.fail("Missing ground truth. Checked: " + ", ".join(map(str, candidates)))


def use_known_labels(model, ordered_by_resid):
    seen = set()
    for lipid, (resids, *_rest) in model.results["train_data_per_type"].items():
        ids = list(resids)
        assert len(set(ids)) == len(ids), f"Duplicate training residue IDs for {lipid}"
        assert not (seen & set(ids)), f"Overlapping training residue IDs for {lipid}"
        assert set(ids) <= ordered_by_resid.keys(), f"Unknown training residue IDs for {lipid}"
        seen.update(ids)
        ordered = np.array([ordered_by_resid[resid] for resid in ids], dtype=int)
        model.results["HMM_Pred"][lipid] = np.repeat(
            ordered[:, None], model.n_frames, axis=1
        )
    assert seen == ordered_by_resid.keys(), "Training data omit some fixture lipids"

    # Isolate the shuffle from how many RNG draws the GMM and HMM used.
    model._rng = np.random.default_rng(SPATIAL_SEED)
    model.getis_ord()
    model.result_clustering_parallel()


def assert_leaflet(frames, dppc_ids, dipc_ids, *, bounds, minima, context):
    assert set(frames) == set(range(N_FRAMES)), f"{context}: wrong frame indices"
    assert dppc_ids and dipc_ids, f"{context}: missing DPPC or DIPC in the fixture"
    valid_ids = dppc_ids | dipc_ids
    lo, hi = bounds
    recovery, exclusion, purity = [], [], []

    for frame in range(N_FRAMES):
        clusters = frames[frame]
        where = f"{context}, frame {frame}"
        assert lo <= len(clusters) <= hi, (
            f"{where}: got {len(clusters)} domains; expected [{lo}, {hi}]"
        )

        # Count each lipid once. A duplicate is a test failure, not
        # something to silently remove from the count.
        ids = [resid for cluster in clusters for resid in cluster]
        members = set(ids)
        assert len(ids) == len(members), f"{where}: duplicate cluster residue IDs"
        unexpected = members - valid_ids
        assert not unexpected, f"{where}: unknown or wrong-leaflet IDs: {sorted(unexpected)}"

        n_dppc = len(members & dppc_ids)
        n_dipc = len(members & dipc_ids)
        recovery.append(n_dppc / len(dppc_ids))  # Keep zero on an empty frame.
        exclusion.append(1 - n_dipc / len(dipc_ids))
        if members:
            # Empty frames have undefined purity. DIPC-only frames are
            # nonempty and must count as zero purity.
            purity.append(n_dppc / len(members))

    assert purity, f"{context}: no clusters in any frame"
    for name, values, minimum in zip(
        ("DPPC recovery", "DIPC exclusion", "DPPC purity"),
        (recovery, exclusion, purity),
        minima,
        strict=True,
    ):
        score = float(np.mean(values))
        assert score >= minimum, (
            f"{context}: mean {name} {score:.2%} is below {minimum:.2%}"
        )


@pytest.mark.parametrize("composition", tuple(FITTED_DOMAIN_BOUNDS), ids=lambda c: f"DPPC{c}")
@pytest.mark.parametrize("mode", ("fitted", "known"))
def test_synthetic_circle(composition, mode, monkeypatch):
    root = synthetic_root()
    resids, leaflets, ordered = read_truth(root, composition)
    pickle_path = root / f"update_10_12_{composition}" / "results.pkl"
    assert pickle_path.is_file(), f"Missing trusted DomHMM model: {pickle_path}"

    # Older pickles contain relative XTC paths from the original run
    # directory. Resolve the pickle location before temporarily entering
    # that directory. Pytest restores the starting directory on exit.
    with monkeypatch.context() as legacy_paths:
        legacy_paths.chdir(pickle_path.parent)
        with pickle_path.open("rb") as f:
            model = pickle.load(f)
        assert model.n_frames == N_FRAMES
        if mode == "known":
            use_known_labels(model, dict(zip(resids, ordered, strict=True)))
        clustering = model.results["Clustering"]

    minima = KNOWN_MINIMUMS if mode == "known" else FITTED_MINIMUMS
    for leaflet in (0, 1):
        in_leaflet = leaflets == leaflet
        # In these fixtures all DPPC are ordered and all DIPC disordered.
        dppc_ids = set(resids[in_leaflet & ordered])
        dipc_ids = set(resids[in_leaflet & ~ordered])
        bounds = (1, 1) if mode == "known" else FITTED_DOMAIN_BOUNDS[composition][leaflet]
        assert_leaflet(
            clustering[str(leaflet)],
            dppc_ids,
            dipc_ids,
            bounds=bounds,
            minima=minima,
