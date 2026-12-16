"""Test Getis–Ord and clustering on one- and four-patch synthetic bilayers.

The fixture labels are inputs, not HMM predictions. For every frame and
leaflet, the test checks that DomHMM recovers the exact true patch memberships.
"""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

import domhmm


N_FRAMES = 100
SPATIAL_SEED = 42
COMPOSITIONS = (25, 50, 60, 75)

HEADS = {"DPPC": "PO4", "DIPC": "PO4"}
TAILS = {
    "DPPC": [
        ["C1B", "C2B", "C3B", "C4B"],
        ["C1A", "C2A", "C3A", "C4A"],
    ],
    "DIPC": [
        ["C1B", "D2B", "D3B", "C4B"],
        ["C1A", "D2A", "D3A", "C4A"],
    ],
}


def synthetic_root(dir_) -> Path:
    """Return the directory containing a set of synthetic trajectories."""
    return Path(__file__).resolve().parent / "data" / "SyntheticExamples" / dir_


def read_truth(stem, n_patches):
    """Read the fixed order labels and patch membership for each residue."""
    path = stem.with_name(f"{stem.name}_truth.npz")
    with np.load(path, allow_pickle=False) as truth:
        resids = truth["resid"]
        leaflets = truth["leaflet"]
        ordered = truth["ordered"]

        # In a single-circle fixture, all ordered residues belong to patch 1.
        # The four-circle fixtures store explicit patch numbers. Zero is DIPC.
        if n_patches == 1:
            patch_ids = ordered.astype(int)
        else:
            patch_ids = truth["domain_id"]

    assert resids.ndim == 1 and resids.shape == leaflets.shape == ordered.shape == patch_ids.shape
    assert len(np.unique(resids)) == len(resids), f"Duplicate residue IDs in {path}"
    assert set(leaflets) == {0, 1}, f"Expected two leaflets in {path}"
    assert set(patch_ids) == set(range(n_patches + 1)), f"Unexpected patch IDs in {path}"
    np.testing.assert_array_equal(ordered, patch_ids > 0)

    return resids, leaflets, ordered, patch_ids


def use_known_labels(model, ordered_by_resid):
    """Supply order labels by residue ID, then run the two spatial steps."""
    assigned = []
    for lipid, (resids, *_) in model.results["train_data_per_type"].items():
        ordered = np.array([ordered_by_resid[resid] for resid in resids], dtype=int)
        # A patch can move across the box, but each lipid keeps its label.
        model.results["HMM_Pred"][lipid] = np.repeat(
            ordered[:, None], model.n_frames, axis=1
        )
        assigned.extend(resids)

    # Every fixture residue must have been assigned exactly once.
    assert sorted(assigned) == sorted(ordered_by_resid)

    # Use the same permutation seed for every test case.
    model._rng = np.random.default_rng(SPATIAL_SEED)
    model.getis_ord()
    model.result_clustering_parallel()


def run_spatial_clustering(stem, ordered_by_resid, monkeypatch):
    """Prepare a fresh trajectory and cluster it without fitting a GMM or HMM."""
    universe = mda.Universe(
        str(stem.with_suffix(".pdb")), str(stem.with_suffix(".xtc"))
    )
    model = domhmm.PropertyCalculation(
        universe_or_atomgroup=universe,
        membrane_select="resname DPPC DIPC",
        leaflet_select=["chainID A and name PO4", "chainID B and name PO4"],
        heads=HEADS,
        tails=TAILS,
        use_average_getis_ord=True,
        frac=0.2,
        parallel_clustering=True,
        result_plots=False,
        seed=SPATIAL_SEED,
        verbose=False,
    )

    # run() still computes the per-frame geometry and Voronoi weights.
    # Replace the final step on this model only: prepare the residue
    # indices for label assignment, but do not enter the fitting pipeline.
    monkeypatch.setattr(model, "_conclude", model.prepare_train_data)
    model.run(verbose=False)

    assert model.n_frames == N_FRAMES
    use_known_labels(model, ordered_by_resid)
    return model.results["Clustering"]


def assert_leaflet_clusters(frames, expected, context):
    """Check exact memberships, independent of cluster and residue order."""
    assert all(expected), f"{context}: missing patch in ground truth"
    assert set(frames) == set(range(N_FRAMES)), f"{context}: wrong frame indices"

    for frame, clusters in frames.items():
        # Sort rather than convert to sets so duplicate IDs still fail.
        actual = sorted(tuple(sorted(cluster)) for cluster in clusters)
        assert actual == expected, (
            f"{context}, frame {frame}: incorrect cluster memberships "
            f"(expected sizes {sorted(map(len, expected))}, "
            f"got {sorted(map(len, actual))})"
        )


@pytest.mark.parametrize("composition", COMPOSITIONS, ids=lambda c: f"DPPC{c}")
@pytest.mark.parametrize(
    "directory, prefix, n_patches",
    [
        pytest.param(
            "DomHMM_circles_DPPC25_50_60_75_jitter010", "circle", 1, id="single"
        ),
        pytest.param(
            "DomHMM_four_circles_DPPC25_50_60_75_jitter010",
            "four_circles", 4, id="four",
        ),
    ],
)
def test_synthetic_circle_clustering(directory, prefix, n_patches, composition, monkeypatch):
    stem = synthetic_root(directory) / "trajectory" / f"{prefix}_DPPC{composition}_jitter010"
    resids, leaflets, ordered, patch_ids = read_truth(stem, n_patches)

    ordered_by_resid = dict(zip(resids, ordered, strict=True))
    clustering = run_spatial_clustering(stem, ordered_by_resid, monkeypatch)

    for leaflet in (0, 1):
        in_leaflet = leaflets == leaflet
        expected = sorted(
            tuple(sorted(resids[in_leaflet & (patch_ids == patch)]))
            for patch in range(1, n_patches + 1)
        )
        context = f"DPPC{composition}, {n_patches} patch(es), leaflet {leaflet}"
        assert_leaflet_clusters(clustering[str(leaflet)], expected, context)

