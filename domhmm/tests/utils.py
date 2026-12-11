"""
Shared helpers for the DomHMM test suite: test system files, universe creation and default inputs.
"""
import os

import MDAnalysis as mda

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TPR_FILE = os.path.join(DATA_DIR, "mem.tpr")
XTC_FILE = os.path.join(DATA_DIR, "md_center_mol_last2mus.xtc")
# Fixed seed for all tests, so that every test run trains the same models and finds the same domains
TEST_SEED = 2024


def make_universe(*transformations):
    """
    Fresh MDA universe of the coarse-grained test membrane, optionally with on-the-fly transformations
    """
    uni = mda.Universe(TPR_FILE, XTC_FILE)
    if transformations:
        uni.trajectory.add_transformations(*transformations)
    return uni


def default_inputs():
    """
    General inputs shared by LeafletAnalysisBase and PropertyCalculation tests.
    A new dictionary is returned on every call, so tests can modify it freely.
    """
    return {"seed": TEST_SEED,
            "membrane_select": "resname DPPC DIPC CHOL",
            "heads": {"DPPC": "PO4",
                      "DIPC": "PO4"},
            "tails": {"DPPC": [["C1B", "C2B", "C3B", "C4B"], ["C1A", "C2A", "C3A", "C4A"]],
                      "DIPC": [["C1B", "D2B", "D3B", "C4B"], ["C1A", "D2A", "D3A", "C4A"]]},
            "sterol_heads": {"CHOL": "ROH"},
            "sterol_tails": {"CHOL": ["ROH", "C1"]}}

def mirror_z(ts):
    ts.positions[:, 2] = ts.dimensions[2] - ts.positions[:, 2]
    return ts

def shift_z(dz):
    def transform(ts):
        ts.positions[:, 2] = (ts.positions[:, 2] + dz) % ts.dimensions[2]
        return ts
    return transform


def lattice_result(domain, nx=10, ny=10, spacing=8.0, resnames=None, order_state=None, times=None):
    """
    Synthetic DomHMMResult of a bilayer with lipids on a square lattice (nx * ny lipids per leaflet, area per lipid
    spacing²) and the given domain labels. Lipids 0..nx*ny-1 form the upper leaflet, the others the lower leaflet, and
    lipid k of each leaflet sits at grid point (k // ny, k % ny). The weight matrices are calculated with DomHMM's
    Voronoi functions, so all quantities derived from them have analytically known values.

    Parameters
    ----------
    domain : numpy.ndarray
        Domain labels, shape (2 * nx * ny, n_frames), -1 outside of domains
    """
    # pylint: disable=import-outside-toplevel,too-many-arguments,too-many-locals,too-many-positional-arguments
    import numpy as np
    from scipy.sparse import csr_array

    from ..analysis import DomHMMResult, algorithms

    domain = np.asarray(domain, dtype=np.int32)
    n = nx * ny
    n_frames = domain.shape[1]
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * spacing, (np.arange(ny) + 0.5) * spacing, indexing="ij")
    xy = np.column_stack((gx.ravel(), gy.ravel()))
    box = np.array([nx * spacing, ny * spacing, 100.0, 90.0, 90.0, 90.0])
    vor, apl, pbc_idx = algorithms.area_per_lipid_vor(coor_xy=xy, boxdim=box[:3], frac=0.5)
    weights = algorithms.calc_weight_matrix(vor, pbc_idx=pbc_idx, coor_xy=xy)
    w_ii = weights.sum(1) / np.sum(weights > 1e-5, axis=1)
    weights[np.arange(n), np.arange(n)] = w_ii

    positions = np.zeros((2 * n, n_frames, 3), dtype=np.float32)
    positions[:n, :, :2] = xy[:, None]
    positions[n:, :, :2] = xy[:, None]
    positions[:n, :, 2] = 70.0
    positions[n:, :, 2] = 30.0
    leaflet = np.repeat(np.array([0] * n + [1] * n, dtype=np.int8)[:, None], n_frames, axis=1)
    resnames = np.array(["LIPA"] * (2 * n) if resnames is None else resnames, dtype=object)
    order_state = (domain >= 0).astype(np.int8) if order_state is None else np.asarray(order_state, dtype=np.int8)
    return DomHMMResult(
        resids=np.arange(1, 2 * n + 1), resnames=resnames, head_names=np.array(["P"] * (2 * n), dtype=object),
        sterols=[], frames=np.arange(n_frames), times=np.arange(n_frames) * 100.0 if times is None else times,
        box=np.repeat(box[None].astype(np.float32), n_frames, axis=0), leaflet=leaflet, order_state=order_state,
        domain=domain, area_per_lipid=np.repeat(np.concatenate((apl, apl))[:, None], n_frames, axis=1),
        scc=np.full((2 * n, n_frames, 2), 0.5, dtype=np.float32), getis_ord=np.zeros((2 * n, n_frames)),
        self_influence=np.repeat(np.concatenate((w_ii, w_ii))[:, None], n_frames, axis=1), positions=positions,
        weights=[[csr_array(weights), csr_array(weights)] for _ in range(n_frames)],
        significance={0: {"z_a": -1.0, "z1_a": 1.0}, 1: {"z_a": -1.0, "z1_a": 1.0}})


def lattice_index(i, j, ny=10, leaflet=0, nx=10):
    """
    Lipid index of grid point (i, j) of the lattice_result
    """
    return leaflet * nx * ny + (i % nx) * ny + (j % ny)
