"""
Helper functions of DomHMM: periodic centering, HMM state ordering, residue index lookup, leaflet geometry along z,
the leaflet step functions and the clustering task of one frame and leaflet. The leaflet step functions take a
PropertyCalculation object as self and are used as its methods.
"""
import numpy as np
from MDAnalysis.lib.distances import minimize_vectors
from MDAnalysis.lib.mdamath import triclinic_vectors

from . import algorithms


def pbc_center(atomgroup):
    """
    Geometric center of an AtomGroup that is robust against molecules broken across periodic boundaries.
    """
    pos = atomgroup.positions
    box = atomgroup.dimensions
    if len(pos) < 2 or box is None or not np.all(box[:3] > 0):
        return pos.mean(axis=0)
    steps = minimize_vectors(np.diff(pos, axis=0), box)
    whole = np.vstack((pos[:1], pos[0] + np.cumsum(steps, axis=0)))
    return whole.mean(axis=0)


def hmm_diff_checker(means, prediction_results):
    """
    Checks if prediction assignments correct with respect to means. Since HMM is unsupervised, model can assign 0 to
    ordered domains and 1 to disordered domains. In these cases needs to be changed to vice versa.

    Parameters
    ----------
    means : np.ndarray
        Table of model which contains means of area per lipid and order parameters
    prediction_results: np.ndarray
        Initial prediction results which is 1s and 0s

    Returns
    -------
    prediction_results : np.ndarray
        Same or flipped prediction results with respect to means table
    """
    diff_percents = (means[1, 0] - means[0, 0]) / means[0, 0]
    if diff_percents > 0.0:
        # State 0 has lower APL than state 1
        return np.abs(prediction_results - 1)
    return prediction_results


def get_residue_idx(resids_index_map, resids):
    """
    Checks resids index map (lookup table) to return corresponding indexes to use in DomHMM result section.

    Parameters
    ----------
    resids_index_map: dict
        Lookup table where each residue id's index in self.membrane_unique_resids is kept
    resids: numpy.ndarray
        Residue id list for indexing

    Returns
    -------
    idx: numpy.ndarray
        Indexes in the same order with resids
    """
    idx = np.array([resids_index_map[resid] for resid in resids])
    return idx


def get_leaflet_step_order(self, leaflet, step):
    """
    Receive residue's order state with respect to the leaflet

    Parameters
    ----------
    self : PropertyCalculation
        Analysis object after run(), used as method of PropertyCalculation
    leaflet : int
        leaflet index
    step: int
        step index

    Returns
    -------
    order_states : numpy.ndarray
        Numpy array contains order state results of the leaflet at step in order of system's residues
    """

    # Init two empty lists for ...
    temp = []  # ... order states prediction
    idxs = []  # ... indices of lipids

    # Iterate over lipids
    for res, data in self.results.train_data_per_type.items():
        # Get indices from resids (e.g. resid 1, is index 0)
        idx = get_residue_idx(self.resids_index_map, data[0])

        # Store the indices of the residues in the current leaflet at the current step
        idxs.append(idx[self.leaflet_assignment[idx, step] == leaflet])

        # Get the predicted HMM order states for the residues in the current leaflet at the current step
        temp.append(self.results["HMM_Pred"][res][:, step][self.leaflet_assignment[idx, step] == leaflet])

    # Sort the obtained indices
    sorted_idxs = np.argsort(np.concatenate(idxs))

    # It is not always the case that the lipid order is equal (e.g., depending on resids of cholesterol for
    # example). Here the order states are sorted so that they correspond to the resids in the leaflet selection
    # -> With that they should fit to the order of the lipids in the weight matrix
    order_states = np.concatenate(temp)[sorted_idxs]

    return order_states


def get_leaflet_step_order_index(self, leaflet, step):
    """
    Receive residue's indexes and positions for a specific leaflet at any frame of the trajectory.

    Parameters
    ----------
    self : PropertyCalculation
        Analysis object after run(), used as method of PropertyCalculation
    leaflet : int
        leaflet index
    step: int
        step index

    Returns
    -------
    indexes : dict
        dictionary contains numpy.arrays containing residue's indexes for each unique residue type
    positions : dict
        dictionary contains numpy.arrays containing residue's positions for each unique residue type
    """

    leaflet_assignment_step = self.leaflet_assignment[:, step]
    leaflet_assignment_mask = leaflet_assignment_step == leaflet

    indexes = {}
    positions = {}

    # Go to correct frame of the trajectory
    _ = self.universe.trajectory[self.start:self.stop:self.step][step]

    for res in self.unique_resnames:
        indx = np.where(self.membrane.residues[leaflet_assignment_mask].resnames == res)[0]
        if len(indx) != 0:
            indexes[res] = indx
            head = self.heads[res] if res in self.heads else self.sterol_heads[res]
            positions[res] = (self.membrane.residues[leaflet_assignment_mask].atoms
                              & self.universe.select_atoms(f"resname {res} and name {head}")).positions

    return indexes, positions


def get_leaflet_step_index_to_resid(self, leaflet, step):
    """
    Returns leaflet index to residue id map for a specific leaflet at specific frame of the trajectory

    Parameters
    ----------
    self : PropertyCalculation
        Analysis object after run(), used as method of PropertyCalculation
    leaflet : int
        leaflet index
    step: int
        step index

    Returns
    -------
    result_map : dict
        dictionary contains leaflet index of residue as key and residue id as value
    """
    leaflet_assignment_step = self.leaflet_assignment[:, step]
    leaflet_assignment_mask = leaflet_assignment_step == leaflet
    result_map = {}
    for resname in self.unique_resnames:
        sys_index = np.where(self.membrane.residues.resnames == resname)[0]
        sys_index = sys_index[leaflet_assignment_mask[sys_index]]
        leaflet_index = np.where(self.membrane.residues[leaflet_assignment_mask].resnames == resname)[0]
        for i, index in enumerate(leaflet_index):
            result_map[index] = self.index_resid_map[sys_index[i]]
    return result_map


def z_period(atomgroup):
    """
    Periodicity of the box along z (z-component of the third box vector), or None if no box is defined.
    """
    box = atomgroup.dimensions
    if box is None or not np.all(box[:3] > 0):
        return None
    return triclinic_vectors(box)[2, 2]


def leaflet_z_center(atomgroup):
    """
    Mean z-position of an AtomGroup that is robust against periodic boundary conditions (circular mean).

    Parameters
    ----------
    atomgroup : AtomGroup
        Head group atoms of one leaflet

    Returns
    -------
    z_center : float
        Mean z-position, mapped into [0, Lz)
    """
    z = atomgroup.positions[:, 2].astype(np.float64)
    lz = z_period(atomgroup)
    if lz is None:
        return z.mean()
    theta = 2 * np.pi * z / lz
    angle = np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())
    return (angle * lz / (2 * np.pi)) % lz


def leaflet_separation(leaflet_selection):
    """
    Signed z-distance between leaflet "0" and leaflet "1" (minimum image convention).
    Positive values mean that leaflet "0" is the upper leaflet. Valid as long as the distance between the
    leaflets is smaller than half the box length in z, which holds for any solvated bilayer.

    Parameters
    ----------
    leaflet_selection : dict
        Dictionary with AtomGroups of both leaflets with keys "0" and "1"

    Returns
    -------
    dz : float
        z_center("0") - z_center("1")
    """
    dz = leaflet_z_center(leaflet_selection["0"]) - leaflet_z_center(leaflet_selection["1"])
    lz = z_period(leaflet_selection["0"])
    if lz is not None:
        dz -= lz * np.round(dz / lz)
    return dz


def process_frame_leaflet(args):
    """
    Helper function to run clustering for a single (frame, leaflet) pair. It is a module-level function, so that
    joblib can send it to the worker processes of the parallel clustering.

    Parameters
    ----------
    args : tuple
        Frame index, leaflet index and a dictionary with the clustering inputs of this frame and leaflet
        ("weight_matrix_f", "g_star_i_f", "order_states_f", "w_ii_f", "z_score", "leaflet_index_resid_map",
        "frame_number")

    Returns
    -------
    result : tuple
        Leaflet index, frame number and the clusters as lists of residue ids
    """
    _, j, frame_data = args  # frame index (unused) and leaflet index

    core_lipids = algorithms.assign_core_lipids(
        weight_matrix_f=frame_data["weight_matrix_f"],
        g_star_i_f=frame_data["g_star_i_f"],
        order_states_f=frame_data["order_states_f"],
        w_ii_f=frame_data["w_ii_f"],
        z_score=frame_data["z_score"],
    )

    clusters = algorithms.hierarchical_clustering(
        weight_matrix_f=frame_data["weight_matrix_f"],
        w_ii_f=frame_data["w_ii_f"],
        core_lipids=core_lipids
    )

    frame_number = frame_data["frame_number"]
    leaflet_index_resid_map = frame_data["leaflet_index_resid_map"]
    cluster_result = [
        [leaflet_index_resid_map[leaflet_index] for leaflet_index in cluster]
        for cluster in clusters.values()
    ]

    return (j, frame_number, cluster_result)

def pack_valid_sequences(data):
    """
    Remove invalid observations while preserving individual
    contiguous lipid trajectories.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_lipids, n_frames, n_features).

    Returns
    -------
    X : np.ndarray
        Valid observations concatenated into a 2D array.
    lengths : list
        Length of each contiguous sequence of valid observations.
    valid : np.ndarray
        Boolean mask indicating valid observations in the
        original lipid trajectories.
    """

    # An observation is valid only if all its features are finite.
    # Shape: (n_lipids, n_frames)
    valid = np.isfinite(data).all(axis=-1)

    lengths = []

    # Treat each lipid trajectory independently.
    for mask in valid:

        # Add False at both ends of the trajectory to detect
        # sequences that start or end at the trajectory boundaries.
        padded = np.r_[False, mask, False]

        # Find transitions between valid and invalid observations.
        edges = np.flatnonzero(np.diff(padded))

        # Even entries mark the beginning of valid sequences.
        # Odd entries mark the end of valid sequences.
        starts = edges[::2]
        stops = edges[1::2]

        # Store the length of each uninterrupted valid sequence.
        lengths.extend((stops - starts).tolist())

    # Concatenate all valid observations in lipid-major order.
    X = data[valid]

    return X, lengths, valid

def predict_sterol_states(data, hmm):
    """
    Predict sterol order states while preserving individual
    contiguous observation sequences.
    """

    # Remove invalid observations and determine the lengths
    # of all uninterrupted valid trajectory segments.
    X, lengths, valid = pack_valid_sequences(data)

    # Initialize the prediction array with disordered states.
    # Invalid sterol observations (i.e., sterol lying flat in the membrane) retain the label 0.
    prediction = np.zeros(data.shape[:2], dtype=int)

    # Decode valid observations only.
    if len(X) > 0:

        # Viterbi decoding is performed independently
        # for each contiguous trajectory segment.
        states = hmm.predict(X, lengths=lengths)

        # Ensure that state 1 corresponds to the Gaussian
        # distribution with the lower mean area per lipid.
        states = hmm_diff_checker(hmm.means_, states)

        # Restore predictions at their original lipid
        # and trajectory-frame indices.
        prediction[valid] = states

    return prediction
