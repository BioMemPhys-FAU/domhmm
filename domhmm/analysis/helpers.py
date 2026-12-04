"""
Helper functions of DomHMM: periodic centering, HMM state ordering, residue index lookup and the leaflet step
functions. The leaflet step functions take a PropertyCalculation object as self and are used as its methods.
"""
from MDAnalysis.lib.distances import minimize_vectors
import numpy as np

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
        # State 0 has lower APL then state 1
        return np.abs(prediction_results - 1)
    return prediction_results

def get_residue_idx(resids_index_map, resids):
    """
    Checks resids index map (lookup table) to return corresponding indexes to use in DomHMM result section.

    Parameters
    ----------
    resids_index_map: dict
        Lookup table where each residue id's index in self.membrane_unique_resids is kepts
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
    self.universe.trajectory[self.start:self.stop:self.step][step]

    for res in self.unique_resnames:
        indx = np.where(self.membrane.residues[leaflet_assignment_mask].resnames == res)[0]
        if len(indx) != 0:
            indexes[res] = indx
            if res in self.heads.keys():
                positions[res] = (
                        self.membrane.residues[leaflet_assignment_mask].atoms & self.universe.select_atoms(
                    f"resname {res} and name {self.heads[res]}")).positions
            else:
                positions[res] = (
                        self.membrane.residues[leaflet_assignment_mask].atoms & self.universe.select_atoms(
                    f"resname {res} and name {self.sterol_heads[res]}")).positions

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
        for i in range(0, len(leaflet_index)):
            result_map[leaflet_index[i]] = self.index_resid_map[sys_index[i]]
    return result_map
