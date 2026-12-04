"""
Check functions of DomHMM for the user inputs (seed, leaflet update rates, simulation box, head group atoms, manual
leaflets) and for the leaflet assignment. Functions with self take a LeafletAnalysisBase object and are used as its
methods.
"""
import logging

import numpy as np

from . import helpers

log = logging.getLogger(__name__)


def check_seed(seed):
    """
    Check that the seed is None or an integer between 0 and 2**32 - 1. If it is None, draw a new
    seed from the operating system's entropy source, so that every run has a known seed.
    """
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1)[0])
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) \
            or not 0 <= seed < 2 ** 32:
        raise ValueError(f"'seed' must be None or an integer between 0 and 2**32 - 1, but {seed!r} was given.")
    return int(seed)


def check_rate(rate, name, allow_none):
    """
    Check that a leaflet update rate is a positive integer (or None, if allowed).
    """
    if rate is None and allow_none:
        return None
    if isinstance(rate, (bool, np.bool_)) or not isinstance(rate, (int, np.integer)) or rate < 1:
        allowed = "None or a positive integer" if allow_none else "a positive integer"
        raise ValueError(f"'{name}' must be {allowed} (number of analysed frames between two leaflet "
                         f"assignment updates), but {rate!r} was given.")
    return int(rate)


def check_box(dimensions, tolerance=1e-2):
    """
    Check that the simulation box is rectangular. The area per lipid calculation constructs the periodic images
    in the xy-plane from the box lengths only and gives wrong results for triclinic boxes.

    Parameters
    ----------
    dimensions : numpy.ndarray or None
        Box dimensions [lx, ly, lz, alpha, beta, gamma]
    tolerance : float
        Allowed deviation of the box angles from 90 degrees
    """
    if dimensions is None:
        raise ValueError("The trajectory does not contain box dimensions, which are required by DomHMM.")
    angles = np.asarray(dimensions[3:6], dtype=np.float64)
    if np.any(np.abs(angles - 90.0) > tolerance):
        raise ValueError(f"DomHMM requires a rectangular (orthorhombic) simulation box, but the box angles are "
                         f"{np.round(angles, 3).tolist()}. Triclinic boxes are not supported.")


def check_head_atoms(self):
    """
    Check that 'heads' and 'sterol_heads' select exactly one atom for every residue of the membrane. The position
    of this atom represents the lipid in the area per lipid calculation.
    """
    for parameter, head_dict in (("heads", self.heads), ("sterol_heads", self.sterol_heads)):
        for resname, head in head_dict.items():
            residues = self.membrane.select_atoms(f"resname {resname}").residues
            if len(residues) == 0:
                continue
            atoms = residues.atoms.select_atoms(f"name {head}")
            counts = np.bincount(np.searchsorted(residues.resindices, atoms.resindices),
                                 minlength=len(residues))
            if np.any(counts != 1):
                raise ValueError(
                    f"'{parameter}' must select exactly one atom per residue, but '{head}' selects between "
                    f"{counts.min()} and {counts.max()} atoms per {resname} residue. Please provide the name of a "
                    f"single head group atom (e.g., the phosphate atom or bead).")


def check_manual_leaflets(self, leaflet_selection):
    """
    Check that manually provided leaflets contain only the head group atoms defined in 'heads', with one atom per
    lipid.
    """
    select_str = " or ".join(f"(resname {resname} and name {head})" for resname, head in self.heads.items())
    head_atoms = self.universe.select_atoms(select_str) if select_str else self.universe.atoms[:0]
    for key, leaflet in leaflet_selection.items():
        if len(leaflet) == 0:
            raise ValueError(f"Leaflet '{key}' of 'leaflet_select' is empty.")
        n_other = len(leaflet - head_atoms)
        if n_other or len(leaflet.residues) != len(leaflet):
            raise ValueError(
                f"Leaflet '{key}' of 'leaflet_select' must contain only the head group atoms defined in 'heads' "
                f"(one atom per lipid), but it contains {len(leaflet)} atoms of {len(leaflet.residues)} residues "
                f"({n_other} of them are not head group atoms). Please select, e.g., 'name PO4 and ...'.")


def check_leaflet_assignment(self, leaflet_selection):
    """
    Count head groups that lie on the wrong side of the bilayer midplane and log a warning if there are any.
    Such lipids indicate a wrong assignment (e.g., due to pores, flip-flop, strong undulations, or an unsuitable
    LeafletFinder cutoff).

    Parameters
    ----------
    leaflet_selection : dict
        Dictionary with AtomGroups of the upper ("0") and lower ("1") leaflet

    Returns
    -------
    n_wrong : int
        Number of head groups on the wrong side of the midplane
    """
    upper, lower = leaflet_selection["0"], leaflet_selection["1"]
    dz = helpers.leaflet_separation(leaflet_selection)
    midplane = helpers.leaflet_z_center(lower) + 0.5 * dz
    lz = helpers.z_period(upper)

    def rel_z(ag):
        d = ag.positions[:, 2] - midplane
        if lz is not None:
            d -= lz * np.round(d / lz)
        return d

    n_wrong = int(np.sum(rel_z(upper) < 0) + np.sum(rel_z(lower) > 0))
    if dz < 0 or n_wrong > 0:
        log.warning(
            "Frame %d: leaflet assignment may be wrong. Leaflet '0' (upper) lies "
            "%.1f A above leaflet '1' (lower) and %d head group(s) lie on the wrong side of the "
            "bilayer midplane. Check 'leaflet_kwargs' or provide the leaflets via 'leaflet_select'.",
            self.universe.trajectory.ts.frame, dz, n_wrong)
    return n_wrong
