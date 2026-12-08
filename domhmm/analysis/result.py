"""
DomHMMResult --- :mod:`domhmm.analysis.result`
==============================================

This module contains the :class:`DomHMMResult` class, a self-contained container for the final results of a DomHMM
analysis.

All per-lipid quantities are stored as arrays of shape ``(n_lipids, n_frames)`` (one table indexed by lipid and frame).
Lipid ``i`` is the residue with residue ID ``resids[i]``, and frame ``t`` is the ``t``-th analysed frame, i.e.
trajectory frame ``frames[t]`` at simulation time ``times[t]``. The object does not reference the MDAnalysis universe or
any file. It can be pickled, moved to another machine and analysed there.
"""
import gzip
import pickle
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import MDAnalysis as mda
from MDAnalysis.coordinates.memory import MemoryReader
import numpy as np

from . import helpers

#: Label of lipids that are not part of an ordered domain
NO_DOMAIN = -1
#: Leaflet label of lipids that are excluded in a frame (sterols lying flat in the membrane)
EXCLUDED = -1
# Chain IDs of the pseudo-atoms in write_pdb, indexed by the leaflet (0, 1, -1)
LEAFLET_CHAINS = np.array(["U", "L", "X"])


@dataclass
class DomHMMResult:
    """
    Final results of a DomHMM analysis, independent of the MDAnalysis universe.

    Lipid-resolved data are arrays with the lipids along the first and the analysed frames along the second axis.
    A :class:`DomHMMResult` is created from a finished analysis with :meth:`PropertyCalculation.get_result()
    <domhmm.PropertyCalculation.get_result>` and can be saved with :meth:`save` and loaded with :meth:`load`.

    Attributes
    ----------
    resids : numpy.ndarray
        Residue IDs of the lipids, shape ``(n_lipids,)``, sorted in increasing order
    resnames : numpy.ndarray
        Residue names of the lipids, shape ``(n_lipids,)``
    head_names : numpy.ndarray
        Name of the head group atom that represents each lipid, shape ``(n_lipids,)``
    sterols : list of str
        Residue names that were treated as sterols
    frames : numpy.ndarray
        Trajectory frame numbers of the analysed frames, shape ``(n_frames,)``
    times : numpy.ndarray
        Simulation times of the analysed frames in ps, shape ``(n_frames,)``
    box : numpy.ndarray
        Box dimensions ``[lx, ly, lz, alpha, beta, gamma]`` of each analysed frame (Å, degrees), shape ``(n_frames, 6)``
    leaflet : numpy.ndarray
        Leaflet of each lipid in each frame (``int8``): ``0`` upper leaflet, ``1`` lower leaflet, ``-1`` excluded
        (sterol lying flat in the membrane)
    order_state : numpy.ndarray
        Order state predicted by the hidden Markov models (``int8``): ``1`` ordered, ``0`` disordered
    domain : numpy.ndarray or None
        Ordered domain of each lipid in each frame (``int32``). Domains are numbered separately for each frame and
        leaflet, starting with ``0`` for the largest domain. Lipids outside ordered domains are labelled ``-1``.
        ``None`` if the hierarchical clustering was not performed.
    area_per_lipid : numpy.ndarray
        Area per lipid in Å² (``float32``), NaN for excluded lipids
    scc : numpy.ndarray
        Average S\\ :sub:`CC` order parameter of each chain, shape ``(n_lipids, n_frames, n_chains)``. Chains a lipid
        does not have are NaN. For sterols, chain 0 holds the order parameter of the sterol.
    getis_ord : numpy.ndarray
        Getis-Ord statistic G*\\ :sub:`i` (``float32``), NaN for excluded lipids
    self_influence : numpy.ndarray
        Self-influence w\\ :sub:`ii` of each lipid in the Getis-Ord statistic (``float32``), NaN for excluded lipids
    positions : numpy.ndarray
        Position of the head group atom of each lipid in Å, shape ``(n_lipids, n_frames, 3)`` (``float32``), as stored
        in the trajectory (not unwrapped)
    weights : list
        Weight matrices ``w_ij = b_ij / d_ij`` of the Voronoi neighbours, one pair ``[upper, lower]`` of
        ``scipy.sparse.csr_array`` per frame. The rows and columns of leaflet ``l`` in frame ``t`` correspond to the
        lipids returned by :meth:`leaflet_members(t, l) <leaflet_members>`, the diagonal holds the self-influence.
    significance : dict
        Significance thresholds of the Getis-Ord statistic for each leaflet, ``{0: {"z_a": ..., "z1_a": ...}, 1: ...}``
    protein_positions : numpy.ndarray or None
        Center of each transmembrane domain in each leaflet, shape ``(n_frames, n_proteins, 2, 3)``, or ``None``
    parameters : dict
        Parameters of the analysis (p_value, asymmetric_membrane, use_average_getis_ord, ...)
    models : dict
        Trained models, ``{"GMM": {...}, "HMM": {...}}`` as in ``PropertyCalculation.results``
    seed : int or None
        Seed of the analysis
    version : str
        DomHMM version that created the result
    """
    resids: np.ndarray
    resnames: np.ndarray
    head_names: np.ndarray
    sterols: List[str]
    frames: np.ndarray
    times: np.ndarray
    box: np.ndarray
    leaflet: np.ndarray
    order_state: np.ndarray
    domain: Optional[np.ndarray]
    area_per_lipid: np.ndarray
    scc: np.ndarray
    getis_ord: np.ndarray
    self_influence: np.ndarray
    positions: np.ndarray
    weights: List[List[Any]]
    significance: Dict[int, Dict[str, float]]
    protein_positions: Optional[np.ndarray] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    version: str = ""

    def __post_init__(self):
        n_lipids, n_frames = len(self.resids), len(self.frames)
        for name in ("leaflet", "order_state", "area_per_lipid", "getis_ord", "self_influence"):
            shape = getattr(self, name).shape
            if shape != (n_lipids, n_frames):
                raise ValueError(f"'{name}' must have shape {(n_lipids, n_frames)}, but has shape {shape}.")
        if self.domain is not None and self.domain.shape != (n_lipids, n_frames):
            raise ValueError(f"'domain' must have shape {(n_lipids, n_frames)}, but has shape {self.domain.shape}.")
        if self.positions.shape != (n_lipids, n_frames, 3):
            raise ValueError(f"'positions' must have shape {(n_lipids, n_frames, 3)}.")
        if len(self.weights) != n_frames:
            raise ValueError(f"'weights' must contain {n_frames} frames, but contains {len(self.weights)}.")
        if np.any(np.diff(self.resids) <= 0):
            raise ValueError("'resids' must be unique and sorted in increasing order.")

    # ------------------------------ BASIC PROPERTIES ---------------------------------------------------------------- #
    @property
    def n_lipids(self) -> int:
        """Number of lipids (including sterols)"""
        return len(self.resids)

    @property
    def n_frames(self) -> int:
        """Number of analysed frames"""
        return len(self.frames)

    @property
    def lipid_types(self) -> List[str]:
        """Residue names of all lipid types in the order of their first appearance"""
        _, first = np.unique(self.resnames, return_index=True)
        return [str(name) for name in self.resnames[np.sort(first)]]

    @property
    def has_domains(self) -> bool:
        """True if the hierarchical clustering was performed"""
        return self.domain is not None

    @property
    def in_domain(self) -> np.ndarray:
        """Boolean array ``(n_lipids, n_frames)``: lipid is part of an ordered domain"""
        self._require_domains()
        return self.domain >= 0

    def _require_domains(self):
        if self.domain is None:
            raise ValueError("No domains available. Run the analysis with do_clustering=True.")

    def lipid_index(self, resids) -> np.ndarray:
        """
        Lipid indices (rows of the arrays) of the given residue IDs.

        Parameters
        ----------
        resids : int or array_like
            Residue IDs

        Returns
        -------
        index : numpy.ndarray
            Lipid indices
        """
        resids = np.atleast_1d(resids)
        index = np.searchsorted(self.resids, resids)
        index = np.clip(index, 0, self.n_lipids - 1)
        if np.any(self.resids[index] != resids):
            missing = resids[self.resids[index] != resids]
            raise KeyError(f"Residue IDs {missing[:10].tolist()} are not part of the result.")
        return index

    def frame_index(self, frame: int) -> int:
        """
        Index of the analysed frame (column of the arrays) for a trajectory frame number.
        """
        index = np.flatnonzero(self.frames == frame)
        if len(index) == 0:
            raise KeyError(f"Trajectory frame {frame} was not analysed.")
        return int(index[0])

    def leaflet_members(self, t: int, leaflet: int) -> np.ndarray:
        """
        Lipid indices of a leaflet in frame ``t``, in the order of the rows of the weight matrix.
        """
        return np.flatnonzero(self.leaflet[:, t] == leaflet)

    def weight_matrix(self, t: int, leaflet: int):
        """
        Weight matrix of a leaflet in frame ``t`` and the lipid indices of its rows and columns.

        Returns
        -------
        weights : scipy.sparse.csr_array
            Weight factors between Voronoi neighbours, self-influence on the diagonal
        members : numpy.ndarray
            Lipid indices of the rows/columns
        """
        return self.weights[t][leaflet], self.leaflet_members(t, leaflet)

    def clusters(self, t: int, leaflet: int) -> List[np.ndarray]:
        """
        Residue IDs of the lipids of each ordered domain in frame ``t`` and the given leaflet, largest domain first.
        """
        self._require_domains()
        labels = np.where(self.leaflet[:, t] == leaflet, self.domain[:, t], -1)
        return [self.resids[labels == d] for d in np.unique(labels[labels >= 0])]

    def to_clustering_dict(self) -> Dict[str, Dict[int, List[List[int]]]]:
        """
        Domains in the format of ``PropertyCalculation.results["Clustering"]``:
        ``{"0": {frame: [[resids of domain 0], ...]}, "1": {...}}``
        """
        return {str(leaflet): {int(frame): [c.tolist() for c in self.clusters(t, leaflet)]
                               for t, frame in enumerate(self.frames)} for leaflet in range(2)}

    # ------------------------------ TABLE OUTPUT -------------------------------------------------------------------- #
    def to_dict(self, frames=None) -> Dict[str, np.ndarray]:
        """
        All lipid-resolved data as one long table with one row per lipid and frame.

        Parameters
        ----------
        frames : slice, array_like or None
            Analysed frames (column indices) to include, all by default

        Returns
        -------
        table : dict of numpy.ndarray
            Columns ``frame, time, resid, resname, leaflet, order_state, domain, area_per_lipid, scc_<chain>,
            getis_ord, x, y, z``. Can be passed directly to ``pandas.DataFrame``.
        """
        t_idx = np.arange(self.n_frames)[frames] if frames is not None else np.arange(self.n_frames)
        n_t = len(t_idx)
        table = {"frame": np.repeat(self.frames[t_idx], self.n_lipids),
                 "time": np.repeat(self.times[t_idx], self.n_lipids),
                 "resid": np.tile(self.resids, n_t),
                 "resname": np.tile(self.resnames, n_t),
                 "leaflet": self.leaflet[:, t_idx].T.ravel(),
                 "order_state": self.order_state[:, t_idx].T.ravel()}
        if self.domain is not None:
            table["domain"] = self.domain[:, t_idx].T.ravel()
        table["area_per_lipid"] = self.area_per_lipid[:, t_idx].T.ravel()
        for chain in range(self.scc.shape[2]):
            table[f"scc_{chain}"] = self.scc[:, t_idx, chain].T.ravel()
        table["getis_ord"] = self.getis_ord[:, t_idx].T.ravel()
        for k, axis in enumerate("xyz"):
            table[axis] = self.positions[:, t_idx, k].T.ravel()
        return table

    def to_dataframe(self, frames=None):
        """
        All lipid-resolved data as a ``pandas.DataFrame`` indexed by ``(frame, resid)``. Requires pandas.

        Parameters
        ----------
        frames : slice, array_like or None
            Analysed frames (column indices) to include, all by default
        """
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError("to_dataframe() requires pandas. Install it or use to_dict() instead.") from error
        return pd.DataFrame(self.to_dict(frames)).set_index(["frame", "resid"])

    # ------------------------------ SUBSETS ------------------------------------------------------------------------- #
    def select_frames(self, frames) -> "DomHMMResult":
        """
        New result containing only the given analysed frames (e.g. ``slice(1000, None)`` for all frames after the
        first 1000, or ``slice(None, None, 10)`` for every 10th frame). The arrays are copied.
        """
        t_idx = np.arange(self.n_frames)[frames]
        if len(t_idx) == 0:
            raise ValueError("The selection does not contain any frame.")
        return DomHMMResult(
            resids=self.resids, resnames=self.resnames, head_names=self.head_names, sterols=list(self.sterols),
            frames=self.frames[t_idx], times=self.times[t_idx], box=self.box[t_idx],
            leaflet=self.leaflet[:, t_idx], order_state=self.order_state[:, t_idx],
            domain=None if self.domain is None else self.domain[:, t_idx],
            area_per_lipid=self.area_per_lipid[:, t_idx], scc=self.scc[:, t_idx],
            getis_ord=self.getis_ord[:, t_idx], self_influence=self.self_influence[:, t_idx],
            positions=self.positions[:, t_idx], weights=[self.weights[t] for t in t_idx],
            significance=self.significance,
            protein_positions=None if self.protein_positions is None else self.protein_positions[t_idx],
            parameters=dict(self.parameters), models=self.models, seed=self.seed, version=self.version)

    # ------------------------------ SAVE AND LOAD ------------------------------------------------------------------- #
    def save(self, filename: str):
        """
        Save the result with pickle. Files ending with ``.gz`` are compressed.
        """
        opener = gzip.open if str(filename).endswith(".gz") else open
        with opener(filename, "wb") as file:
            pickle.dump(self, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filename: str) -> "DomHMMResult":
        """
        Load a result saved with :meth:`save`. Only load files from trusted sources (pickle).
        """
        opener = gzip.open if str(filename).endswith(".gz") else open
        with opener(filename, "rb") as file:
            result = pickle.load(file)
        if not isinstance(result, cls):
            raise TypeError(f"{filename} does not contain a {cls.__name__}, but a {type(result).__name__}.")
        return result

    # ------------------------------ VISUALIZATION OUTPUT ------------------------------------------------------------ #
    def lipid_values(self, value: Union[str, np.ndarray] = "domain") -> np.ndarray:
        """
        Per-lipid values ``(n_lipids, n_frames)`` for visualization.

        Parameters
        ----------
        value : str or numpy.ndarray
            ``"domain"``: domain label + 1 (0 = not in an ordered domain), ``"ordered"``: 1 for lipids in ordered
            domains, ``"order_state"``: HMM order state, ``"getis_ord"``: G*\\ :sub:`i`, ``"leaflet"``: leaflet, or an
            array of shape ``(n_lipids, n_frames)`` (e.g. the ``track`` array of
            :meth:`DomainAnalysis.track_domains() <domhmm.DomainAnalysis.track_domains>`, where -1 = no track).
            Excluded lipids get -1 for the domain-based values.
        """
        if isinstance(value, np.ndarray):
            if value.shape != (self.n_lipids, self.n_frames):
                raise ValueError(f"Value array must have shape {(self.n_lipids, self.n_frames)}.")
            values = value.astype(np.float64)
            if np.issubdtype(value.dtype, np.integer) and value.min(initial=0) >= -1:
                values = values + 1  # labels: -1 -> 0, 0 -> 1, ...
        elif value == "domain":
            self._require_domains()
            values = self.domain.astype(np.float64) + 1
        elif value == "ordered":
            values = self.in_domain.astype(np.float64)
        elif value == "order_state":
            values = self.order_state.astype(np.float64)
        elif value == "getis_ord":
            values = np.nan_to_num(self.getis_ord.astype(np.float64), nan=0.0)
        elif value == "leaflet":
            return self.leaflet.astype(np.float64)
        else:
            raise ValueError(f"Unknown value {value!r}.")
        if not (isinstance(value, str) and value == "getis_ord"):
            values[self.leaflet == EXCLUDED] = -1
        return values

    def _frame_indices(self, frames) -> np.ndarray:
        """
        Analysed frame indices (columns) of a frame selection, all frames for None
        """
        t_idx = np.arange(self.n_frames)[frames] if frames is not None else np.arange(self.n_frames)
        t_idx = np.atleast_1d(t_idx)
        if len(t_idx) == 0:
            raise ValueError("No frames selected.")
        return t_idx

    def write_pdb(self, filename: str, value: Union[str, np.ndarray] = "domain", frames=None, universe=None,
                  select: str = "all", trajectory: Optional[str] = None):
        """
        Write the first selected frame as PDB file with per-lipid values in the B-factor (beta) column, e.g. to color
        ordered domains, and optionally the coordinates of all selected frames to a separate trajectory file that can be
        loaded on top of the PDB file. The values of all frames can be written with :meth:`write_values`.

        Without a universe, one pseudo-atom per lipid is written at the position of its head group (no input files
        needed), with the leaflet as chain ID (``U`` upper, ``L`` lower, ``X`` excluded). The atoms are in the order of
        the lipids (``resids``), i.e. atom ``i`` is lipid ``i``. With a universe (same topology and trajectory as the
        analysis), all atoms of ``select`` are written and every atom gets the value of its residue; atoms of residues
        that are not part of the result get -1.

        Parameters
        ----------
        filename : str
            Output PDB file (structure and values of the first selected frame)
        value : str or numpy.ndarray
            Values to write, see :meth:`lipid_values`. Default: domain label + 1 (0 = not in an ordered domain)
        frames : int, slice, array_like or None
            Analysed frames (column indices), all by default
        universe : MDAnalysis.Universe or None
            Universe with the trajectory of the analysis
        select : str
            Atoms of the universe to write
        trajectory : str or None
            Output trajectory file with the coordinates of all selected frames, in any format supported by MDAnalysis
            (determined from the extension, e.g. ``.xtc``, ``.dcd`` or ``.trr``). Not written if None.
        """
        values = self.lipid_values(value)
        t_idx = self._frame_indices(frames)

        pseudo_atoms = universe is None
        if pseudo_atoms:
            universe = self._pseudo_atom_universe(t_idx)
            atoms = universe.atoms
            atom_lipid = np.arange(self.n_lipids)
            trajectory_frames = np.arange(len(t_idx))
        else:
            atoms = universe.select_atoms(select)
            if not hasattr(universe.atoms, "tempfactors"):
                universe.add_TopologyAttr("tempfactors")
            # Lipid index of each atom, -1 for residues that are not part of the result
            pos = np.clip(np.searchsorted(self.resids, atoms.resids), 0, self.n_lipids - 1)
            same = (self.resids[pos] == atoms.resids) & (self.resnames[pos] == atoms.resnames)
            atom_lipid = np.where(same, pos, -1)
            trajectory_frames = self.frames[t_idx]

        with warnings.catch_warnings():
            # The PDB writer warns about every missing optional attribute (elements, altLocs, ...)
            warnings.filterwarnings("ignore", message="Found no information for attr", category=UserWarning)
            warnings.filterwarnings("ignore", message="Found chainIDs with invalid length", category=UserWarning)
            _ = universe.trajectory[int(trajectory_frames[0])]
            atoms.tempfactors = np.where(atom_lipid >= 0, values[atom_lipid, t_idx[0]], -1.0)
            if pseudo_atoms:
                atoms.chainIDs = LEAFLET_CHAINS[self.leaflet[:, t_idx[0]]]
            with mda.Writer(str(filename), n_atoms=atoms.n_atoms) as writer:
                writer.write(atoms)

        if trajectory is not None:
            with mda.Writer(str(trajectory), n_atoms=atoms.n_atoms) as writer:
                for trajectory_frame in trajectory_frames:
                    _ = universe.trajectory[int(trajectory_frame)]
                    writer.write(atoms)

    def write_values(self, filename: str, value: Union[str, np.ndarray] = "domain", frames=None):
        """
        Write per-lipid values of every frame to a text file with one row per frame and one column per lipid (in the
        order of ``resids``, i.e. column ``i`` belongs to atom ``i`` of the pseudo-atom PDB file of :meth:`write_pdb`).
        Two comment lines list the trajectory frames of the rows and the residue IDs of the columns. The file can be
        read with ``numpy.loadtxt`` or by visualization scripts to color the lipids frame by frame.

        Parameters
        ----------
        filename : str
            Output text file
        value : str or numpy.ndarray
            Values to write, see :meth:`lipid_values`
        frames : int, slice, array_like or None
            Analysed frames (column indices), all by default. Use the same frames as for :meth:`write_pdb`.
        """
        t_idx = self._frame_indices(frames)
        values = self.lipid_values(value)[:, t_idx].T
        name = value if isinstance(value, str) else "custom"
        header = (f"DomHMM values ({name}): one row per frame, one column per lipid\n"
                  f"frames: {' '.join(str(int(f)) for f in self.frames[t_idx])}\n"
                  f"resids: {' '.join(str(int(r)) for r in self.resids)}")
        np.savetxt(filename, values, fmt="%.6g", header=header)

    def _pseudo_atom_universe(self, t_idx):
        """
        MDAnalysis universe with one atom per lipid at the head group positions of the given frames
        """
        n = self.n_lipids
        universe = mda.Universe.empty(n_atoms=n, n_residues=n, atom_resindex=np.arange(n), trajectory=False)
        universe.add_TopologyAttr("names", [str(name) for name in self.head_names])
        universe.add_TopologyAttr("resnames", [str(name) for name in self.resnames])
        universe.add_TopologyAttr("resids", self.resids)
        universe.add_TopologyAttr("tempfactors")
        universe.add_TopologyAttr("occupancies", np.ones(n))
        universe.add_TopologyAttr("chainIDs", ["X"] * n)
        coordinates = np.ascontiguousarray(self.positions[:, t_idx].transpose(1, 0, 2), dtype=np.float32)
        universe.load_new(coordinates, format=MemoryReader, dimensions=self.box[t_idx].astype(np.float32),
                          order="fac")
        return universe

    # ------------------------------ CONSTRUCTION -------------------------------------------------------------------- #
    @classmethod
    def from_analysis(cls, analysis) -> "DomHMMResult":
        """
        Collect the final results of a finished :class:`~domhmm.PropertyCalculation` run.
        """
        from .. import __version__

        res = analysis.results
        resids = np.asarray(analysis.membrane_unique_resids)
        n_lipids, n_frames = len(resids), analysis.n_frames
        if "HMM_Pred" not in res or not res["HMM_Pred"]:
            raise ValueError("The analysis is not finished. Call run() first.")
        if getattr(analysis, "head_positions", None) is None:
            raise ValueError("Head group positions were not stored. Re-run the analysis with this DomHMM version.")

        resnames = np.array([str(name) for name in analysis.membrane.residues.resnames], dtype=object)
        membrane_resids = analysis.membrane.residues.resids
        if not np.array_equal(np.unique(membrane_resids), resids) or len(membrane_resids) != n_lipids:
            raise ValueError("Residue IDs of the membrane must be unique.")
        order = np.argsort(membrane_resids)
        resnames = resnames[order]
        all_heads = {**analysis.heads, **analysis.sterol_heads}
        head_names = np.array([str(all_heads.get(name, "")) for name in resnames], dtype=object)
        typed = np.isin(resnames, list(all_heads.keys()))

        # Leaflet assignment. Residues without head group definition are never assigned
        leaflet = np.asarray(analysis.leaflet_assignment, dtype=np.int8).copy()
        leaflet[~typed] = EXCLUDED

        # Order states (rows of HMM_Pred follow the residue IDs in train_data_per_type)
        order_state = np.zeros((n_lipids, n_frames), dtype=np.int8)
        for resname, data in res["train_data_per_type"].items():
            idx = helpers.get_residue_idx(analysis.resids_index_map, data[0])
            order_state[idx] = res["HMM_Pred"][resname]

        # Area per lipid and order parameters
        train = res["train"]
        area_per_lipid = train[:, :, 0].astype(np.float32)
        area_per_lipid[leaflet == EXCLUDED] = np.nan
        n_chains = max(analysis.max_tail_len, 1)
        scc = np.full((n_lipids, n_frames, n_chains), np.nan, dtype=np.float32)
        for resname, tails in analysis.tails.items():
            idx = helpers.get_residue_idx(analysis.resids_index_map, analysis.residue_ids[resname])
            scc[idx, :, :len(tails)] = train[idx, :, 1:1 + len(tails)]
        for i, resname in enumerate(analysis.sterol_tails_selection.keys()):
            idx = helpers.get_residue_idx(analysis.resids_index_map, analysis.residue_ids[resname])
            scc[idx, :, 0] = train[idx, :, 1 + analysis.max_tail_len + i]

        # Getis-Ord statistic, self-influence, weight matrices and domains are stored per leaflet in the order of
        # the leaflet members (lipid indices with this leaflet assignment in increasing order)
        getis_ord = np.full((n_lipids, n_frames), np.nan, dtype=np.float32)
        self_influence = np.full((n_lipids, n_frames), np.nan, dtype=np.float32)
        domain = np.full((n_lipids, n_frames), -1, dtype=np.int32) if "Clustering" in res else None
        weights = []
        for t in range(n_frames):
            weights_t = []
            for leaflet_id, name in enumerate(("upper", "lower")):
                members = np.flatnonzero(leaflet[:, t] == leaflet_id)
                weight_matrix = res[f"{name}_weight_all"][t]
                if weight_matrix.shape[0] != len(members):
                    raise ValueError(f"Inconsistent leaflet assignment in frame {t}, leaflet {leaflet_id}.")
                weights_t.append(weight_matrix)
                getis_ord[members, t] = res["Getis_Ord"][leaflet_id][f"g_star_i_{leaflet_id}"][t]
                self_influence[members, t] = res["Getis_Ord"][leaflet_id][f"w_ii_{leaflet_id}"][t]
                if domain is not None:
                    frame_number = analysis.start + t * analysis.step
                    clusters = res["Clustering"][str(leaflet_id)][frame_number]
                    # Largest domain first; ties are broken by the smallest residue ID for reproducibility
                    clusters = sorted(clusters, key=lambda c: (-len(c), min(c)))
                    for label, cluster in enumerate(clusters):
                        domain[helpers.get_residue_idx(analysis.resids_index_map, cluster), t] = label
            weights.append(weights_t)

        frames = np.asarray(getattr(analysis, "frames", analysis.start + np.arange(n_frames) * analysis.step))
        times = np.asarray(getattr(analysis, "times", np.full(n_frames, np.nan)), dtype=np.float64)

        return cls(
            resids=resids, resnames=resnames, head_names=head_names, sterols=list(analysis.sterol_heads.keys()),
            frames=frames.astype(np.int64), times=times, box=np.asarray(analysis.box_dimensions, dtype=np.float32),
            leaflet=leaflet, order_state=order_state, domain=domain, area_per_lipid=area_per_lipid, scc=scc,
            getis_ord=getis_ord, self_influence=self_influence, positions=analysis.head_positions, weights=weights,
            significance={int(k): {kk: float(vv) for kk, vv in v.items()} for k, v in res["z_score"].items()},
            protein_positions=getattr(analysis, "protein_positions", None),
            parameters={"p_value": analysis.p_value, "asymmetric_membrane": analysis.asymmetric_membrane,
                        "use_average_getis_ord": analysis.use_average_getis_ord, "frac": analysis.frac,
                        "lipid_leaflet_rate": analysis.lipid_leaflet_rate,
                        "sterol_leaflet_rate": analysis.sterol_leaflet_rate,
                        "heads": dict(analysis.heads), "tails": dict(analysis.tails),
                        "sterol_heads": dict(analysis.sterol_heads), "sterol_tails": dict(analysis.sterol_tails),
                        "start": analysis.start, "stop": analysis.stop, "step": analysis.step},
            models={"GMM": dict(res["GMM"]), "HMM": dict(res["HMM"])},
            seed=res.get("seed"), version=str(__version__))
