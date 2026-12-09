"""
DomainAnalysis --- :mod:`domhmm.analysis.domains`
=================================================

Post-analysis of the ordered domains identified by DomHMM, as used in the DomHMM publication.
:class:`DomainAnalysis` works on a :class:`~domhmm.DomHMMResult` and needs the MDAnalysis universe only for the lipid
thickness.

* :meth:`DomainAnalysis.composition`: lipid composition of the ordered (L\\ :sub:`o`) and disordered
  (L\\ :sub:`d`) regions of each leaflet in every frame.
* :meth:`DomainAnalysis.registration`: interleaflet registration of the L\\ :sub:`o` and L\\ :sub:`d` regions from
  Gaussian-smoothed head group densities (the method of LiPyphilic's ``Registration`` analysis), distributed over
  frames with joblib.
* :meth:`DomainAnalysis.calc_thickness`: thickness of every lipid in z (the method of LiPyphilic's ``ZThickness``).
* :meth:`DomainAnalysis.domain_properties`: average area per lipid, order parameters and thickness of the
  L\\ :sub:`o` and L\\ :sub:`d` lipids of each leaflet in every frame.
* :meth:`DomainAnalysis.domain_statistics`: size of every ordered domain and number of ordered domains of each
  leaflet in every frame.
* :meth:`DomainAnalysis.plot_composition`, :meth:`DomainAnalysis.plot_domain_properties`,
  :meth:`DomainAnalysis.plot_registration`, :meth:`DomainAnalysis.plot_domain_sizes` and
  :meth:`DomainAnalysis.plot_domain_numbers`: the corresponding figures of the publication.

Lipids in an ordered domain (``result.domain >= 0``) are L\\ :sub:`o` lipids, all other lipids of a leaflet are
L\\ :sub:`d` lipids. Lipids excluded from the leaflets (flat sterols, ``result.leaflet == -1``) are not considered.
"""
import warnings
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, cpu_count, delayed
from scipy.ndimage import gaussian_filter

from .result import DomHMMResult

#: Names of the two regions of a leaflet: lipids in ordered domains and all other lipids
REGIONS = ("ordered", "disordered")


def _region_masks(result: DomHMMResult) -> Dict[str, np.ndarray]:
    """
    Boolean masks (n_lipids, n_frames) of the L_o and L_d lipids
    """
    in_leaflet = result.leaflet >= 0
    in_domain = result.domain >= 0
    return {"ordered": in_leaflet & in_domain, "disordered": in_leaflet & ~in_domain}


def _region_means(values, masks, in_leaflet):
    """
    Mean of the finite values (n_lipids, n_frames) of the lipids of each region within one leaflet (boolean mask
    ``in_leaflet``, n_lipids x n_frames), per frame. NaN if no value is available.
    """
    output = {}
    for region in REGIONS:
        valid = masks[region] & in_leaflet & np.isfinite(values)
        total = np.where(valid, values, 0.0).sum(axis=0)
        count = valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            output[region] = np.where(count > 0, total / count, np.nan)
    return output


def z_extent(z, residue_starts, box_z):
    """
    Extent in z (max - min) of the atoms of each residue, as in LiPyphilic's ``ZThickness``: extents larger than half of
    the box are corrected for lipids split across the periodic boundary in z.

    Parameters
    ----------
    z : numpy.ndarray
        z positions of the atoms, sorted by residue
    residue_starts : numpy.ndarray
        Index of the first atom of each residue in ``z``
    box_z : float
        Box length in z
    """
    extent = np.maximum.reduceat(z, residue_starts) - np.minimum.reduceat(z, residue_starts)
    split = extent > box_z / 2
    extent[split] = box_z - extent[split]
    return extent


def density_map(xy, box_xy, edges, sigma):
    """
    Two-dimensional density of head group positions, smoothed with a periodic Gaussian.

    Parameters
    ----------
    xy : numpy.ndarray
        Positions in the xy-plane, shape ``(n, 2)``. They are wrapped into the box first.
    box_xy : numpy.ndarray
        Box lengths in x and y
    edges : numpy.ndarray
        Bin edges, used in both dimensions
    sigma : float
        Standard deviation of the Gaussian in bins

    Returns
    -------
    density : numpy.ndarray
        Smoothed histogram, shape ``(len(edges) - 1, len(edges) - 1)``, index ``[x bin, y bin]``
    """
    xy = np.mod(xy, box_xy)
    histogram, *_ = np.histogram2d(xy[:, 0], xy[:, 1], bins=edges)
    return gaussian_filter(histogram, sigma=sigma, mode="wrap")


def pearson(a, b) -> float:
    """
    Pearson correlation coefficient of two arrays, NaN if one of them is constant
    """
    a = np.ravel(a) - np.mean(a)
    b = np.ravel(b) - np.mean(b)
    denominator = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denominator) if denominator > 0 else np.nan


def registration_frames(block):
    """
    Registration of a block of frames. Module-level function, so that joblib can send it to worker processes.

    Parameters
    ----------
    block : dict
        ``xy`` (n_lipids, n_block_frames, 2), ``box`` (n_block_frames, 2), ``leaflet`` and the region masks
        (n_lipids, n_block_frames), ``edges``, ``sigma`` and ``keep_frames``

    Returns
    -------
    correlation : dict
        Pearson correlation of the upper and lower density of each region, shape ``(n_block_frames,)``
    density_sum : dict
        Sum of the densities over the frames of the block, shape ``(2, n_bins, n_bins)`` per region
    densities : dict or None
        Densities of every frame, shape ``(n_block_frames, 2, n_bins, n_bins)`` per region, if ``keep_frames``
    """
    n_frames = block["box"].shape[0]
    n_bins = len(block["edges"]) - 1
    correlation = {region: np.full(n_frames, np.nan) for region in REGIONS}
    density_sum = {region: np.zeros((2, n_bins, n_bins)) for region in REGIONS}
    densities = {region: np.zeros((n_frames, 2, n_bins, n_bins)) for region in REGIONS} if block["keep_frames"] \
        else None
    for k in range(n_frames):
        for region in REGIONS:
            maps = np.stack([density_map(block["xy"][(block["leaflet"][:, k] == leaflet) & block[region][:, k], k],
                                         block["box"][k], block["edges"], block["sigma"]) for leaflet in range(2)])
            correlation[region][k] = pearson(maps[0], maps[1])
            density_sum[region] += maps
            if densities is not None:
                densities[region][k] = maps
    return correlation, density_sum, densities


class DomainAnalysis:
    """
    Composition and interleaflet registration of the ordered domains of a :class:`~domhmm.DomHMMResult`.

    Parameters
    ----------
    result : DomHMMResult or str
        Result of a DomHMM analysis with domains, or the file name of a saved result
    thickness : numpy.ndarray or None
        Thickness of every lipid in every frame, shape ``(n_lipids, n_frames)``, e.g. saved from
        :meth:`calc_thickness`

    Examples
    --------
    ::

        result = model.get_result()              # after model.run()
        result.save("domhmm_result.pkl.gz")

        # Later, anywhere (no trajectory needed)
        result = domhmm.DomHMMResult.load("domhmm_result.pkl.gz")
        analysis = domhmm.DomainAnalysis(result)
        composition = analysis.composition()
        registration = analysis.registration(sigma=10, n_jobs=-1)
        analysis.plot_composition(filename="composition.pdf")

        # Thickness needs the trajectory, all other properties are part of the result
        analysis.calc_thickness(universe)
        analysis.plot_domain_properties(filename="domain_properties.pdf")
    """

    def __init__(self, result, thickness: Optional[np.ndarray] = None):
        if isinstance(result, str):
            result = DomHMMResult.load(result)
        if not isinstance(result, DomHMMResult):
            raise TypeError("DomainAnalysis requires a DomHMMResult (see PropertyCalculation.get_result()).")
        result._require_domains()
        self.result = result
        self.thickness = None
        if thickness is not None:
            self.thickness = np.asarray(thickness, dtype=np.float64)
            if self.thickness.shape != (result.n_lipids, result.n_frames):
                raise ValueError(f"'thickness' must have shape {(result.n_lipids, result.n_frames)}.")

    def composition(self) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Lipid composition of the ordered (L\\ :sub:`o`) and disordered (L\\ :sub:`d`) region of each leaflet in every
        frame,

        p(Composition) = number of L\\ :sub:`o` instances of a lipid type / total number of L\\ :sub:`o` instances,

        and the same for L\\ :sub:`d`. The fractions of all lipid types of a region add up to 1. They are NaN in
        frames in which a region of a leaflet is empty.

        Returns
        -------
        composition : dict
            ``{"ordered": {resname: fraction, ...}, "disordered": {...}}`` with arrays of shape ``(n_frames, 2)``
            (upper, lower leaflet), and ``"counts"``: ``{"ordered": n_lipids, "disordered": n_lipids}`` with the
            number of lipids in each region, shape ``(n_frames, 2)``
        """
        result = self.result
        masks = _region_masks(result)
        output = {region: {} for region in REGIONS}
        output["counts"] = {}
        for region in REGIONS:
            counts = {name: np.stack([np.sum(masks[region] & (result.leaflet == leaflet)
                                             & (result.resnames == name)[:, None], axis=0) for leaflet in range(2)],
                                     axis=1) for name in result.lipid_types}
            total = sum(counts.values())
            output["counts"][region] = total
            with np.errstate(invalid="ignore", divide="ignore"):
                for name, count in counts.items():
                    output[region][name] = np.where(total > 0, count / total, np.nan)
        return output

    def registration(self, sigma: float = 10.0, n_bins: Optional[int] = None, box_length: Optional[float] = None,
                     keep_frames: bool = False, n_jobs: Optional[int] = 1) -> Dict[str, np.ndarray]:
        """
        Interleaflet registration of the ordered (L\\ :sub:`o`) and disordered (L\\ :sub:`d`) regions, as in
        LiPyphilic's ``Registration`` analysis.

        In every frame, the head group positions of the L\\ :sub:`o` lipids of each leaflet are wrapped into the box
        and binned into a two-dimensional histogram, which is smoothed with a periodic Gaussian. The registration is
        the Pearson correlation coefficient of the smoothed densities of the upper and lower leaflet: 1 for perfectly
        registered, 0 for independent and -1 for anti-registered leaflets. The same is done for the L\\ :sub:`d`
        lipids.

        Parameters
        ----------
        sigma : float
            Standard deviation of the Gaussian in bins (Å for the default 1 Å bins)
        n_bins : int or None
            Number of bins per dimension. By default, one bin per Å.
        box_length : float or None
            The histograms cover a square from 0 to ``box_length`` (Å, rounded up) in x and y. By default, the box
            length in x of the first frame of the result. LiPyphilic uses the box length in x of the first frame of the
            trajectory; pass it here to reproduce its values if the analysis did not start at the first frame.
        keep_frames : bool
            Also return the densities of every frame (memory: ``n_frames * 4 * n_bins²`` floats)
        n_jobs : int or None
            Number of parallel processes (joblib), -1 or None for all CPU cores, 1 for a serial run

        Returns
        -------
        registration : dict
            * ``"ordered"``, ``"disordered"``: registration of each frame, shape ``(n_frames,)``, NaN if a region is
              empty in a leaflet
            * ``"density_ordered"``, ``"density_disordered"``: time-averaged densities, shape ``(2, n_bins, n_bins)``
              (upper, lower leaflet; index ``[leaflet, x bin, y bin]``)
            * ``"densities_ordered"``, ``"densities_disordered"``: with ``keep_frames``, the densities of every
              frame, shape ``(n_frames, 2, n_bins, n_bins)``
            * ``"edges"``: bin edges in Å (the same in x and y), ``"time"``: time of each frame in ps
        """
        result = self.result
        if sigma < 0:
            raise ValueError("'sigma' must be >= 0.")
        x_length = int(np.ceil(result.box[0, 0] if box_length is None else box_length))
        edges = np.linspace(0, x_length, (n_bins or x_length) + 1)
        n_jobs = cpu_count() if n_jobs is None or n_jobs < 0 else max(int(n_jobs), 1)
        n_blocks = max(min(result.n_frames, 1 if n_jobs == 1 else 4 * n_jobs), 1)

        masks = _region_masks(result)
        blocks = ({"xy": result.positions[:, frames, :2].astype(np.float64),
                   "box": result.box[frames, :2].astype(np.float64), "leaflet": result.leaflet[:, frames],
                   "ordered": masks["ordered"][:, frames], "disordered": masks["disordered"][:, frames],
                   "edges": edges, "sigma": sigma, "keep_frames": keep_frames}
                  for frames in np.array_split(np.arange(result.n_frames), n_blocks) if len(frames))
        if n_jobs == 1:
            outputs = [registration_frames(block) for block in blocks]
        else:
            outputs = Parallel(n_jobs=n_jobs, backend="loky")(delayed(registration_frames)(block) for block in blocks)

        output = {"time": np.asarray(result.times), "edges": edges}
        for region in REGIONS:
            output[region] = np.concatenate([out[0][region] for out in outputs])
            output[f"density_{region}"] = sum(out[1][region] for out in outputs) / result.n_frames
            if keep_frames:
                output[f"densities_{region}"] = np.concatenate([out[2][region] for out in outputs])
        return output

    # ------------------------------ LIPID THICKNESS AND DOMAIN PROPERTIES ----------------------------------------- #
    def calc_thickness(self, universe, sterol_selection: str = "name C*") -> np.ndarray:
        """
        Thickness of every lipid in every analysed frame, as in LiPyphilic's ``ZThickness`` analysis: the extent in z
        (max - min) of the atoms of a lipid tail, averaged over the tails of a lipid. Extents larger than half of the
        box are corrected for lipids split across the periodic boundary in z.

        The tails are the ``tails`` of the DomHMM analysis. For sterols, the atoms in ``sterol_selection`` are used.
        This is the only part of the post-analysis that needs the trajectory. The result is also stored in
        ``self.thickness`` and used by :meth:`domain_properties`.

        Parameters
        ----------
        universe : MDAnalysis.Universe
            Universe of the DomHMM analysis (same topology and trajectory)
        sterol_selection : str
            Selection of the sterol atoms within each sterol residue (default: all atoms whose name starts with C)

        Returns
        -------
        thickness : numpy.ndarray
            Thickness in Å, shape ``(n_lipids, n_frames)``, NaN for lipids without selected atoms
        """
        result = self.result
        tails = result.parameters.get("tails")
        if tails is None:
            raise ValueError("The result does not contain the tail definitions of the analysis.")
        if np.max(result.frames) >= len(universe.trajectory):
            raise ValueError("The trajectory of the universe is shorter than the frames of the result.")
        lipid_index = {int(resid): i for i, resid in enumerate(result.resids)}
        selections = [f"resname {resname} and name {' '.join(chain)}"
                      for resname, chains in tails.items() for chain in chains]
        selections += [f"resname {resname} and ({sterol_selection})" for resname in result.sterols]

        groups = []
        for selection in selections:
            atoms = universe.select_atoms(selection)
            if atoms.n_atoms == 0:
                warnings.warn(f"No atoms selected with '{selection}'.")
                continue
            atoms = atoms[np.argsort(atoms.resindices, kind="stable")]
            starts = np.flatnonzero(np.r_[True, np.diff(atoms.resindices) != 0])
            idx = np.array([lipid_index.get(int(resid), -1) for resid in atoms.resids[starts]])
            groups.append((atoms, starts, idx))

        total = np.zeros((result.n_lipids, result.n_frames))
        count = np.zeros((result.n_lipids, result.n_frames))
        for t, ts in enumerate(universe.trajectory[np.asarray(result.frames)]):
            for atoms, starts, idx in groups:
                extent = z_extent(atoms.positions[:, 2].astype(np.float64), starts, ts.dimensions[2])
                known = idx >= 0
                np.add.at(total[:, t], idx[known], extent[known])
                np.add.at(count[:, t], idx[known], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.thickness = np.where(count > 0, total / count, np.nan)
        return self.thickness

    def domain_properties(self, thickness: Optional[np.ndarray] = None) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Average properties of the ordered (L\\ :sub:`o`) and disordered (L\\ :sub:`d`) lipids of each leaflet in every
        frame: area per lipid (``"APL"``, all lipids), order parameter of each chain (``"SCC1"``, ``"SCC2"``, ...,
        non-sterol lipids), order parameter of the sterols (``"P2"``, if the membrane contains sterols) and lipid
        thickness (``"d"``, if available).

        Parameters
        ----------
        thickness : numpy.ndarray or None
            Thickness of every lipid, shape ``(n_lipids, n_frames)``. By default the result of :meth:`calc_thickness`
            (or the ``thickness`` passed to the constructor); without thickness, ``"d"`` is omitted.

        Returns
        -------
        properties : dict
            ``{"ordered": {name: mean}, "disordered": {name: mean}}`` with arrays of shape ``(n_frames, 2)`` (upper,
            lower leaflet), NaN if no lipid of a region has a value in a frame
        """
        result = self.result
        thickness = self.thickness if thickness is None else np.asarray(thickness, dtype=np.float64)
        if thickness is not None and thickness.shape != (result.n_lipids, result.n_frames):
            raise ValueError(f"'thickness' must have shape {(result.n_lipids, result.n_frames)}.")
        sterol = np.isin(result.resnames, result.sterols)[:, None]
        values = {"APL": result.area_per_lipid.astype(np.float64)}
        for chain in range(result.scc.shape[2]):
            values[f"SCC{chain + 1}"] = np.where(sterol, np.nan, result.scc[:, :, chain])
        if sterol.any():
            values["P2"] = np.where(sterol, result.scc[:, :, 0], np.nan)
        if thickness is not None:
            values["d"] = thickness

        masks = _region_masks(result)
        output = {region: {} for region in REGIONS}
        for name, value in values.items():
            means = [_region_means(value, masks, result.leaflet == leaflet) for leaflet in range(2)]
            for region in REGIONS:
                output[region][name] = np.stack([means[0][region], means[1][region]], axis=1)
        return output

    # ------------------------------ PLOTS ------------------------------------------------------------------------- #
    def domain_statistics(self) -> Dict[str, object]:
        """
        Size and number of the ordered domains of each leaflet.

        Returns
        -------
        statistics : dict
            ``"sizes"``: list ``[upper, lower]`` with the number of lipids (sterols included) of every ordered domain
            of a leaflet in all frames, ordered by frame and by domain label (largest domain of a frame first).
            ``"numbers"``: number of ordered domains of each leaflet in every frame, shape ``(n_frames, 2)``
            (upper, lower leaflet), 0 in frames without a domain.
        """
        result = self.result
        sizes = []
        numbers = np.zeros((result.n_frames, 2), dtype=np.int64)
        for leaflet in range(2):
            labels = np.where(result.leaflet == leaflet, result.domain, -1)
            n_labels = max(int(labels.max()) + 1, 1)
            # Number of lipids with each domain label in each frame, shape (n_frames, n_labels)
            members = np.zeros((result.n_frames, n_labels), dtype=np.int64)
            lipid, frame = np.nonzero(labels >= 0)
            np.add.at(members, (frame, labels[lipid, frame]), 1)
            sizes.append(members[members > 0])
            numbers[:, leaflet] = np.count_nonzero(members, axis=1)
        return {"sizes": sizes, "numbers": numbers}

    def plot_composition(self, composition: Optional[dict] = None, leaflet: Optional[int] = None,
                         resnames: Optional[Sequence[str]] = None, colors: Optional[Dict[str, str]] = None,
                         filename: Optional[str] = None):
        """
        Distributions of the lipid composition of the L\\ :sub:`o` (left) and L\\ :sub:`d` (right) regions, as in
        the DomHMM publication: histograms of p(Composition) of every frame for each lipid type.

        Parameters
        ----------
        composition : dict or None
            Output of :meth:`composition`, calculated if None
        leaflet : int or None
            Leaflet (0 upper, 1 lower). By default, the compositions of both leaflets are averaged in every frame (as in
            the publication, for symmetric membranes).
        resnames : list of str or None
            Lipid types to show (and their order), all by default. Lipid types that never occur in a region are
            omitted.
        colors : dict or None
            Color of each lipid type, by default the colors of matplotlib's ``tab10`` (``tab20`` for more than 10
            lipid types) palette
        filename : str or None
            Save the figure to this file

        Returns
        -------
        figure : matplotlib.figure.Figure
        """
        composition = self.composition() if composition is None else composition
        resnames = list(self.result.lipid_types if resnames is None else resnames)
        palette = plt.get_cmap("tab10" if len(resnames) <= 10 else "tab20").colors
        colors = {name: palette[k % len(palette)] for k, name in enumerate(resnames)} | (colors or {})
        bins = np.linspace(0, 1, 101)
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, region, letter, title in zip(axes, REGIONS, "ab", (r"$L_o$ Lipids", r"$L_d$ Lipids")):
            for name in resnames:
                fraction = composition[region][name]
                data = fraction.mean(axis=1) if leaflet is None else fraction[:, leaflet]
                data = data[np.isfinite(data)]
                if np.any(data > 0):  # lipid types that never occur in the region are not shown
                    ax.hist(data, bins=bins, density=True, histtype="step", lw=2, label=name, color=colors[name])
            ax.set_xlim(0, 1)
            ax.set_xlabel(r"$Composition$", fontsize=18)
            ax.set_ylabel(r"$p(Composition)$", fontsize=18)
            ax.tick_params(labelsize=12)
            ax.legend(title=title, title_fontsize=12)
            ax.set_title(letter, loc="left", fontsize=20, fontweight="bold")
        figure.tight_layout()
        if filename is not None:
            figure.savefig(filename, dpi=300, bbox_inches="tight")
        return figure

    def plot_domain_properties(self, properties: Optional[dict] = None, leaflet: Optional[int] = None,
                               filename: Optional[str] = None):
        """
        Distributions of the average area per lipid, order parameters and thickness of the L\\ :sub:`o` (black) and
        L\\ :sub:`d` (red) lipids, as in the DomHMM publication: histograms of the averages of every frame.

        Panels: area per lipid a, order parameter of the lipid chains S\\ :sub:`CC` (all chains), order parameter of
        the sterols P\\ :sub:`2` (if the membrane contains sterols) and thickness d (if available, see
        :meth:`calc_thickness`).

        Parameters
        ----------
        properties : dict or None
            Output of :meth:`domain_properties`, calculated if None
        leaflet : int or None
            Leaflet (0 upper, 1 lower). By default, the averages of both leaflets are combined (as in the publication,
            for symmetric membranes). For asymmetric membranes, plot each leaflet separately.
        filename : str or None
            Save the figure to this file

        Returns
        -------
        figure : matplotlib.figure.Figure
        """
        properties = self.domain_properties() if properties is None else properties
        leaflets = (0, 1) if leaflet is None else (leaflet,)

        def series(region, names):
            return np.concatenate([properties[region][name][:, lf] for name in names for lf in leaflets])

        chains = [name for name in properties["ordered"] if name.startswith("SCC")]
        panels = [(["APL"], r"$a~(\AA^2)$", r"$p(a)$", 0.5),
                  (chains, r"$\bar{S}_{CC}$", r"$p(\bar{S}_{CC})$", None)]
        if "P2" in properties["ordered"]:
            panels.append((["P2"], r"$P_2$", r"$p(P_2)$", None))
        if "d" in properties["ordered"]:
            panels.append((["d"], r"$d~(\AA)$", r"$p(d)$", 0.1))

        cm = 1 / 2.54
        n_rows = 1 if len(panels) <= 2 else 2
        figure, axes = plt.subplots(n_rows, 2, figsize=(20 * cm, 7.5 * cm * n_rows), squeeze=False)
        axes = axes.ravel()
        for ax in axes[len(panels):]:
            ax.remove()
        for ax, letter, (names, xlabel, ylabel, width) in zip(axes, "abcd", panels):
            ordered, disordered = series("ordered", names), series("disordered", names)
            both = np.concatenate([ordered, disordered])
            both = both[np.isfinite(both)]
            if width is None:
                bins = np.linspace(-0.5, 1.0, 101)
                ax.set_xlim(-0.5, 1.0)
                ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
            elif len(both):
                low, high = np.floor(both.min() / 5) * 5, np.ceil(both.max() / 5) * 5
                bins = np.linspace(low, high, int(round((high - low) / width)) + 1)
            else:
                bins = 10
            for data, color in ((ordered, "k"), (disordered, "r")):
                data = data[np.isfinite(data)]
                if len(data):
                    ax.hist(data, bins=bins, density=True, histtype="step", color=color, lw=2)
            ax.set_xlabel(xlabel, fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.tick_params(labelsize=12)
            ax.set_title(letter, loc="left", fontsize=12, fontweight="bold")
        handles = [plt.Line2D([], [], color="k", lw=2), plt.Line2D([], [], color="r", lw=2)]
        figure.subplots_adjust(wspace=0.28, hspace=0.35)
        figure.legend(handles, [r"$L_o$", r"$L_d$"], loc="upper center", ncol=2, fontsize=12, frameon=False,
                      bbox_to_anchor=(0.5, 0.02))
        if filename is not None:
            figure.savefig(filename, dpi=300, bbox_inches="tight")
        return figure

    def plot_registration(self, registration: Optional[dict] = None, bins=None, filename: Optional[str] = None):
        """
        Distributions of the interleaflet registration of the L\\ :sub:`o` (left) and L\\ :sub:`d` (right) regions:
        histograms of the Pearson correlation coefficients of all frames.

        Parameters
        ----------
        registration : dict or None
            Output of :meth:`registration`, calculated with the default parameters if None
        bins : int, array_like or None
            Bins of the histograms (numpy.histogram), by default 40 bins from -1 to 1 (the same in both panels)
        filename : str or None
            Save the figure to this file

        Returns
        -------
        figure : matplotlib.figure.Figure
        """
        registration = self.registration() if registration is None else registration
        bins = np.linspace(-1, 1, 41) if bins is None else bins
        figure, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, region, label in zip(axes, REGIONS, (r"$L_o$", r"$L_d$")):
            values = np.asarray(registration[region])
            values = values[np.isfinite(values)]
            if len(values):
                ax.hist(values, bins=bins)
            ax.set_xlim(-1, 1)
            ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
            ax.set_xlabel("Pearson Correlation Coefficient", fontsize=12)
            ax.set_ylabel("Occurrences", fontsize=12)
            ax.tick_params(labelsize=12)
            ax.set_title(f"Leaflet Correlation: {label} Domains", fontsize=12)
        figure.tight_layout()
        if filename is not None:
            figure.savefig(filename, dpi=300, bbox_inches="tight")
        return figure

    def plot_domain_sizes(self, statistics: Optional[dict] = None, bin_width: int = 10,
                          leaflet_names: Sequence[str] = ("upper", "lower"), filename: Optional[str] = None):
        """
        Distributions of the size of the ordered domains of the upper (left) and lower (right) leaflet, with the mean
        size as a dashed line.

        Parameters
        ----------
        statistics : dict or None
            Output of :meth:`domain_statistics`, calculated if None
        bin_width : int
            Width of the bins in lipids. The bins are the same in both panels and cover the largest domain.
        leaflet_names : sequence of str
            Names of the two leaflets in the titles, e.g. ``("exoplasmic", "cytoplasmic")``
        filename : str or None
            Save the figure to this file

        Returns
        -------
        figure : matplotlib.figure.Figure
        """
        statistics = self.domain_statistics() if statistics is None else statistics
        sizes = [np.asarray(values) for values in statistics["sizes"]]
        max_size = max((values.max() for values in sizes if len(values)), default=0)
        x_max = max_size + bin_width - max_size % bin_width  # rounded up to the next multiple of bin_width
        bins = np.arange(0, x_max + bin_width, bin_width)
        return self._plot_domain_histograms(sizes, bins, x_min=0, x_max=x_max, leaflet_names=leaflet_names,
                                            title="Size of ordered domains", xlabel="Number of lipids in domain",
                                            mean_format="{:.0f}", filename=filename)

    def plot_domain_numbers(self, statistics: Optional[dict] = None,
                            leaflet_names: Sequence[str] = ("upper", "lower"), filename: Optional[str] = None):
        """
        Distributions of the number of ordered domains per frame in the upper (left) and lower (right) leaflet, with
        the mean number as a dashed line. Frames without a domain are part of the mean, but not of the histogram,
        which starts at one domain.

        Parameters
        ----------
        statistics : dict or None
            Output of :meth:`domain_statistics`, calculated if None
        leaflet_names : sequence of str
            Names of the two leaflets in the titles, e.g. ``("exoplasmic", "cytoplasmic")``
        filename : str or None
            Save the figure to this file

        Returns
        -------
        figure : matplotlib.figure.Figure
        """
        statistics = self.domain_statistics() if statistics is None else statistics
        numbers = np.asarray(statistics["numbers"])
        numbers = [numbers[:, leaflet] for leaflet in range(2)]
        x_max = max(int(numbers[0].max(initial=0)), int(numbers[1].max(initial=0)), 2)
        bins = np.arange(1, x_max + 1)
        figure = self._plot_domain_histograms(numbers, bins, x_min=1, x_max=x_max, leaflet_names=leaflet_names,
                                              title="Number of ordered domains", xlabel="Number of domains",
                                              mean_format="{:.2f}", filename=None)
        if x_max <= 10:
            for ax in figure.axes:
                ax.set_xticks(np.arange(1, x_max + 1))
        if filename is not None:
            figure.savefig(filename)
        return figure

    @staticmethod
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
    def _plot_domain_histograms(values, bins, x_min, x_max, leaflet_names, title, xlabel, mean_format, filename):
        """
        Histograms of one quantity of the upper and lower leaflet with common bins and axis limits
        """
        y_max = max(np.histogram(data, bins=bins)[0].max() for data in values)
        figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
        for ax, data, name in zip(axes, values, leaflet_names):
            ax.hist(data, bins=bins, edgecolor="black", alpha=0.7, color="b")
            ax.set_title(f"{title} in {name} leaflet")
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(0, y_max + 100)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Occurrences")
            if len(data):
                mean = data.mean()
                ax.axvline(mean, color="black", linestyle="--", linewidth=2, label=f"Mean = {mean_format.format(mean)}")
                ax.legend()
        if filename is not None:
            figure.savefig(filename)
        return figure
