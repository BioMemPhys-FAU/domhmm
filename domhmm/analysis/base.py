"""
DomHMM --- :mod:`domhmm.analysis.LeafletAnalysisBase`
===========================================================

This module contains the :class:`LeafletAnalysisBase` class.

"""

# ----PYTHON---- #
import logging
import sys
from typing import Union, Dict, Any

import numpy as np
import sklearn
from MDAnalysis.analysis import distances
# ----MDANALYSIS---- #
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.leaflet import LeafletFinder
# if TYPE_CHECKING:
from MDAnalysis.core.universe import Universe, AtomGroup
from MDAnalysis.lib.mdamath import triclinic_vectors

# Module logger, child of the package logger "domhmm" (configured by configure_logging)
log = logging.getLogger(__name__)


def configure_logging(verbose):
    """
    Configure the output of DomHMM's logger "domhmm".

    DomHMM never changes the root logger, which belongs to the user's script. With ``verbose=True``, the "domhmm"
    logger reports INFO messages (progress of the analysis). If the user has not configured logging (the root logger has
    no handlers), a handler printing to stdout is added once; otherwise the messages are passed on to the user's
    handlers, so they are not printed twice. With ``verbose=False``, only warnings and errors are reported.

    Parameters
    ----------
    verbose : bool
        Report the progress of the analysis
    """
    logger = logging.getLogger("domhmm")
    own_handlers = [handler for handler in logger.handlers if getattr(handler, "domhmm_verbose", False)]
    if verbose:
        logger.setLevel(logging.INFO)
        if not own_handlers and not logging.getLogger().handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
            handler.domhmm_verbose = True
            logger.addHandler(handler)
    else:
        logger.setLevel(logging.WARNING)
        for handler in own_handlers:
            logger.removeHandler(handler)


class LeafletAnalysisBase(AnalysisBase):
    """
    LeafletAnalysisBase class.

    This class marks the start point for each analysis method. 

    It connects to the MDAnalysis core library, setups the MDAnalysis universe, and provides coordinates for each
    membrane leaflet.

    Parameters
    ----------
    universe_or_atomgroup: :class:`~MDAnalysis.core.universe.Universe` or :class:`~MDAnalysis.core.groups.AtomGroup`
        Universe or group of atoms to apply this analysis to.
        If a trajectory is associated with the atoms,
        then the computation iterates over the trajectory.
    membrane_select: str
        Membrane selection query for analysis of simulation trajectories.
    gmm_kwargs: Optional[Dict]
        Optional parameter for Gaussian mixture model function.
    hmm_kwargs: Optional[Dict]
        Optional parameter for Hidden Markov model function.
    leaflet_kwargs: Optional[dict]
        dictionary containing additional arguments for the MDAnalysis LeafletFinder. If None (default), the head group
        atoms defined in ``heads`` are selected and periodic boundary conditions are used
        (``{"select": "(name PO4 and resname DPPC) or ...", "pbc": True}``) with LeafletFinder's default cutoff.
    leaflet_select: Union["auto", List[AtomGroup], List[str]]
        Leaflet selection for lipids: "auto" (default) for the automatic assignment via LeafletFinder, or a list of two
        AtomGroups or two selection strings (upper leaflet first) containing only the head group atoms
    heads: Dict[str, Any]
        dictionary containing residue name and atom selection for lipid head groups
    tails: Dict[str, Any]
        dictionary containing residue name and atom selection for lipid tail groups
    sterol_heads: Dict[str, Any]
        dictionary containing residue name and atom selection for sterol head groups
    sterol_tails: Dict[str, Any]
         dictionary containing residue name and atom selection for sterol tail groups
         (head as first, tail beginning as second)
    tmd_protein_list: Union["auto", List[AtomGroup], List[str]]
         Transmembrane domain protein list to include area per lipid calculation
    frac: float
        fraction of box length in x and y outside the unit cell considered for Voronoi calculation
    p_value: float
        p_value for z_score calculation
    lipid_leaflet_rate: Union[None, int]
        Frame rate for checking lipids leaflet assignments via LeafletFinder. None (default) assigns the lipids once,
        1 updates the assignment in every analysed frame to follow lipid flip-flops
    sterol_leaflet_rate: int
        Frame rate for checking sterols leaflet assignments, based on the distance of each sterol head group to the
        head groups of both leaflets (default 1, i.e. every analysed frame)
    asymmetric_membrane: bool
        Asymmetric membrane option to train models by separated data w.r.t. leaflets
    use_average_getis_ord: bool
        If True, use the classical Getis Ord statistic, else use the scheme proposed by Trollmann & Böckmann (2024)
    verbose: bool
        Print step progress, warnings and errors (default True)
    result_plots: bool
        Creating plots of intermediate results and saving in pdf format
    trained_hmms: dict
        User-specific HMM (e.g., pre-trained on another simulation)
    do_clustering: bool
        Perform the hierarchical clustering for each frame
    parallel_clustering: bool
        Perform the hierarchical clustering in parallel on all available CPU cores via joblib (default True)
    n_init_hmm: int
        Number of repeats for HMM model trainings
    seed: Union[None, int]
        Seed for the random number generator that controls all stochastic steps of the analysis: the initialization
        of the Gaussian mixture models and the hidden Markov models, and the permutations used for the significance
        thresholds of the Getis-Ord statistic. Two runs with the same seed, input and settings give identical
        results. If None (default), a random seed is drawn, logged, and stored in ``results["seed"]`` so that the
        run can be repeated.

    Attributes
    ----------
    universe_or_atomgroup: :class:`~MDAnalysis.core.universe.Universe`
        The universe to which this analysis is applied
    atomgroup: :class:`~MDAnalysis.core.groups.AtomGroup`
        The atoms to which this analysis is applied
    results: :class:`~MDAnalysis.analysis.base.Results`
        results of calculation are stored here, after calling
        :meth:`.run`
    start: Optional[int]
        The first frame of the trajectory used to compute the analysis
    stop: Optional[int]
        The frame to stop at for the analysis
    step: Optional[int]
        Number of frames to skip between each analyzed frame
    n_frames: int
        Number of frames analysed in the trajectory
    times: numpy.ndarray
        array of Timestep times. Only exists after calling
        :meth:`.run`
    frames: numpy.ndarray
        array of Timestep frame indices. Only exists after calling
        :meth:`.run`
    seed: int
        Seed of the random number generator used by the analysis (either the user-provided one or a drawn one)
    """

    def __init__(
            self,
            universe_or_atomgroup: Union["Universe", "AtomGroup"],
            membrane_select: str = "all",
            gmm_kwargs: Union[None, dict] = None,
            hmm_kwargs: Union[None, dict] = None,
            leaflet_kwargs: Dict[str, Any] = None,
            leaflet_select: Union[None, "AtomGroup", str, list] = "auto",
            heads: Dict[str, Any] = None,
            tails: Dict[str, Any] = None,
            sterol_heads: Dict[str, Any] = None,
            sterol_tails: Dict[str, Any] = None,
            tmd_protein_list: Union[None, "AtomGroup", str, list] = None,
            frac: float = 0.5,
            p_value: float = 0.05,
            lipid_leaflet_rate: Union[None, int] = None,
            sterol_leaflet_rate: int = 1,
            asymmetric_membrane: bool = False,
            verbose: bool = True,
            use_average_getis_ord = False,
            result_plots: bool = False,
            trained_hmms: Dict[str, Any] = None,
            n_init_hmm: int = 2,
            do_clustering: bool = True,
            parallel_clustering: bool = True,
            seed: Union[None, int] = None,
            **kwargs
    ):
        # Configure the output first, so that also the messages of the initialization are shown with verbose=True
        configure_logging(verbose)
        # the below line must be kept to initialize the AnalysisBase class!
        super().__init__(universe_or_atomgroup.trajectory, **kwargs)
        # after this you will be able to access `self.results`
        # `self.results` is a dictionary-like object
        # that can be used to store and retrieve results
        # See more at the MDAnalysis documentation:
        # https://docs.mdanalysis.org/stable/documentation_pages/analysis/base.html?highlight=results#MDAnalysis.analysis.base.Results
        self.resid_tails_selection = {}
        self.universe = universe_or_atomgroup.universe
        self.membrane = universe_or_atomgroup.select_atoms(membrane_select)
        self.membrane_unique_resids = np.unique(self.membrane.resids)
        self.resids_index_map = {resid: idx for idx, resid in enumerate(self.membrane_unique_resids)}
        self.index_resid_map = {idx: resid for idx, resid in enumerate(self.membrane_unique_resids)}
        self.heads = {} if heads is None else heads
        self.tails = {} if tails is None else tails
        self.sterol_heads = {} if sterol_heads is None else sterol_heads
        self.sterol_tails = {} if sterol_tails is None else sterol_tails
        self.lipid_leaflet_rate = self._check_rate(lipid_leaflet_rate, "lipid_leaflet_rate", allow_none=True)
        self.sterol_leaflet_rate = self._check_rate(sterol_leaflet_rate, "sterol_leaflet_rate", allow_none=False)
        self.frac = frac
        self.p_value = p_value
        self.asymmetric_membrane = asymmetric_membrane
        self.verbose = verbose
        self.result_plots = result_plots
        self.tmd_protein = None
        self.n_init_hmm = n_init_hmm
        self.use_average_getis_ord = use_average_getis_ord
        self.do_clustering = do_clustering
        self.parallel_clustering = parallel_clustering
        self.seed = self._check_seed(seed)
        log.info("Random seed of the analysis: %s (pass seed=%s to reproduce this run).", self.seed, self.seed)
        # Random number generator for all stochastic steps. It is re-created from the seed at the beginning of the
        # conclusion step, so that repeated calls of run() on the same object give identical results.
        self._rng = np.random.default_rng(self.seed)
        trained_hmms = {} if trained_hmms is None else trained_hmms

        assert heads.keys() == tails.keys(), "Heads and tails don't contain same residue names"
        if leaflet_kwargs is not None:
            self.leaflet_kwargs = leaflet_kwargs
        else:
            select_str_list = [f"(name {head_str} and resname {residue_str})"
                               for residue_str, head_str in heads.items()]
            select_str = " or ".join(select_str_list)
            self.leaflet_kwargs = {"select": select_str, "pbc": True}

        self.n_leaflets = 0

        if gmm_kwargs is None:
            self.gmm_kwargs = {"tol": 1E-4, "init_params": 'random_from_data', "verbose": 0,
                               "max_iter": 10000, "n_init": 20,
                               "warm_start": False, "covariance_type": "full"}
        else:
            self.gmm_kwargs = gmm_kwargs

        if hmm_kwargs is None:
            self.hmm_kwargs = {"verbose": False, "tol": 1E-4, "n_iter": 2000,
                               "algorithm": "viterbi", "covariance_type": "full",
                               "init_params": "st", "params": "stmc"}
        else:
            self.hmm_kwargs = hmm_kwargs

        # Check assumptions on the simulation box and the head group selections
        self.check_box(self.universe.dimensions)
        self.check_head_atoms()

        # -----------------------------------------------------------------LEAFLETS----------------------------------- #

        if isinstance(leaflet_select, list):
            # If the argument leaflet_select is a list, the user specified their own leaflet selection. The code
            # checks if there are exactly two groups and raises an assertion if not. It then stores the provided
            # AtomGroup in a dictionary, or creates the AtomGroup with a provided selection string and stores it in
            # the dictionary.

            assert len(leaflet_select) == 2, (
                f"A bilayer is required. {len(leaflet_select)} entries found in leaflet_select list.")

            # Initialize empty dictionary to store AtomGroups
            self.leaflet_selection_no_sterol = {}

            # Iterate over both entries
            for i in range(2):
                # MDAnalysis.AtomGroup was provided as input
                if isinstance(leaflet_select[i], AtomGroup):
                    self.leaflet_selection_no_sterol[str(i)] = leaflet_select[i]
                # Character string was provided as input, assume it contains a selection for an MDAnalysis.AtomGroup
                elif isinstance(leaflet_select[i], str):
                    # Try to create a MDAnalysis.AtomGroup, raise a ValueError if not selection group could be provided
                    try:
                        self.leaflet_selection_no_sterol[str(i)] = self.universe.select_atoms(leaflet_select[i])
                    except Exception as e:
                        raise ValueError("Please provide a valid MDAnalysis selection string!") from e
                else:
                    raise ValueError("Please provide an MDAnalysis.AtomGroup or a valid MDAnalysis selection string!")

                # Iterate over sterol compounds and check if it is part of the phospholipid leaflet assignment
                for rsn, _ in self.sterol_heads.items():
                    if rsn in self.leaflet_selection_no_sterol[str(i)].residues.resnames:
                        raise ValueError(
                            f"Sterol {rsn} should not be part of the initial leaflet identification! Sterols will be "
                            f"assigned automatically.")

            # Manual leaflet selections must contain exactly the head group atoms defined in 'heads'
            self.check_manual_leaflets(self.leaflet_selection_no_sterol)

            # Leaflet "0" is treated as the upper and leaflet "1" as the lower leaflet throughout DomHMM
            self.check_leaflet_assignment(self.leaflet_selection_no_sterol)

        elif isinstance(leaflet_select, str) and leaflet_select.lower() == "auto":
            # 'auto' should trigger an automated leaflet assignment pipeline
            # (e.g., LeafletFinder provided by MDAnalysis)
            self.leaflet_selection_no_sterol = self.get_leaflets()
            log.info("Leaflet selection is done with automatic leaflet assignment via LeafletFinder.")
        else:
            # An unknown argument is provided for leaflet_select
            raise ValueError(
                "No leaflet assigned! Please provide a list containing either two MDAnalysis.AtomGroup objects, "
                "two valid MDAnalysis selection strings, or 'auto' to trigger automatic leaflet assignment.")

        # -----------------------------------------------------------------Transmembrane Domains --------------------- #
        if isinstance(tmd_protein_list, list):
            # Initialize empty dictionary to store AtomGroups
            self.tmd_protein = {"0": [], "1": []}
            for each in tmd_protein_list:
                if not isinstance(each, dict):
                    raise ValueError(
                        "Entry for each TDM protein should be a dictionary in the format {'0': ..., '1': ...} "
                        "where 0 for upper leaflet and 1 for lower leaflet.")
                for leaflet, query in each.items():
                    if leaflet not in ["0", "1"]:
                        raise ValueError(
                            "Entry for each TDM protein should be a dictionary in the format {'0': ..., '1': ...} "
                            "where 0 for upper leaflet and 1 for lower leaflet.")
                    if isinstance(query, AtomGroup):
                        self.tmd_protein[leaflet].append(query)
                    # Character string was provided as input, assume it contains a selection for an MDAnalysis.AtomGroup
                    elif isinstance(query, str):
                        # Try to create a MDAnalysis.AtomGroup, raise a ValueError if not selection group could be
                        # provided
                        try:
                            self.tmd_protein[leaflet].append(self.universe.select_atoms(query))
                        except Exception as e:
                            raise ValueError("Please provide a valid MDAnalysis selection string!") from e
                    else:
                        raise ValueError(
                            "TDM Protein list should contain AtomGroup from MDAnalysis universe or a string "
                            "query for MDAnalysis selection.")
        elif tmd_protein_list is not None:
            # An unknown argument is provided for tdm_protein_list
            raise ValueError(
                "Please provide tdm_protein_list in list format such as [{'0': upper leaflet related 3 atom, "
                "'1': lower leaflet related 3 atom }, {'0': ..., '1': ...}]. Every dictionary stands for an "
                "individual transmembrane protein.")
        # -----------------------------------------------------------------HMMs--------------------------------------- #

        # Check for user-specified trained HMM
        if not any(trained_hmms):
            # Carry on if there is no trained HMM provided -> Will train HMM(s) later on
            self.trained_hmms = trained_hmms

        else:
            # User-specified trained HMM provided, check for consistency with expected format

            # Check for assymmetric membrane
            if self.asymmetric_membrane:
                # Asymmetric membrane functionality was triggered! Assuming same/different lipid types per leaflet
                # Structure of the expected dictionary: {ResnameA: {0: HMM0A, 1: HMM1A}, ResnameB: {0: HMM0B,
                # 1: HMM1B}, ResnameC: {0: None, 1: HMM1B}, ...}

                # Iterate over each entry and check for validity of input
                for lipid, hmms in zip(trained_hmms.keys(), trained_hmms.values()):

                    # Expected format of object "hmms" right now: {0: HMM0X, 1: HMM1X}

                    assert lipid in self.membrane.residues.resnames, f"{lipid} not found in membrane. Maybe a typo?"

                    # Check if correct number of HMMs per lipid is given
                    assert len(
                        hmms.keys()) == 2, (f'Too many/less HMMs provided for lipid type {lipid}.'
                                            + "\nPlease provide exactly two ({0:...,1:...}) or do not trigger "
                                              "'asymmetric_membrane'!\nIf a lipid is not present in one leaflet, "
                                              "use 'None'.")

                    # Check for correct labelling of leaflets
                    assert (0 in hmms.keys()) and (
                            1 in hmms.keys()), "Provide suitable keys (i.e., 0, 1) for the leaflets!"

                    # Iterate over leaflets
                    for leaflet in range(2):

                        # Expected format of object "hmms[leaflet]" right now: HMMYX

                        # If a lipid is not present in one of the leaflets a None is expected instead of a trained HMM
                        if hmms[leaflet] is None:
                            # If no HMM was provided then this lipid should be not part of this leaflet. Sterols are
                            # expected to flip, therefore always two HMM should be provided for sterol types...
                            assert (lipid not in self.leaflet_selection_no_sterol[
                                str(leaflet)].residues.resnames and lipid not in self.sterol_heads.keys()), \
                                (f"Found lipid {lipid} in leaflet {leaflet}, but no HMM was found!\nPlease provide a "
                                 f"valid HMM for this lipid in this leaflet!\nNote, for sterols always two HMMs are "
                                 f"expected!")

                            # If everything is fine carry on with next leaflet/lipid
                            continue

                        # Check if lipid is in this leaflet or if lipid is a sterol
                        assert lipid in self.leaflet_selection_no_sterol[
                            str(leaflet)].residues.resnames or lipid in self.sterol_heads.keys(), \
                            (f"Could not find lipid/sterol {lipid} in leaflet {leaflet}. Provide only HMMs for lipids "
                             f"that are present in this leaflet!")

                        # If all checks passed, we can assume that "something" should be and is present. Now,
                        # check the validity of the provided object
                        try:
                            # Try to sample something from HMM to check if it is fitted
                            hmms[leaflet].sample(n_samples=1)
                        except Exception as hmmerror:
                            raise ValueError(
                                f"HMM check failed with {hmmerror}! Could not sample a single point from the provided "
                                f"HMM for lipid {lipid} in leaflet {leaflet}. Check your model!") from hmmerror

                # If everthing works until here, it is assumed that all provided HMMs are valid and can be used later on
                self.trained_hmms = trained_hmms

            else:
                # Symmetric membrane is assumed!
                # Assuming same lipid types per leaflet
                # Structure of the expected dictionary: {ResnameA: HMMA, ResnameB: HMMB, ResnameC: HMMC, ...}

                # Iterate over each entry and check for validity of input
                for lipid, hmms in zip(trained_hmms.keys(), trained_hmms.values()):

                    assert lipid in self.membrane.residues.resnames, f"{lipid} not found in membrane. Maybe a typo?"

                    # If all checks passed, we can assume that "something" should be and is present. Now, check
                    # the validity of the provided object
                    try:
                        # Try to sample something from HMM to check if it is fitted
                        hmms.sample(n_samples=1)
                    except sklearn.exceptions.NotFittedError as hmmerror:
                        raise ValueError(
                            f"HMM check failed with {hmmerror}! Could not sample a single point from the provided HMM "
                            f"for lipid {lipid}. Check your model!") from hmmerror

                # If everthing works until here, it is assumed that all provided HMMs are valid and can be used later on
                self.trained_hmms = trained_hmms

        # --------------------------------------HOUSE KEEPING-------------------------------------- #

        # Save unique residue names
        _, idx = np.unique(self.membrane.resnames, return_index=True)
        self.unique_resnames = self.membrane.resnames[np.sort(idx)]

        # Get residues ids in upper and lower leaflet -> self.leaflet_resids
        self.residue_ids = self.get_resids()

        # Get dictionary with selection of head- and tailgroups in upper and lower leaflets
        self.resid_tails_selection = self.get_lipid_tails()

        self.sterol_tails_selection = self.get_sterol_tails()

        self.all_heads = self.get_heads()

    @staticmethod
    def _check_seed(seed):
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

    @staticmethod
    def _check_rate(rate, name, allow_none):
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

    @staticmethod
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

    def get_leaflets(self):

        """
        Automatically assign non-sterol compounds to the upper and lower leaflet of a bilayer using the
        MDAnalysis.LeafletFinder.

        LeafletFinder returns its groups in an order that depends on the order of the lipids in the topology. To make
        the labels independent of the input files, the two groups are sorted afterwards by their (periodic) position
        along the z-axis: leaflet "0" is always the upper leaflet (larger z) and leaflet "1" the lower leaflet.
        This assumes a planar bilayer whose normal is parallel to the z-axis.
        """

        # Call LeafletFinder to get upper and lower leaflets
        leafletfinder = LeafletFinder(self.universe, **self.leaflet_kwargs)

        # Check for two leaflets
        self.n_leaflets = len(leafletfinder.groups())
        if self.n_leaflets != 2:
            raise ValueError(
                f"Bilayer is required, but LeafletFinder found {self.n_leaflets} groups in frame "
                f"{self.universe.trajectory.ts.frame}. This can happen for membranes with pores, strong undulations, "
                f"lipids undergoing flip-flop, or an unsuitable cutoff. Adjust 'leaflet_kwargs' (e.g. 'cutoff') or "
                f"provide the leaflets manually via 'leaflet_select'.")

        # Init empty dict to store AtomGroups -> That would be not necessary, but I want the same variables for the
        # user specified case or the automatic case
        leaflet_selection = {}

        # Iterate over found groups
        for idx, leafgroup in enumerate(leafletfinder.groups_iter()):
            leaflet_selection[str(idx)] = leafgroup

        # Make the labels independent of the topology order: "0" = upper leaflet, "1" = lower leaflet
        if self.leaflet_separation(leaflet_selection) < 0:
            leaflet_selection["0"], leaflet_selection["1"] = leaflet_selection["1"], leaflet_selection["0"]

        # Sanity check of the LeafletFinder result
        self.check_leaflet_assignment(leaflet_selection)

        return leaflet_selection

    @staticmethod
    def _z_period(atomgroup):
        """
        Periodicity of the box along z (z-component of the third box vector), or None if no box is defined.
        """
        box = atomgroup.dimensions
        if box is None or not np.all(box[:3] > 0):
            return None
        return triclinic_vectors(box)[2, 2]

    @staticmethod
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
        lz = LeafletAnalysisBase._z_period(atomgroup)
        if lz is None:
            return z.mean()
        theta = 2 * np.pi * z / lz
        angle = np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())
        return (angle * lz / (2 * np.pi)) % lz

    @staticmethod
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
        dz = (LeafletAnalysisBase.leaflet_z_center(leaflet_selection["0"]) -
              LeafletAnalysisBase.leaflet_z_center(leaflet_selection["1"]))
        lz = LeafletAnalysisBase._z_period(leaflet_selection["0"])
        if lz is not None:
            dz -= lz * np.round(dz / lz)
        return dz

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
        dz = self.leaflet_separation(leaflet_selection)
        midplane = self.leaflet_z_center(lower) + 0.5 * dz
        lz = self._z_period(upper)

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

    def get_leaflets_sterol(self):

        """
        Assign sterol compounds to the upper and lower leaflet of a bilayer using a distance cut-off.
        """

        # Copy dict for leaflet selection without sterols, only the AtomGroups in the copied dict should be updated
        leaflet_selection = self.leaflet_selection_no_sterol.copy()

        # Iterate over each type of sterol in the membrane
        for rsn, head in self.sterol_heads.items():
            sterol = self.universe.select_atoms(f"resname {rsn} and name {head}")
            upper_sterol = distances.distance_array(reference=sterol,
                                                    configuration=self.leaflet_selection_no_sterol['0'],
                                                    box=self.universe.trajectory.ts.dimensions)
            lower_sterol = distances.distance_array(reference=sterol,
                                                    configuration=self.leaflet_selection_no_sterol['1'],
                                                    box=self.universe.trajectory.ts.dimensions)

            # ...determining the minimum distance to each leaflet for each cholesterol,...
            upper_sterol = np.min(upper_sterol, axis=1)
            lower_sterol = np.min(lower_sterol, axis=1)

            # ...the assignment is finished by checking for which leaflet the minimum distance is smallest.
            upper_sterol = sterol[upper_sterol < lower_sterol]
            lower_sterol = sterol.difference(upper_sterol)

            # Merge the atom selections for the phospholipids and cholesterol. "+" just adds the second selection on
            # top of the former one.
            leaflet_selection['0'] += upper_sterol
            leaflet_selection['1'] += lower_sterol

        leaflet_selection['0'] = leaflet_selection['0'][np.argsort(leaflet_selection['0'].resids)]
        leaflet_selection['1'] = leaflet_selection['1'][np.argsort(leaflet_selection['1'].resids)]

        return leaflet_selection

    def get_resids(self):
        """
        Retrieve the residue indices for each residue and store it in a new dictionary.

        Returns
        ---------- 
        residue_ids: dict
            dictionary for each residue containing residue ids of it.
        """

        # Init empty dict to store atom selection of resids
        residue_ids = {}

        # Iterate over found leaflets
        for resname, head in self.heads.items():
            query_str = f"name {head} and resname {resname}"
            residue_ids[resname] = self.universe.select_atoms(query_str).resids
        for resname, head in self.sterol_heads.items():
            query_str = f"name {head} and resname {resname}"
            residue_ids[resname] = self.universe.select_atoms(query_str).resids
        return residue_ids

    def get_heads(self):
        """
        Make an atomgroup containing all head groups (lipids + sterols).

        Returns
        ----------
        all_heads: MDAnalysis.AtomGroup
            AtomGroup containing headgroups of all lipids and sterols
        """

        # Init empty dict to store atom selection of resids
        selection_strings = []

        # Iterate over found leaflets
        for resname, head in self.heads.items():
            selection_strings.append(f"(name {head} and resname {resname})")
        for resname, head in self.sterol_heads.items():
            selection_strings.append(f"(name {head} and resname {resname})")

        if selection_strings:
            all_heads = self.universe.select_atoms(" or ".join(selection_strings))
        else:
            all_heads = self.universe.atoms[:0]

        return all_heads

    def get_sterol_tails(self):
        """
        Make atomgroups for sterols

        Attributes
        ----------
        sterols_tail: dict
            dictionary containing the tail atomgroups for each sterol

        """

        # Init empty dicts
        sterols_tail = {}

        # Iterate over sterols -> user input
        for sterol, tail in self.sterol_tails.items():
            # Make atom group for sterol tail selection
            tail_sele_str = 'name ' + ' or name '.join(tail)
            tail_sele_str = f'resname {sterol} and ({tail_sele_str})'
            sterols_tail[sterol] = self.universe.select_atoms(tail_sele_str)
        return sterols_tail

    def get_lipid_tails(self):

        """
        Make atomgroups for tailgroups for each chain of residues

        Attributes
        ----------
        self.resid_tails_selection: dict
            dictionary containing the tail atomgroups for all residues each tail
        """
        # Temporary dictionary for query collection of tails
        resid_tails_selection = {}
        tail_select_list = {}
        # Iterate over lipid types
        for resname in self.tails.keys():
            # Make for every type an extra dictionary
            # Iterate over tails (e.g. for standard phospholipids that 2)
            for i, tail in enumerate(self.tails[resname]):
                # Prepare a MDAnalysis selection string (I.e. ['C22', 'H2R'] -> 'name C22 or name H2R')
                tail_sele_str = 'name ' + ' or name '.join(tail)
                # Select for correct lipid type
                # (I.e. I.e. ['C22', 'H2R'] -> 'name C22 or name H2R' -> 'resname POPC and ('name C22 or name H2R')')
                tail_sele_str = f'(resname {resname} and ({tail_sele_str}))'
                tail_select_list.setdefault(i, []).append(tail_sele_str)
        # Create tail selection dictionary for each chain
        for i, query_list in tail_select_list.items():
            query = " or ".join(query_list)
            resid_tails_selection[i] = self.universe.select_atoms(query)
        return resid_tails_selection
