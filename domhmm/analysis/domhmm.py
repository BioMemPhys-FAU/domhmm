"""
PropertyCalculation --- :mod:`domhmm.analysis.domhmm`
=====================================================

This module contains the :class:`PropertyCalculation` class.
"""
import logging

import numpy as np
from hmmlearn.hmm import GaussianHMM
from hmmlearn.utils import fill_covars
from joblib import Parallel, cpu_count, delayed
from matplotlib.backends.backend_pdf import PdfPages
from scipy.sparse import csr_array
from sklearn import mixture
from tqdm import tqdm

from . import algorithms, helpers, plots
from .base import LeafletAnalysisBase, configure_logging
from .result import DomHMMResult

log = logging.getLogger(__name__)


class PropertyCalculation(LeafletAnalysisBase):
    """
    The DirectorOrder class calculates an order parameter for each selected lipid according to the formula:
        P2 = 0.5 * (3 * cos(a)^2 - 1), (1)
    where an is the angle between a pre-defined director in the lipid (e.g. C-H or CC) and a reference axis.
    """

    def _prepare(self):
        """
        Prepare results array before the calculation of the height spectrum begins
        """
        # Apply the verbose option again, in case it was changed after the initialization
        configure_logging(self.verbose)
        log.info("Preparation Step")
        # Initialize result storage dictionaries
        self.results.train_data_per_type = {}
        self.results.GMM = {}
        self.results.HMM = {}
        self.results.HMM_Pred = {}
        self.results.Getis_Ord = {}
        self.max_tail_len = -1
        for _, each in self.tails.items():
            self.max_tail_len = max(self.max_tail_len, len(each))

        # Total number of parameters are area per lipid + order parameter for each tail = max_tail_len + 1
        self.results.train = np.zeros(
            (len(self.membrane_unique_resids), self.n_frames, 1 + self.max_tail_len + len(self.sterol_heads)),
            dtype=np.float32)
        # Initialize weight matrix storage for each leaflet.
        setattr(self.results, "upper_weight_all", [])
        setattr(self.results, "lower_weight_all", [])

        # Initialized leaflet assignment array for each frame
        self.leaflet_assignment = np.zeros((len(self.membrane_unique_resids), self.n_frames), dtype=np.int32)

        # Head group positions, box dimensions and centers of the transmembrane domains of every analysed frame. They
        # are part of the DomHMMResult (see get_result), which does not need the universe for the post-analysis.
        head_atoms = self.all_heads[np.isin(self.all_heads.resids, self.membrane_unique_resids)]
        self._head_atoms = head_atoms
        self._head_idx = helpers.get_residue_idx(self.resids_index_map, head_atoms.resids)
        self.head_positions = np.full((len(self.membrane_unique_resids), self.n_frames, 3), np.nan, dtype=np.float32)
        self.box_dimensions = np.zeros((self.n_frames, 6), dtype=np.float32)
        if self.tmd_protein is not None:
            n_proteins = max(len(self.tmd_protein["0"]), len(self.tmd_protein["1"]))
            self.protein_positions = np.full((self.n_frames, n_proteins, 2, 3), np.nan, dtype=np.float32)
        else:
            self.protein_positions = None

    def order_parameter(self):
        """
        Calculation of scc order parameter for each chain of each residue.
        """
        flat_sterol_idx = []
        # Iterate over each tail with chain id
        for chain, tail in self.resid_tails_selection.items():
            # SCC calculation
            s_cc = algorithms.calc_order_parameter(tail)
            idx = helpers.get_residue_idx(self.resids_index_map, np.unique(tail.resids))
            self.results.train[idx, self.index, 1 + chain] = s_cc
        for i, (_, tail) in enumerate(self.sterol_tails_selection.items()):
            s_cc = algorithms.calc_order_parameter(tail)
            idx = helpers.get_residue_idx(self.resids_index_map, np.unique(tail.resids))
            # Check s_cc < -0.25 mark as NaN in training data and return indexes of these lipids
            flat_scc = np.where(s_cc < -0.25)[0]
            # Accumulate indices of flat sterols across all sterol species.
            flat_sterol_idx.extend(idx[flat_scc])
            s_cc[flat_scc] = None
            self.results.train[idx, self.index, 1 + self.max_tail_len + i] = s_cc
        return flat_sterol_idx

    def _single_frame(self):
        """
        Calculate data from a single frame of the trajectory.
        """
        # Get number of frame from trajectory
        self.frame = self.universe.trajectory.ts.frame
        # Calculate correct index if skipping step not equals 1 or start point not equals 0
        self.index = (self.frame - self.start) // self.step

        # Update leaflet assignment (if leaflet_frame_rate is None, leaflets will never get updated during analysis)
        if self.lipid_leaflet_rate is not None and not self.index % self.lipid_leaflet_rate:
            # Call leaflet assignment functions for non-sterol and sterol compounds
            self.leaflet_selection_no_sterol = self.get_leaflets()
            self.leaflet_selection = self.get_leaflets_sterol()

            # Write assignments to array
            assignment_index = int(self.index / self.lipid_leaflet_rate)
            start_index = assignment_index * self.lipid_leaflet_rate
            end_index = (assignment_index + 1) * self.lipid_leaflet_rate
            end_index = min(end_index, self.leaflet_assignment.shape[1])

            uidx = helpers.get_residue_idx(self.resids_index_map, self.leaflet_selection["0"].resids)
            lidx = helpers.get_residue_idx(self.resids_index_map, self.leaflet_selection["1"].resids)

            self.leaflet_assignment[lidx, start_index:end_index] = 1
            self.leaflet_assignment[uidx, start_index:end_index] = 0

        # Update sterol assignment. Don't do the update if it was already done in the if-statement before
        if not self.index % self.sterol_leaflet_rate and (
                self.lipid_leaflet_rate is None or self.index % self.lipid_leaflet_rate):
            # Call leaflet assignment function for sterol compounds
            self.leaflet_selection = self.get_leaflets_sterol()

            # Write assignments to array
            assignment_index = int(self.index / self.sterol_leaflet_rate)
            start_index = assignment_index * self.sterol_leaflet_rate
            end_index = (assignment_index + 1) * self.sterol_leaflet_rate
            end_index = min(end_index, self.leaflet_assignment.shape[1])

            uidx = helpers.get_residue_idx(self.resids_index_map, self.leaflet_selection["0"].resids)
            lidx = helpers.get_residue_idx(self.resids_index_map, self.leaflet_selection["1"].resids)

            self.leaflet_assignment[uidx, start_index:end_index] = 0
            self.leaflet_assignment[lidx, start_index:end_index] = 1

        if self.leaflet_selection["0"].select_atoms("group leaf1", leaf1=self.leaflet_selection["1"]):
            raise ValueError("Atoms in both leaflets !")

        # Residue indices of the current leaflet assignment. They are needed in every frame, also in frames without a
        # leaflet update (sterol_leaflet_rate or lipid_leaflet_rate > 1).
        uidx = helpers.get_residue_idx(self.resids_index_map, self.leaflet_selection["0"].resids)
        lidx = helpers.get_residue_idx(self.resids_index_map, self.leaflet_selection["1"].resids)

        # Store head group positions and box dimensions of this frame
        self.head_positions[self._head_idx, self.index] = self._head_atoms.positions
        self.box_dimensions[self.index] = self.universe.trajectory.ts.dimensions

        # ------------------------------ Order parameter ------------------------------------------------------------- #
        flat_sterol_idx = self.order_parameter()
        flat_sterol_ids = [self.index_resid_map[idx] for idx in flat_sterol_idx]
        # Assign -1 in leaflet_assignment flat sterols
        self.leaflet_assignment[flat_sterol_idx, self.index] = -1
        # ------------------------------ Local Normals/Area per Lipid ------------------------------------------------ #
        boxdim = self.universe.trajectory.ts.dimensions[0:3]
        # Remove flat sterols those from coordinates and indexes for leaflets
        # Put NaN for flat lipids' APL Value
        upper_mask = ~np.isin(self.leaflet_selection["0"].resids, flat_sterol_ids)
        upper_coor_xy = self.leaflet_selection["0"][upper_mask].positions
        uidx = uidx[upper_mask]
        lower_mask = ~np.isin(self.leaflet_selection["1"].resids, flat_sterol_ids)
        lower_coor_xy = self.leaflet_selection["1"][lower_mask].positions
        lidx = lidx[lower_mask]
        # Check Transmembrane domain existence
        if self.tmd_protein is not None:
            tmd_upper_coor_xy = np.array([helpers.pbc_center(bb) for bb in self.tmd_protein["0"]])
            # Check if dimension of coordinates is same in both array
            if tmd_upper_coor_xy.shape[1] == upper_coor_xy.shape[1]:
                upper_coor_xy = np.append(upper_coor_xy, tmd_upper_coor_xy, axis=0)
            tmd_lower_coor_xy = np.array([helpers.pbc_center(bb) for bb in self.tmd_protein["1"]])
            # Store the centers of the transmembrane domains of this frame
            self.protein_positions[self.index, :len(tmd_upper_coor_xy), 0] = tmd_upper_coor_xy.reshape(-1, 3)
            self.protein_positions[self.index, :len(tmd_lower_coor_xy), 1] = tmd_lower_coor_xy.reshape(-1, 3)
            # Check if dimension of coordinates is same in both array
            if tmd_lower_coor_xy.shape[1] == lower_coor_xy.shape[1]:
                lower_coor_xy = np.append(lower_coor_xy, tmd_lower_coor_xy, axis=0)
        upper_vor, upper_apl, upper_pbc_idx = algorithms.area_per_lipid_vor(coor_xy=upper_coor_xy, boxdim=boxdim,
                                                                            frac=self.frac)
        lower_vor, lower_apl, lower_pbc_idx = algorithms.area_per_lipid_vor(coor_xy=lower_coor_xy, boxdim=boxdim,
                                                                            frac=self.frac)
        if self.tmd_protein is not None:
            # Remove TMD Protein numbers from training data
            upper_apl = np.array(upper_apl[:-len(tmd_upper_coor_xy)])
            lower_apl = np.array(lower_apl[:-len(tmd_lower_coor_xy)])
        self.results.train[uidx, self.index, 0] = upper_apl
        self.results.train[lidx, self.index, 0] = lower_apl
        self.results.train[flat_sterol_idx, self.index, 0] = None
        # ------------------------------ Weight Matrix --------------------------------------------------------------- #
        upper_weight_matrix = algorithms.calc_weight_matrix(upper_vor, pbc_idx=upper_pbc_idx, coor_xy=upper_coor_xy)
        lower_weight_matrix = algorithms.calc_weight_matrix(lower_vor, pbc_idx=lower_pbc_idx, coor_xy=lower_coor_xy)
        if self.tmd_protein is not None:
            # Remove TMD Protein numbers from weight matrix
            upper_weight_matrix = upper_weight_matrix[:-len(tmd_upper_coor_xy), :-len(tmd_upper_coor_xy)]
            lower_weight_matrix = lower_weight_matrix[:-len(tmd_lower_coor_xy), :-len(tmd_lower_coor_xy)]

        # Keep weight matrices in scipy.sparse.csr_array format since both is sparse matrices
        self.results["upper_weight_all"].append(csr_array(upper_weight_matrix))
        self.results["lower_weight_all"].append(csr_array(lower_weight_matrix))

    def _conclude(self):
        """
        Calculate the final results of the analysis

        Extract the obtained data and put them into a clear and accessible data structure
        """
        log.info("Conclusion step is starting.")
        # Re-create the random number generator from the seed, so that every run() call with the same seed gives
        # identical models, significance thresholds and domains
        self._rng = np.random.default_rng(self.seed)
        self.results["seed"] = self.seed
        self.prepare_train_data()

        # Check for user-provided HMMs
        if not any(self.trained_hmms):
            # No user-provided HMMs, perform usual workflow
            log.info("Gaussian Mixture Model training is starting.")
            self.GMM(gmm_kwargs=self.gmm_kwargs)

            log.info("Hidden Markov Model training is starting.")
            self.HMM(hmm_kwargs=self.hmm_kwargs)
        else:
            # User-provided HMMs found, use them!
            log.info("No Gaussian Mixture Model is trained.")
            log.info("No Hidden Markov Model is trained. Instead use the user-provided HMMs.")

            # Use the provided dictionary directly, the checks for validity were already done before
            self.results['HMM'] = self.trained_hmms

            # Same workflow as in self.HMM()
            if self.result_plots:
                # Plot result of hmm
                self.plot_hmm_result()

            # Make predictions based on HMM model
            self.predict_states()

            if self.result_plots:
                # Plot prediction result
                self.predict_plot()

        log.info("Getis-Ord Statistic calculation is starting.")
        self.getis_ord()

        # The user argument do_clustering decides if the hierarchical clustering is (not) performed
        if self.do_clustering:
            log.info("Clustering is starting.")
            if self.parallel_clustering:
                self.result_clustering_parallel()
            else:
                self.result_clustering_serial()

            if self.result_plots:
                self.clustering_plot()

        print("It's done! DomHMM finished successfully. Have a nice day and enjoy your data! :-)")

    def get_result(self):
        """
        Final results of the analysis as a :class:`~domhmm.DomHMMResult`.

        The result contains all lipid-resolved data (leaflets, order states, domains, area per lipid, order
        parameters, Getis-Ord statistic, head group positions) as arrays indexed by lipid and frame, together with the
        weight matrices and the trained models. It does not reference the MDAnalysis universe, so it can be saved
        with :meth:`DomHMMResult.save() <domhmm.DomHMMResult.save>`, loaded anywhere, and analysed with
        :class:`~domhmm.DomainAnalysis`.

        Returns
        -------
        result : DomHMMResult
            Final results of the analysis
        """
        return DomHMMResult.from_analysis(self)

    def prepare_train_data(self):
        """
        Prepare train data for GMM and HMM while separating self.results.train with respect to each residue
        """
        self.results.train_data_per_type = {}
        resid_dict = {}
        for resname in self.unique_resnames:
            idx = helpers.get_residue_idx(self.resids_index_map, self.residue_ids[resname])
            resid_dict[resname] = idx
            self.results.train_data_per_type[f"{resname}"] = [[] for _ in range(3)]
        if self.asymmetric_membrane:
            # For asymmetric membranes, models will be trained for each leaflets' each residue type
            leaflet_residx = {}
            # leaflet_train_residx contains residue indexes that are not too flip-floppy for model training
            leaflet_train_residx = {}
            # Save each residues indexes with respect to leaflet assignment
            for resname, idx in resid_dict.items():
            
                # Sterols are handled separately using their
                # frame-wise leaflet assignments.
                if resname in self.sterol_heads:
                    continue
                leaflet_assign = self.leaflet_assignment[idx]
                leaflet_train_residx[resname] = {0: [], 1: []}
                leaflet_residx[resname] = {0: [], 1: []}
                for i, assign in enumerate(leaflet_assign):
                    if (assign == 0).all():
                        leaflet_train_residx[resname][0].append(idx[i])
                        leaflet_residx[resname][0].append(idx[i])
                    elif (assign == 1).all():
                        leaflet_train_residx[resname][1].append(idx[i])
                        leaflet_residx[resname][1].append(idx[i])

                    else:
                        # Determine the fraction of frames spent in the lower leaflet.
                        lower_leaflet_percentage = np.mean(assign == 1)
                    
                        # Include the phospholipid in HMM training only if it
                        # spends at least 80% of the trajectory in one leaflet.
                        if lower_leaflet_percentage >= 0.8:
                            leaflet_train_residx[resname][1].append(idx[i])
                    
                        elif lower_leaflet_percentage <= 0.2:
                            leaflet_train_residx[resname][0].append(idx[i])
                    
                        else:
                            # Frequently flipping phospholipids are excluded from
                            # model training, but remain available for prediction.
                            log.warning(
                                "Phospholipid %s (resid %s) spends less than 80%% "
                                "of the analyzed trajectory in either leaflet "
                                "(upper: %.1f%%, lower: %.1f%%). "
                                "Excluding this lipid from GMM and HMM training.",
                                resname,
                                self.index_resid_map[idx[i]],
                                100 * (1 - lower_leaflet_percentage),
                                100 * lower_leaflet_percentage,
                            )
                    
                        # For prediction, assign the phospholipid to the leaflet
                        # in which it spends the majority of the trajectory.
                        if lower_leaflet_percentage > 0.5:
                            leaflet_residx[resname][1].append(idx[i])
                        else:
                            leaflet_residx[resname][0].append(idx[i])
            
            self.leaflet_residx = leaflet_residx
            # Prepare rest of train data for each residue
            for resname, tails in self.tails.items():
                rsn_ids = self.residue_ids[resname]
                self.results.train_data_per_type[resname][0] = rsn_ids
                # Select columns of area per lipid and tails' scc parameters
                residx = leaflet_train_residx[resname]
                upper_leaflet_data = self.results.train[residx[0]][:, :, 0:len(tails) + 1]
                lower_leaflet_data = self.results.train[residx[1]][:, :, 0:len(tails) + 1]
                self.results.train_data_per_type[resname][1] = [upper_leaflet_data, lower_leaflet_data]
                self.results.train_data_per_type[resname][2] = self.leaflet_assignment[resid_dict[resname]]
            
            for i, (resname, _) in enumerate(self.sterol_tails_selection.items()):
            
                rsn_ids = self.residue_ids[resname]
            
                # Retrieve the indices of all sterols of this type.
                idx = helpers.get_residue_idx(
                    self.resids_index_map, rsn_ids
                )
            
                # Retrieve APL and Scc for all sterols and frames.
                data = self.results.train[idx][:, :, [
                    0, 1 + self.max_tail_len + i
                ]]
            
                # Retrieve the frame-wise leaflet assignment.
                leaflet_assign = self.leaflet_assignment[idx]
            
                leaflet_data = []
            
                for leaflet in range(2):
            
                    # Create an independent copy for each leaflet.
                    current_data = data.copy()
            
                    # Exclude observations belonging to the other
                    # leaflet or to neither leaflet (flat sterols).
                    current_data[leaflet_assign != leaflet] = np.nan
            
                    # Remove sterols without any valid observations
                    # in the current leaflet.
                    valid = np.isfinite(current_data).all(axis=-1)
                    current_data = current_data[valid.any(axis=1)]
            
                    leaflet_data.append(current_data)
            
                # Store leaflet-specific training data.
                self.results.train_data_per_type[resname][0] = rsn_ids
                self.results.train_data_per_type[resname][1] = leaflet_data
                self.results.train_data_per_type[resname][2] = leaflet_assign


        
        else:
            # For symmetric membranes, models will be trained for each residue type
            for resname, tails in self.tails.items():
                rsn_ids = self.residue_ids[resname]
                self.results.train_data_per_type[resname][0] = rsn_ids
                idx = resid_dict[resname]
                # Select columns of area per lipid and tails' scc parameters
                self.results.train_data_per_type[resname][1] = self.results.train[idx][:, :, 0:len(tails) + 1]
                self.results.train_data_per_type[resname][2] = self.leaflet_assignment[idx]

            for i, (resname, _) in enumerate(self.sterol_tails_selection.items()):
                rsn_ids = self.residue_ids[resname]
                self.results.train_data_per_type[resname][0] = rsn_ids
                idx = resid_dict[resname]
                # Select columns of area per lipid and sterol's scc parameter
                self.results.train_data_per_type[resname][1] = self.results.train[idx][:, :,
                                                               [0, 1 + self.max_tail_len + i]]
                self.results.train_data_per_type[resname][2] = self.leaflet_assignment[idx]

    def _seeded_kwargs(self, model_kwargs):
        """
        Return a copy of the model arguments with a ``random_state`` drawn from the analysis' random number generator.

        Every model gets its own integer seed, so the repeated HMM fits (n_init_hmm) start from different initial
        conditions while the whole analysis stays reproducible for a given seed. A ``random_state`` that the user
        set explicitly in gmm_kwargs or hmm_kwargs is kept.

        Parameters
        ----------
        model_kwargs : dict
            Additional parameters for mixture.GaussianMixture or hmmlearn.hmm.GaussianHMM

        Returns
        -------
        seeded_kwargs : dict
            Copy of model_kwargs including a random_state
        """
        seeded_kwargs = dict(model_kwargs)
        if seeded_kwargs.get("random_state") is None:
            seeded_kwargs["random_state"] = int(self._rng.integers(np.iinfo(np.int32).max))
        return seeded_kwargs

    # ------------------------------ FIT GAUSSIAN MIXTURE MODEL ------------------------------------------------------ #
    def GMM(self, gmm_kwargs):
        """
        Fit Gaussian Mixture

        Parameters
        ----------
        gmm_kwargs : dict
            Additional parameters for mixture.GaussianMixture
        """
        # Iterate over each residue and implement gaussian mixture model
        for res, data in self.results.train_data_per_type.items():
            if self.asymmetric_membrane:
                temp_dict = {}
                for leaflet in range(2):
                    gmm_data = data[1][leaflet]
                    if len(gmm_data) == 0:
                        temp_dict[leaflet] = None
                    else:
                        features = gmm_data.shape[2]
                        # Remove NaN values from training data if it is sterol
                        if res in self.sterol_heads.keys():

                            # Exclude an entire observation if at least one of its
                            # structural features is invalid.
                            #
                            # This preserves the association between APL and Scc
                            # belonging to the same lipid at the same time step.

                            valid = np.isfinite(gmm_data).all(axis=-1)

                            gmm_data = gmm_data[valid]

                        # Concatenate all valid observations.
                        X = gmm_data.reshape(-1, features)
                        
                        # At least two observations are required to fit
                        # a Gaussian mixture model with two components.
                        if len(X) < 2:
                            raise ValueError(
                                f"Cannot train GMM for {res} in leaflet {leaflet}: "
                                f"only {len(X)} valid observations available. "
                                "At least two valid observations are required."
                            )
                        
                        gmm = mixture.GaussianMixture(
                            n_components=2,
                            **self._seeded_kwargs(gmm_kwargs)
                        ).fit(X)
                        
                        temp_dict[leaflet] = gmm
                    
                    log.info("Leaflet %s, %s Gaussian Mixture Model is trained.", leaflet, res)
                self.results["GMM"][res] = temp_dict
            else:
                gmm_data = data[1]
                features = gmm_data.shape[2]
                if res in self.sterol_heads.keys():
                    # Exclude an entire observation if at least one of its
                    # structural features is invalid.
                    #
                    # This preserves the association between APL and Scc
                    # belonging to the same lipid at the same time step.

                    valid = np.isfinite(gmm_data).all(axis=-1)

                    gmm_data = gmm_data[valid]

                # Concatenate all valid observations.
                X = gmm_data.reshape(-1, features)
                
                # Ensure sufficient observations for two Gaussian components.
                if len(X) < 2:
                    raise ValueError(
                        f"Cannot train GMM for {res}: "
                        f"only {len(X)} valid observations available. "
                        "At least two valid observations are required."
                    )
                
                gmm = mixture.GaussianMixture(
                    n_components=2,
                    **self._seeded_kwargs(gmm_kwargs)
                ).fit(X)
                
                self.results["GMM"][res] = gmm

                
                log.info("%s Gaussian Mixture Model is trained.", res)

        # Check for convergence
        for resname, each in self.results["GMM"].items():
            if self.asymmetric_membrane:
                if each[0] is not None and not each[0].converged_:
                    log.warning("%s lower leaflet Gaussian Mixture Model is not converged.", resname)
                if each[1] is not None and not each[1].converged_:
                    log.warning("%s upper leaflet Gaussian Mixture Model is not converged.", resname)
            else:
                if not each.converged_:
                    log.warning("%s Gaussian Mixture Model is not converged.", resname)

    # ------------------------------ HIDDEN MARKOV MODEL ------------------------------------------------------------- #
    def HMM(self, hmm_kwargs):
        """
        Create Gaussian based Hidden Markov Models for each residue type

        Parameters
        ----------
        hmm_kwargs : dict
            Additional parameters for hmmlearn.hmm.GaussianHMM
        """


        
        # Iterate over each residue and implement gaussian-hidden markov model
        for resname, data in self.results.train_data_per_type.items():

            # By default, fit_hmm determines sequence lengths from
            # the original 3D lipid trajectories.
            lengths = None
            
            if self.asymmetric_membrane:
                temp_dict = {}
                for leaflet in range(2):
                    gmm = self.results["GMM"][resname][leaflet]
                    if gmm is not None:
                        hmm_data = data[1][leaflet]
                        # Remove NaN values from training data if it is sterol
                        if resname in self.sterol_heads.keys():

                            # Sterols can lay flat inside the membrane and are excluded from the training data, however
                            # this can lead to gaps in the trajectory of the sterols. pack_valid_sequences creates for each valid sequence
                            # ( consecutive frames with finite values ) a data set 
                            hmm_data, lengths, _ = helpers.pack_valid_sequences( hmm_data )

                        hmm = self.fit_hmm(data=hmm_data, gmm=gmm, hmm_kwargs=hmm_kwargs,
                                           n_repeats=self.n_init_hmm, external_lengths=lengths)
                        temp_dict[leaflet] = hmm
                    else:
                        temp_dict[leaflet] = None
                    log.info("Leaflet %s, %s Gaussian Hidden Markov Model is trained.", leaflet, resname)
                self.results["HMM"][resname] = temp_dict
            else:
                hmm_data = data[1]
                if resname in self.sterol_heads.keys():

                    # Sterols can lay flat inside the membrane and are excluded from the training data, however
                    # this can lead to gaps in the trajectory of the sterols. pack_valid_sequences creates for each valid sequence
                    # ( consecutive frames with finite values ) a data set 
                    
                    hmm_data, lengths, _ = helpers.pack_valid_sequences( hmm_data )
                
                hmm = self.fit_hmm(data=hmm_data, gmm=self.results["GMM"][resname], hmm_kwargs=hmm_kwargs,
                                   n_repeats=self.n_init_hmm, external_lengths = lengths)
                self.results["HMM"][resname] = hmm
                log.info("%s Gaussian Hidden Markov Model is trained.", resname)
        if self.result_plots:
            # Plot result of hmm
            self.plot_hmm_result()
        # Make predictions based on HMM model
        self.predict_states()

        if self.result_plots:
            # Plot prediction result
            self.predict_plot()

            # Plot results of GMM and HMM
            with PdfPages("GMM_plots.pdf") as gmm_pdf:
                # Iterate over fitted Gaussian Mixture Models
                for resname in self.results["GMM"].keys():
                    gmm_trained = self.results["GMM"][resname]
                    hmm_trained = self.results["HMM"][resname]

                    if self.asymmetric_membrane:
                        if gmm_trained[0] is not None and hmm_trained[0] is not None and gmm_trained[0].converged_ and \
                                hmm_trained[0].monitor_.converged:
                            self.mixture_plot(resname=resname,
                                              gmm_model=gmm_trained[0],
                                              hmm_model=hmm_trained[0], leaflet=0,
                                              pdf=gmm_pdf)

                        if gmm_trained[1] is not None and hmm_trained[1] is not None and gmm_trained[1].converged_ and \
                                hmm_trained[1].monitor_.converged:
                            self.mixture_plot(resname=resname,
                                              gmm_model=gmm_trained[1],
                                              hmm_model=hmm_trained[1], leaflet=1,
                                              pdf=gmm_pdf)
                    else:
                        if gmm_trained.converged_ and hmm_trained.monitor_.converged:
                            self.mixture_plot(resname=resname,
                                              gmm_model=gmm_trained,
                                              hmm_model=hmm_trained,
                                              pdf=gmm_pdf)

    def fit_hmm(self, data, gmm, hmm_kwargs, n_repeats=10, external_lengths=None):
        """
        Fit several HMM models to the data and return the best one.

        Parameters
        ----------
        data : numpy.ndarray
            Data of the single lipid properties for one lipid type at each time step
        gmm : GaussianMixture Model
            Scikit-learn object
        hmm_kwargs: dict
            Additional parameters for Hidden Markov Model
        n_repeats : int
            Number of independent fits
        external_lengths : array-like or None
            Lengths of individual observation sequences for
            preprocessed two-dimensional training data.
            Required to preserve trajectory boundaries when
            invalid sterol observations have been removed.

        Returns
        -------
        best_ghmm : GaussianHMM
            hmmlearn object
        """

        if n_repeats < 1:
            raise ValueError("Use a positive integer for the number of independent fits!")
        
        best_ghmm = None
        # Specify the length of the sequence for each lipid
        # Adapt lengths for removed flat sterols implementation
        if len(data.shape) == 3:

            n_lipids, n_frames, dim = data.shape
            lengths = np.full(n_lipids, n_frames, dtype=int)

            # Ensures that there is for each lipid the number of frames specified
            assert np.all( lengths == n_frames)
            
        # For 2D data, the observations have already been concatenated.
        # Preserve the externally supplied sequence lengths.
        elif data.ndim == 2:
        
            dim = data.shape[1]
            lengths = external_lengths
        
        else:
            raise ValueError("Expected 2D or 3D training data.")
        

        X = data.reshape(-1, dim)

        # Check whether valid training observations are available.
        if len(X) == 0:
            raise ValueError("No valid HMM training observations.")

        # Ensure that all observations are covered by the sequences.
        if lengths is not None:
            assert sum(lengths) == len(X)

        # Check whether consecutive valid observations are available.
        # Individual sequences of length one are allowed, but at least
        # one sequence must contain two or more consecutive observations
        # to estimate the transition probabilities.
        if lengths is not None and max(lengths) < 2:
            if "t" in hmm_kwargs.get("params", "stmc"):
                raise ValueError(
                    "Cannot estimate HMM transition probabilities: "
                    "all valid observation sequences contain only one frame. "
                    "Please check your leaflet assignment and trajectory "
                    "sampling frequency."
                )

        # The HMM fitting is started multiple times from different starting conditions
        # Initialize the best score with minus infinity
        best_score = -np.inf
        # Re-start the HMM fitting n_repeats times
        for _ in tqdm(range(n_repeats)):
            # Initialize a HMM for one lipid type
            # Any additional parameters, except the number of components, is free to choose by the user

            # Overview about different combinations and their relevant changes
            # init_params = "stmc" params = "stmc" -> Overrides mean/covariance initialization from the GMM, and updates them during the HMM training.
            # init_params = "st" params = "stmc" -> Use the mean/covariance initialization from the GMM, and update them during the HMM training.
            # init_params = "st", params = "st" -> Use the mean/covariance initialization from the GMM as provided below, and do not update them during HMM training. 
            # init_params = "stmc", params = "st" -> Overrides mean/covariance initialization from the GMM, and do not update them during HMM training.
            ghmm_i = GaussianHMM(n_components=2, **self._seeded_kwargs(hmm_kwargs))

            if "c" in ghmm_i.params and "m" not in ghmm_i.params:
                raise ValueError(
                                "Updating covariances with fixed means is unsupported in hmmlearn 0.3.2. "
                                "Use params='st' to freeze both or params='stmc' to update both."
                                )

            # Inside the restart loop, after constructing ghmm_i:
            use_gmm_means = "m" not in ghmm_i.init_params
            use_gmm_covars = "c" not in ghmm_i.init_params
            
            if use_gmm_means:
                ghmm_i.means_ = gmm.means_.copy()
            
            if use_gmm_covars:
                if gmm.covariance_type != ghmm_i.covariance_type:
                    raise ValueError(
                        f"Covariance type mismatch: GMM={gmm.covariance_type!r}, "
                        f"GHMM={ghmm_i.covariance_type!r}"
                    )
                ghmm_i.covars_ = gmm.covariances_.copy()
            
            ghmm_i.fit(X, lengths=lengths)

            # Check if the covariance matrix changed although no update was requested
            if use_gmm_covars and "c" not in ghmm_i.params:

                # Expand the covariance matrix from the GMM before compare it to the covariance from the GHMM
                n_states, n_features = gmm.means_.shape
                expected = fill_covars(
                    gmm.covariances_, gmm.covariance_type, n_states, n_features
                )
                np.testing.assert_array_equal(ghmm_i.covars_, expected)

            # Check if the mean vector changed although no update was requested
            if use_gmm_means and "m" not in ghmm_i.params:
                np.testing.assert_array_equal(ghmm_i.means_, gmm.means_)

            # Obtain the log-likelihood probability of the current model
            score_i = ghmm_i.score(X, lengths=lengths)
            # Check if the quality of the result improved
            if np.isfinite(score_i) and score_i > best_score:
                best_score = score_i
                best_ghmm = ghmm_i
            # Delete the current model
            del ghmm_i

        if best_ghmm is None:
            raise RuntimeError("No HMM restart produced a finite log-likelihood.")

        if best_ghmm.covariance_type == "spherical":
            expected = (best_ghmm.n_components, dim, dim)
            actual = best_ghmm.covars_.shape

            if actual != expected:
                print(
                    "Warning: "
                    f"hmmlearn returned spherical covariances with shape {actual}, "
                    f"but expected {expected}. Covariance plots may show the wrong "
                    "matrix for a state. Use covariance_type='diag' to avoid this issue."
                )
        
        return best_ghmm

    def predict_states(self):
        """
        Each residues prediction assignment to ordered or disordered domains.
        """
        if self.asymmetric_membrane:
            # Since we select stable lipids for training, we need all training data of lipids to predict order of
            # frequently flip-flop doing ones
            for resname, tails in self.tails.items():
                temp_array = []
                for leaflet in range(2):
                    idx = self.leaflet_residx[resname][leaflet]
                    data = self.results.train[idx][:, :, 0:len(tails) + 1]
                    shape = data.shape
                    hmm = self.results['HMM'][resname][leaflet]

                    # A leaflet-specific HMM is required if phospholipids
                    # have been assigned to this leaflet for prediction.
                    if hmm is None and len(idx) > 0:
                        raise ValueError(
                            f"No HMM available for {resname} in leaflet {leaflet}. "
                            "No phospholipids fulfilled the 80% training criterion."
                        )

                    
                    if hmm is not None:
                        lengths = np.repeat(shape[1], shape[0])
                        prediction = hmm.predict(data.reshape(-1, shape[2]), lengths=lengths).reshape(shape[0],
                                                                                                      shape[1])
                        prediction = helpers.hmm_diff_checker(hmm.means_, prediction)
                        temp_array.append([idx, prediction])
                    else:
                        temp_array.append([])

                # Leaflet checks in case lipid is only in one leaflet
                if len(temp_array[0]) == 0:
                    idx = np.array(temp_array[1][0]).argsort()
                    result = temp_array[1][1]
                elif len(temp_array[1]) == 0:
                    idx = np.array(temp_array[0][0]).argsort()
                    result = temp_array[0][1]
                else:
                    idx = np.concatenate((temp_array[0][0], temp_array[1][0])).argsort()
                    result = np.concatenate((temp_array[0][1], temp_array[1][1]))
                result = result[idx]
                self.results['HMM_Pred'][resname] = result

            for i, (resname, _) in enumerate(self.sterol_tails_selection.items()):
            
                rsn_ids = self.residue_ids[resname]
            
                idx = helpers.get_residue_idx(
                    self.resids_index_map, rsn_ids
                )
            
                # Retrieve structural properties for all sterols.
                data = self.results.train[idx][:, :, [
                    0, 1 + self.max_tail_len + i
                ]]
            
                leaflet_assign = self.leaflet_assignment[idx]
            
                # Initialize all sterol states as disordered.
                # Flat sterols retain the value 0.
                prediction = np.zeros(data.shape[:2], dtype=int)
            
                for leaflet in range(2):
            
                    # Retrieve the leaflet-specific GHMM.
                    hmm = self.results["HMM"][resname][leaflet]
            
                    # Prepare observations belonging exclusively
                    # to the current leaflet.
                    current_data = data.copy()
                    current_data[leaflet_assign != leaflet] = np.nan
            
                    # Identify valid observations in this leaflet.
                    valid = np.isfinite(current_data).all(axis=-1)
            
                    # Skip leaflets without valid observations.
                    if not valid.any():
                        continue
            
                    # Valid observations require a trained model.
                    if hmm is None:
                        raise ValueError(
                            f"No HMM available for {resname} "
                            f"in leaflet {leaflet}."
                        )
            
                    # Predict order states for contiguous sequences
                    # using the corresponding leaflet-specific HMM.
                    current_prediction = helpers.predict_sterol_states(
                        current_data, hmm
                    )
            
                    # Transfer only the predictions belonging to
                    # the current leaflet into the final array.
                    prediction[valid] = current_prediction[valid]
            
                self.results["HMM_Pred"][resname] = prediction

        
        else:
            # Symmetric membrane case
            for resname, data in self.results.train_data_per_type.items():
                predict_data = data[1]
                
                hmm = self.results['HMM'][resname]

                if resname in self.sterol_heads:

                    prediction = helpers.predict_sterol_states(
                        predict_data, hmm
                    )
                
                else:
                
                    # Regular phospholipid prediction remains unchanged.
                    shape = predict_data.shape
                
                    lengths = np.full(shape[0], shape[1], dtype=int)
                
                    prediction = hmm.predict(
                        predict_data.reshape(-1, shape[2]),
                        lengths=lengths,
                    ).reshape(shape[0], shape[1])
                
                    prediction = helpers.hmm_diff_checker(
                        hmm.means_, prediction
                    )
                    
                # Save prediction result of each residue
                self.results['HMM_Pred'][resname] = prediction

    # ------------------------------ GETIS-ORD STATISTIC ------------------------------------------------------------- #
    def getis_ord(self):
        """
        Calculates Getis-Ord statistic for identification model
        """
        self.getis_ord_stat(self.results["upper_weight_all"], 0)
        self.getis_ord_stat(self.results["lower_weight_all"], 1)
        log.info("Getis-Ord for leaflets are calculated.")
        if self.result_plots:
            self.getis_ord_plot()
        self.results["Getis_Ord"]["Permut_0"] = self.permut_getis_ord_stat(self.results["upper_weight_all"], 0)
        self.results["Getis_Ord"]["Permut_1"] = self.permut_getis_ord_stat(self.results["lower_weight_all"], 1)
        log.info("Permutations of Getis-Ord are calculated.")
        self.results["z_score"] = self.z_score_calc()
        log.info("Z score is calculated.")

    def getis_ord_stat(self, weight_matrix_all, leaflet):
        """
        Getis-Ord Local Spatial Autocorrelation Statistics calculation based on the predicted order states
        of each lipid and the weighting factors between neighbored lipids. The G*i values ("g_star_i_<leaflet>") and
        the self-influence of the lipids ("w_ii_<leaflet>") at each time step are stored in
        self.results["Getis_Ord"][leaflet]. The use_average_getis_ord option selects the classic or modified scheme.

        Parameters
        ----------
        weight_matrix_all : sparse.csr_array
            Weight matrices for all lipid in a leaflet at each time step
        leaflet : int
            0 = upper leaflet, 1 = lower leaflet
        """
        # Get the number of frames
        nframes = self.n_frames

        # Initialize empty lists to store the G*i values and the self-influence of the lipids in a lipid
        g_star_i = []
        w_ii_all = []

        # Iterate over frames
        for step in range(nframes):
            # Get the weight matrix of the leaflet at the current time step
            weight_matrix = weight_matrix_all[step]

            # Number of lipids in the leaflet
            n = weight_matrix.shape[0]

            # In case the code was already executed beforehand
            weight_matrix[range(n), range(n)] = 0.

            # Get the order state of each lipid in the leaflet at the current time step
            order_states = self.get_leaflet_step_order(leaflet=leaflet, step=step)

            # Number of neighbors per lipid -> The number is 0 (or close to 0) for not neighboured lipids
            nneighbor = np.sum(weight_matrix > 1E-5, axis=1)
            # Parameters for the Getis-Ord statistic
            w_ii = np.sum(weight_matrix, axis=-1) / nneighbor  # Self-influence!
            weight_matrix[range(n), range(n)] = w_ii

            g_star = algorithms.calc_getis_ord(weight_matrix=weight_matrix,
                                               order_states=order_states,
                                               use_average=self.use_average_getis_ord)

            assert not np.any(nneighbor < 1), "Lipid found without a neighbor!"

            g_star_i.append(g_star)
            w_ii_all.append(w_ii)
        self.results['Getis_Ord'][leaflet] = {f"g_star_i_{leaflet}": g_star_i, f"w_ii_{leaflet}": w_ii_all}

    def permut_getis_ord_stat(self, weight_matrix_all, leaflet):
        """
        Getis-Ord Local Spatial Autocorrelation Statistics calculation based on the predicted order states
        of each lipid and the weighting factors between neighbored lipids.

        Parameters
        ----------
        weight_matrix_all : sparse.csr_array
            Weight matrices for all lipid in a leaflet at each time step
        leaflet : int
            0 = upper leaflet, 1 = lower leaflet

        Returns
        -------
        g_star_i : list of numpy.ndarrays
            G*i values for each lipid at each time step
        """

        # Get the number of frames
        nframes = self.n_frames

        # Initialize empty lists to store the G*i values and the self-influence of the lipids in a lipid
        g_star_i = []

        # Do 10 permutations per frame
        n_permut = 10

        # Iterate over frames
        for step in tqdm(range(nframes)):
            for _ in range(n_permut):
                # Get the weight matrix of the leaflet at the current time step
                weight_matrix = weight_matrix_all[step]

                # Number of lipids in the leaflet
                n = weight_matrix.shape[0]

                # In case the code was already executed beforehand
                weight_matrix[range(n), range(n)] = 0.0

                # Get the order state of each lipid in the leaflet at the current time step
                order_states = self.get_leaflet_step_order(leaflet=leaflet, step=step)

                self._rng.shuffle(order_states)

                # Number of neighbors per lipid -> The number is 0 (or close to 0) for not neighboured lipids
                nneighbor = np.sum(weight_matrix > 1E-5, axis=1)

                # Parameters for the Getis-Ord statistic
                w_ii = np.sum(weight_matrix, axis=-1) / nneighbor  # Self-influence!
                weight_matrix[range(n), range(n)] = w_ii
                g_star = algorithms.calc_getis_ord(weight_matrix=weight_matrix,
                                                   order_states=order_states,
                                                   use_average=self.use_average_getis_ord)

                assert not np.any(nneighbor < 1), "Lipid found without a neighbor!"

                g_star_i += list(g_star)

        return g_star_i

    def z_score_calc(self):
        """
        Z score calculation for Getis-Ord statistics
        """
        result = {}
        for i in range(2):
            z_score = {}
            getis_ord_permut = self.results["Getis_Ord"][f"Permut_{i}"]
            z_score["z_a"] = np.quantile(getis_ord_permut, self.p_value)
            z_score["z1_a"] = np.quantile(getis_ord_permut, 1 - self.p_value)
            result[i] = z_score
        return result

    # ------------------------------ HIERARCHICAL CLUSTERING --------------------------------------------------------- #
    def result_clustering_parallel(self):
        """
        Runs hierarchical clustering for each frame and saves result (parallelized).

        The (frame, leaflet) pairs are distributed over all available CPU cores with joblib's loky backend. In contrast
        to multiprocessing.Pool, its worker processes do not re-import the user's main script, so scripts do not need
        an ``if __name__ == "__main__":`` guard on any platform or Python version.
        """
        self.results["Clustering"] = {'0': {}, '1': {}}

        tasks = []
        for i in range(self.n_frames):
            for j, leaflet_ in enumerate(['upper', 'lower']):
                frame_data = {
                    "weight_matrix_f": self.results[f"{leaflet_}_weight_all"][i],
                    "g_star_i_f": self.results['Getis_Ord'][j][f'g_star_i_{j}'][i],
                    "order_states_f": self.get_leaflet_step_order(j, i),
                    "w_ii_f": self.results["Getis_Ord"][j][f"w_ii_{j}"][i],
                    "z_score": self.results["z_score"][j],
                    "leaflet_index_resid_map": self.get_leaflet_step_index_to_resid(j, i),
                    "frame_number": self.start + i * self.step,
                }
                tasks.append((i, j, frame_data))

        # joblib's cpu_count respects CPU limits of containers and job schedulers (cgroups, affinity)
        n_jobs = cpu_count()
        log.info("%d CPU cores will be used for hierarchical clustering", n_jobs)
        # The generator returns the results in the order of the tasks, while tqdm shows the progress
        parallel = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")
        results = list(tqdm(parallel(delayed(helpers.process_frame_leaflet)(task) for task in tasks), total=len(tasks)))

        for j, frame_number, cluster_result in results:
            self.results["Clustering"][str(j)][frame_number] = cluster_result

    def result_clustering_serial(self):
        """
        Runs hierarchical clustering for each frame and saves result
        """
        self.results["Clustering"] = {'0': {}, '1': {}}

        # Iterate over all frames
        for i in tqdm(range(self.n_frames), total=self.n_frames):
            # Iterate over both leaflets
            for j, leaflet_ in enumerate(['upper', 'lower']):
                # Get order states
                order_states_leaf = self.get_leaflet_step_order(j, i)

                core_lipids = algorithms.assign_core_lipids(weight_matrix_f=self.results[f"{leaflet_}_weight_all"][i],
                                                            g_star_i_f=self.results['Getis_Ord'][j][f'g_star_i_{j}'][i],
                                                            order_states_f=order_states_leaf,
                                                            w_ii_f=self.results["Getis_Ord"][j][f"w_ii_{j}"][i],
                                                            z_score=self.results["z_score"][j])

                clusters = algorithms.hierarchical_clustering(
                    weight_matrix_f=self.results[f"{leaflet_}_weight_all"][i],
                    w_ii_f=self.results["Getis_Ord"][j][f"w_ii_{j}"][i],
                    core_lipids=core_lipids)
                frame_number = self.start + i * self.step
                leaflet_index_resid_map = self.get_leaflet_step_index_to_resid(j, i)
                cluster_result = []
                for cluster in clusters.values():
                    cluster_result.append([leaflet_index_resid_map[leaflet_index] for leaflet_index in cluster])
                self.results["Clustering"][str(j)][frame_number] = cluster_result

    # ------------------------------ HELPER FUNCTIONS ---------------------------------------------------------------- #
    # The leaflet step functions are defined in helpers.py and used as methods of this class (self is the
    # PropertyCalculation object)
    get_leaflet_step_order = helpers.get_leaflet_step_order
    get_leaflet_step_order_index = helpers.get_leaflet_step_order_index
    get_leaflet_step_index_to_resid = helpers.get_leaflet_step_index_to_resid

    # ------------------------------ PLOT FUNCTIONS ------------------------------------------------------------------ #
    # The plot functions are defined in plots.py and used as methods of this class (self is the
    # PropertyCalculation object)
    mixture_plot = plots.mixture_plot
    plot_hmm_result = plots.plot_hmm_result
    predict_plot = plots.predict_plot
    getis_ord_plot = plots.getis_ord_plot
    clustering_plot = plots.clustering_plot
