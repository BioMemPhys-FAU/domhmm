"""
Unit and regression test for the domhmm package.
"""

import logging
import os

import MDAnalysis as mda
import numpy as np
import pytest

from ..analysis import base


class TestBase:
    """
    Tests for LeafletAnalysisBase on a coarse-grained DPPC/DIPC/CHOL membrane.
    """
    @pytest.fixture(scope="class")
    def universe(self):
        """
        MDA universe of test environment
        """
        test_dir = os.path.dirname(__file__)
        path2xtc = os.path.join(test_dir, "data/md_center_mol_last2mus.xtc")
        path2tpr = os.path.join(test_dir, "data/mem.tpr")
        uni = mda.Universe(path2tpr, path2xtc)
        return uni

    @staticmethod
    def base_test_inputs():
        """
        General inputs for all DomHMM PropertyCalculation class
        """
        membrane_select = "resname DPPC DIPC CHOL"
        heads = {"DPPC": "PO4",
                 "DIPC": "PO4"}
        tails = {"DPPC": [["C1B", "C2B", "C3B", "C4B"], ["C1A", "C2A", "C3A", "C4A"]],
                 "DIPC": [["C1B", "D2B", "D3B", "C4B"], ["C1A", "D2A", "D3A", "C4A"]]}
        sterol_heads = {"CHOL": "ROH"}
        sterol_tails = {"CHOL": ["ROH", "C1"]}
        return membrane_select, heads, tails, sterol_heads, sterol_tails

    @pytest.fixture(scope="class")
    def analysis(self, universe):
        """
        Standard analysis options
        """
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()

        return base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                        leaflet_kwargs={"select": "name PO4", "pbc": True},
                                        membrane_select=membrane_select,
                                        leaflet_select="auto",
                                        heads=heads,
                                        sterol_heads=sterol_heads,
                                        sterol_tails=sterol_tails,
                                        tails=tails)

    def test_gmm_hmm_input(self, universe):
        """
        Analysis option with GMM and HMM arguments
        """
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()

        gmm_kwargs = {"tol": 1E-4, "init_params": 'k-means++', "verbose": 0,
                      "max_iter": 10000, "n_init": 20,
                      "warm_start": False, "covariance_type": "full"}

        hmm_kwargs = {"verbose": False, "tol": 1E-4, "n_iter": 2000,
                      "algorithm": "viterbi", "covariance_type": "full",
                      "init_params": "st", "params": "stmc"}

        analysis = base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                            leaflet_kwargs={"select": "name PO4", "pbc": True},
                                            gmm_kwargs=gmm_kwargs,
                                            hmm_kwargs=hmm_kwargs,
                                            membrane_select=membrane_select,
                                            leaflet_select="auto",
                                            heads=heads,
                                            sterol_heads=sterol_heads,
                                            sterol_tails=sterol_tails,
                                            tails=tails)

        assert analysis.membrane_unique_resids.size == 720
        assert (analysis.unique_resnames == ['DPPC', 'DIPC', 'CHOL']).all()
        assert analysis.sterol_tails_selection.keys() == {"CHOL"}
        assert analysis.n_leaflets == 2

    def test_leaflet_select_exceptions(self, universe):
        """
        Testing leaflet_select parameter's exceptions
        """
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()
        # Catch errors for wrong leaflet selection option
        # Test wrong string input (anything except "auto")
        leaflet_select = "Wrong String"
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select=leaflet_select,
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tails=tails)
        # Test single element list (two needed for both upper and lower leaflet)
        leaflet_select = ["Single Leaflet"]
        with pytest.raises(AssertionError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select=leaflet_select,
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tails=tails)
        # Test wrong type list (either string or AtomGroup is required)
        leaflet_select = [[1], [2]]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select=leaflet_select,
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tails=tails)
        # Test wrong MDA query strings for both leaflet
        leaflet_select = ["Wrong MDA", "Query"]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select=leaflet_select,
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tails=tails)
        # Test sterol involment (only lipids in leaflet selection)
        leaflet_select = ["resname CHOL", "resname CHOL"]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select=leaflet_select,
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tails=tails)

    def test_leaflet_select_parameter(self, universe):
        """
        Testing leaflet_select parameter
        """
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()
        # With MDA Query String
        leaflet_select = ["resid 1:252 and name PO4", "resid 361:612 and name PO4"]
        leaflets_query_string = base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                 leaflet_kwargs={"select": "name PO4", "pbc": True},
                                 membrane_select=membrane_select,
                                 leaflet_select=leaflet_select,
                                 heads=heads,
                                 sterol_heads=sterol_heads,
                                 sterol_tails=sterol_tails,
                                 tails=tails).leaflet_selection_no_sterol
        # With MDA Atom Group
        upper_leaflet = universe.select_atoms("resid 1:252 and name PO4")
        lower_leaflet = universe.select_atoms("resid 361:612 and name PO4")
        leaflet_select = [upper_leaflet, lower_leaflet]
        leaflets_atom_group = base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                 leaflet_kwargs={"select": "name PO4", "pbc": True},
                                 membrane_select=membrane_select,
                                 leaflet_select=leaflet_select,
                                 heads=heads,
                                 sterol_heads=sterol_heads,
                                 sterol_tails=sterol_tails,
                                 tails=tails).leaflet_selection_no_sterol
        # With auto option and without leaflet kwargs
        leaflets_auto = base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                 membrane_select=membrane_select,
                                 leaflet_select="auto",
                                 heads=heads,
                                 sterol_heads=sterol_heads,
                                 sterol_tails=sterol_tails,
                                 tails=tails).leaflet_selection_no_sterol
        # With auto option and with leaflet kwargs
        leaflets_auto_w_kwargs = base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                                 membrane_select=membrane_select,
                                                 leaflet_select="auto",
                                                 leaflet_kwargs={"select": "name PO4", "pbc": True},
                                                 heads=heads,
                                                 sterol_heads=sterol_heads,
                                                 sterol_tails=sterol_tails,
                                                 tails=tails).leaflet_selection_no_sterol

        assert leaflets_query_string == leaflets_atom_group
        assert leaflets_query_string == leaflets_auto
        assert leaflets_query_string == leaflets_auto_w_kwargs


    def test_tmd_protein_list_exceptions(self, universe):
        """
        Testing tmd_protein_list parameter's exceptions
        """
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()
        # Test tmd_protein_list format
        tmd_protein = "Wrong Format"
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select="auto",
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tmd_protein_list=tmd_protein,
                                     tails=tails)
        # Test wrong element format (should be only dicts)
        tmd_protein = ["Wrong Format"]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select="auto",
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tmd_protein_list=tmd_protein,
                                     tails=tails)
        # Test wrong key names ("0" for upper, "1" for lower)
        tmd_protein = [{"2": [], "3": []}]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select="auto",
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tmd_protein_list=tmd_protein,
                                     tails=tails)
        # Test wrong values (AtomGroup or string query only)
        tmd_protein = [{"0": 0, "1": 1}]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select="auto",
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tmd_protein_list=tmd_protein,
                                     tails=tails)
        # Test wrong MDA query
        tmd_protein = [{"0": "Wrong Query", "1": "Wrong Query"}]
        with pytest.raises(ValueError):
            base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                     leaflet_kwargs={"select": "name PO4", "pbc": True},
                                     membrane_select=membrane_select,
                                     leaflet_select="auto",
                                     heads=heads,
                                     sterol_heads=sterol_heads,
                                     sterol_tails=sterol_tails,
                                     tmd_protein_list=tmd_protein,
                                     tails=tails)

    def test_tmd_protein_list_parameter(self, universe):
        """
        Testing tmd_protein_list parameter
        """
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()
        # Test tmd_protein_list with string query
        tmd_protein_list = [{"0": "resid 1:3", "1": "resid 1:3"}]
        base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                 leaflet_kwargs={"select": "name PO4", "pbc": True},
                                 membrane_select=membrane_select,
                                 leaflet_select="auto",
                                 heads=heads,
                                 sterol_heads=sterol_heads,
                                 sterol_tails=sterol_tails,
                                 tmd_protein_list=tmd_protein_list,
                                 tails=tails)
        # Test tmd_protein_list with AtomGroup
        demo_protein = universe.select_atoms("resid 1:3")
        tmd_protein_list = [{"0": demo_protein, "1": demo_protein}]
        base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                 leaflet_kwargs={"select": "name PO4", "pbc": True},
                                 membrane_select=membrane_select,
                                 leaflet_select="auto",
                                 heads=heads,
                                 sterol_heads=sterol_heads,
                                 sterol_tails=sterol_tails,
                                 tmd_protein_list=tmd_protein_list,
                                 tails=tails)
        # Test multiple protein in tmd_protein_list
        tmd_protein_list = [{"0": "resid 1:3", "1": "resid 1:3"}, {"0": "resid 1:3", "1": "resid 1:3"}]
        base.LeafletAnalysisBase(universe_or_atomgroup=universe,
                                 leaflet_kwargs={"select": "name PO4", "pbc": True},
                                 membrane_select=membrane_select,
                                 leaflet_select="auto",
                                 heads=heads,
                                 sterol_heads=sterol_heads,
                                 sterol_tails=sterol_tails,
                                 tmd_protein_list=tmd_protein_list,
                                 tails=tails)

    def test_check_parameters(self, analysis):
        """
        Checking initial parameters
        """
        assert analysis.membrane_unique_resids.size == 720
        assert (analysis.unique_resnames == ['DPPC', 'DIPC', 'CHOL']).all()
        assert analysis.sterol_tails_selection.keys() == {"CHOL"}
        assert analysis.n_leaflets == 2

    def test_get_leaflets(self, analysis):
        """
        Unit test of get_leaflets function
        """
        leaflet_selection = analysis.get_leaflets()
        assert len(leaflet_selection) == 2
        assert leaflet_selection.keys() == {'0', '1'}
        assert leaflet_selection['0'].n_atoms == 252
        assert leaflet_selection['1'].n_atoms == 252

    @staticmethod
    def _universe_with(*transformations):
        """
        Fresh universe of the test system with on-the-fly coordinate transformations
        """
        test_dir = os.path.dirname(__file__)
        uni = mda.Universe(os.path.join(test_dir, "data/mem.tpr"),
                           os.path.join(test_dir, "data/md_center_mol_last2mus.xtc"))
        if transformations:
            uni.trajectory.add_transformations(*transformations)
        return uni

    def _auto_analysis(self, uni, **kwargs):
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()
        return base.LeafletAnalysisBase(universe_or_atomgroup=uni,
                                        leaflet_kwargs=kwargs.pop("leaflet_kwargs", {"select": "name PO4", "pbc": True}
                                                                  ),
                                        membrane_select=membrane_select,
                                        leaflet_select=kwargs.pop("leaflet_select", "auto"),
                                        heads=heads, sterol_heads=sterol_heads, sterol_tails=sterol_tails, tails=tails,
                                        **kwargs)

    @staticmethod
    def _mirror_z(ts):
        ts.positions[:, 2] = ts.dimensions[2] - ts.positions[:, 2]
        return ts

    @staticmethod
    def _shift_z(dz):
        def transform(ts):
            ts.positions[:, 2] = (ts.positions[:, 2] + dz) % ts.dimensions[2]
            return ts
        return transform

    def test_get_leaflets_upper_is_zero(self, analysis):
        """
        Leaflet "0" must be the upper leaflet (larger z), leaflet "1" the lower one
        """
        leaflet_selection = analysis.get_leaflets()
        z_upper = leaflet_selection["0"].positions[:, 2]
        z_lower = leaflet_selection["1"].positions[:, 2]
        assert z_upper.min() > z_lower.max()
        assert analysis.leaflet_separation(leaflet_selection) > 0

    def test_get_leaflets_independent_of_topology_order(self):
        """
        Mirroring the system along z swaps the physical leaflets. The labels must follow the positions,
        not the order of the lipids in the topology (LeafletFinder alone would keep resid 1 in leaflet "0").
        """
        reference = self._auto_analysis(self._universe_with()).leaflet_selection_no_sterol
        mirrored = self._auto_analysis(self._universe_with(self._mirror_z)).leaflet_selection_no_sterol
        assert set(mirrored["0"].resids) == set(reference["1"].resids)
        assert set(mirrored["1"].resids) == set(reference["0"].resids)

    @pytest.mark.parametrize("dz", [27.0, 47.5])
    def test_get_leaflets_across_z_boundary(self, dz):
        """
        The assignment must not change if the bilayer (dz=47.5) or only the upper leaflet (dz=27) is split across the
        periodic boundary in z
        """
        reference = self._auto_analysis(self._universe_with()).leaflet_selection_no_sterol
        shifted = self._auto_analysis(self._universe_with(self._shift_z(dz))).leaflet_selection_no_sterol
        assert set(shifted["0"].resids) == set(reference["0"].resids)
        assert set(shifted["1"].resids) == set(reference["1"].resids)

    def test_leaflet_z_center_pbc(self, analysis):
        """
        The periodic mean z of a leaflet must be invariant under translation along z
        """
        leaflet = analysis.get_leaflets()["0"]
        lz = analysis.universe.dimensions[2]
        z_ref = analysis.leaflet_z_center(leaflet)
        shifted = leaflet.universe.copy()
        shifted.atoms.positions = shifted.atoms.positions + np.array([0, 0, 0.5 * lz], dtype=np.float32)
        shifted.atoms.wrap()
        z_shifted = analysis.leaflet_z_center(shifted.atoms[leaflet.indices])
        assert np.isclose((z_shifted - z_ref) % lz, 0.5 * lz, atol=1e-3)

    def test_check_leaflet_assignment(self, analysis, caplog):
        """
        The sanity check must stay silent for a correct assignment and detect wrong ones
        """
        leaflet_selection = analysis.get_leaflets()
        upper, lower = leaflet_selection["0"], leaflet_selection["1"]
        with caplog.at_level(logging.WARNING):
            assert analysis.check_leaflet_assignment({"0": upper, "1": lower}) == 0
            assert "may be wrong" not in caplog.text
            # Five lipids of each leaflet are put into the wrong leaflet
            assert analysis.check_leaflet_assignment({"0": upper[5:] + lower[:5], "1": lower[5:] + upper[:5]}) == 10
            assert "may be wrong" in caplog.text

    def test_user_leaflets_in_wrong_order_warns(self, caplog):
        """
        Manually provided leaflets in the order [lower, upper] must trigger a warning
        """
        reference = self._auto_analysis(self._universe_with()).leaflet_selection_no_sterol
        uni = reference["0"].universe
        with caplog.at_level(logging.WARNING):
            self._auto_analysis(uni, leaflet_select=[reference["1"], reference["0"]])
        assert "may be wrong" in caplog.text

    @pytest.mark.parametrize("cutoff", [3.0, 40.0])
    def test_get_leaflets_not_two_groups(self, cutoff):
        """
        An unsuitable LeafletFinder cutoff (too many/too few groups) must raise a ValueError
        """
        with pytest.raises(ValueError, match="Bilayer is required"):
            self._auto_analysis(self._universe_with(),
                                leaflet_kwargs={"select": "name PO4", "cutoff": cutoff, "pbc": True})

    def _new_analysis(self, **kwargs):
        """
        LeafletAnalysisBase on a fresh universe (the class-scoped universe must not be modified)
        """
        test_dir = os.path.dirname(__file__)
        uni = mda.Universe(os.path.join(test_dir, "data/mem.tpr"),
                           os.path.join(test_dir, "data/md_center_mol_last2mus.xtc"))
        if "dimensions" in kwargs:
            uni.dimensions = kwargs.pop("dimensions")
        membrane_select, heads, tails, sterol_heads, sterol_tails = self.base_test_inputs()
        inputs = {"universe_or_atomgroup": uni, "membrane_select":membrane_select, "leaflet_select":"auto",
                  "heads":heads, "sterol_heads":sterol_heads, "sterol_tails":sterol_tails, "tails":tails}
        inputs.update(kwargs)
        return base.LeafletAnalysisBase(**inputs)

    @pytest.mark.parametrize("rate", [0, -5, 2.5, True, "5"])
    def test_leaflet_rates_invalid(self, rate):
        """
        Leaflet update rates must be positive integers (lipid_leaflet_rate may also be None)
        """
        with pytest.raises(ValueError, match="lipid_leaflet_rate"):
            self._new_analysis(lipid_leaflet_rate=rate)
        with pytest.raises(ValueError, match="sterol_leaflet_rate"):
            self._new_analysis(sterol_leaflet_rate=rate)
        with pytest.raises(ValueError, match="sterol_leaflet_rate"):
            self._new_analysis(sterol_leaflet_rate=None)

    def test_leaflet_rates_valid(self):
        analysis = self._new_analysis(lipid_leaflet_rate=np.int64(10), sterol_leaflet_rate=5)
        assert analysis.lipid_leaflet_rate == 10 and analysis.sterol_leaflet_rate == 5
        assert self._new_analysis().lipid_leaflet_rate is None

    @pytest.mark.parametrize("angles", [[90, 90, 60], [90, 70, 90], [60, 60, 90]])
    def test_triclinic_box_raises(self, universe, angles):
        """
        Triclinic boxes are not supported by the area per lipid calculation
        """
        dimensions = universe.dimensions.copy()
        dimensions[3:] = angles
        with pytest.raises(ValueError, match="rectangular"):
            self._new_analysis(dimensions=dimensions)

    def test_heads_multiple_atoms_raises(self):
        """
        'heads' and 'sterol_heads' must select exactly one atom per residue
        """
        with pytest.raises(ValueError, match="'heads' must select exactly one atom per residue"):
            self._new_analysis(heads={"DPPC": "PO4 NC3", "DIPC": "PO4"})
        with pytest.raises(ValueError, match="'sterol_heads' must select exactly one atom per residue"):
            self._new_analysis(sterol_heads={"CHOL": "ROH R1"})
        with pytest.raises(ValueError, match="exactly one atom per residue"):
            self._new_analysis(heads={"DPPC": "PO4", "DIPC": "NOT_AN_ATOM"})

    @pytest.mark.parametrize("selection", ["resid {}",                      # whole lipids
                                           "name PO4 GL1 and resid {}",     # two atoms per lipid
                                           "name GL1 and resid {}"])        # one atom, but not the head atom
    def test_manual_leaflets_not_head_atoms_raises(self, selection):
        """
        Manually provided leaflets must contain only the head group atoms defined in 'heads'
        """
        leaflet_select = [selection.format("1:252"), selection.format("361:612")]
        with pytest.raises(ValueError, match="must contain only the head group atoms"):
            self._new_analysis(leaflet_select=leaflet_select)

    def test_get_resids(self, analysis):
        """
        Unit test of get_resids function
        """
        residue_ids = analysis.get_resids()
        assert len(residue_ids) == 3
        assert residue_ids.keys() == {'DPPC', 'DIPC', 'CHOL'}
        assert residue_ids['DPPC'].shape == (302,)
        assert residue_ids['DIPC'].shape == (202,)
        assert residue_ids['CHOL'].shape == (216,)

    def test_get_leaflet_sterols(self, analysis):
        """
        Unit test of get_leaflet_sterols function
        """
        sterols_tail = analysis.get_leaflets_sterol()
        assert len(sterols_tail) == 2
        assert sterols_tail.keys() == {'0', '1'}
        assert sterols_tail['0'].n_atoms == 355
        assert sterols_tail['1'].n_atoms == 365

    def test_get_leaflet_tails(self, analysis):
        """
        Unit test of get_leaflet_tails function
        """
        resid_tails_selection = analysis.get_lipid_tails()
        assert len(resid_tails_selection) == 2
        assert resid_tails_selection.keys() == {0, 1}
        assert resid_tails_selection[0].n_atoms == 2016
        assert resid_tails_selection[1].n_atoms == 2016
