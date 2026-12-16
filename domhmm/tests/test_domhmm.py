"""
Unit and regression test for the domhmm package.
"""
import os
import pickle
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import domhmm
from ..analysis import helpers, plots
from . import utils

ERROR_TOLERANCE = 0.001


class TestDomhmm:
    """
    Tests for the DomHMM PropertyCalculation workflow on a coarse-grained DPPC/DIPC/CHOL membrane.
    """

    @pytest.fixture(scope="function")
    def universe(self):
        """
        MDA universe of test environment
        """
        return utils.make_universe()

    @staticmethod
    def domhmm_test_inputs():
        """
        General inputs for all DomHMM PropertyCalculation class
        """
        return {**utils.default_inputs()}
    @pytest.fixture(scope="function")
    def analysis(self, universe):
        """
        Standard analysis options
        """
        default_inputs = self.domhmm_test_inputs()
        return domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                          **default_inputs,
                                          result_plots=True)
    @pytest.fixture(scope="function")
    def analysis_no_sterol(self, universe):
        """
        Analysis option without sterol in membrane simulation
        """
        default_inputs = self.domhmm_test_inputs()
        default_inputs["membrane_select"] = "resname DPPC DIPC"
        default_inputs.pop("sterol_heads")
        default_inputs.pop("sterol_tails")
        return domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                          **default_inputs)

    @pytest.fixture(scope="function")
    def analysis_reuse_hmm_model(self, universe):
        """
        Analysis option with reusing of HMM models
        """
        default_inputs = self.domhmm_test_inputs()
        test_dir = os.path.dirname(__file__)
        with open(os.path.join(test_dir, "data/symmetric_hmm.pickle"), "rb") as f:
            trained_hmm = pickle.load(f)
        # Compact mock TMDs (three head group beads of one upper and one lower lipid), as recommended in the docs
        mock_tmd_protein_list = [{"0": "resid 1 and name NC3 PO4 GL1", "1": "resid 361 and name NC3 PO4 GL1"}]
        return domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                          tmd_protein_list=mock_tmd_protein_list,
                                          lipid_leaflet_rate=2,
                                          result_plots=True,
                                          save_plots=True,
                                          trained_hmms=trained_hmm,
                                          **default_inputs)

    @pytest.fixture(scope="function")
    def analysis_asymmetric(self, universe):
        """
        Analysis option with asymmetric membrane simulation
        """
        default_inputs = self.domhmm_test_inputs()
        return domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                          verbose=True,
                                          result_plots=False,
                                          asymmetric_membrane=True,
                                          **default_inputs)

    @staticmethod
    def result_parameter_check(analysis, test_type):
        """
        Result parameter checking for each type of analysis tests
        """
        if test_type == "analysis":
            assert analysis.results['GMM']['DPPC'].converged_
            assert analysis.results['GMM']['DIPC'].converged_
            assert analysis.results['GMM']['CHOL'].converged_
            assert analysis.results['HMM_Pred']['DPPC'].shape == (302, 100)
            assert analysis.results['HMM_Pred']['DIPC'].shape == (202, 100)
            assert analysis.results['HMM_Pred']['CHOL'].shape == (216, 100)
        elif test_type == "analysis_no_sterol":
            assert analysis.results['GMM']['DPPC'].converged_
            assert analysis.results['GMM']['DIPC'].converged_
            assert analysis.results['HMM_Pred']['DPPC'].shape == (302, 100)
            assert analysis.results['HMM_Pred']['DIPC'].shape == (202, 100)
        elif test_type == "analysis_asymmetric":
            for leaflet in range(2):
                assert analysis.results['GMM']['DPPC'][leaflet].converged_
                assert analysis.results['GMM']['DIPC'][leaflet].converged_
                assert analysis.results['GMM']['CHOL'][leaflet].converged_
            assert analysis.results['HMM_Pred']['DPPC'].shape == (302, 20)
            assert analysis.results['HMM_Pred']['DIPC'].shape == (202, 20)
            assert analysis.results['HMM_Pred']['CHOL'].shape == (216, 20)
        elif test_type == "analysis_reuse_hmm_model":
            assert analysis.results['HMM_Pred']['DPPC'].shape == (302, 100)
            assert analysis.results['HMM_Pred']['DIPC'].shape == (202, 100)
            assert analysis.results['HMM_Pred']['CHOL'].shape == (216, 100)

            # Set the first frame for tmd protein check
            _ = analysis.universe.trajectory[0]
            assert analysis.tmd_protein.keys() == {'0', '1'}
            # Calculate center of geometry of three backbone atoms for both leaflets
            tmd_upper_coor_xy = np.array([helpers.pbc_center(bb) for bb in analysis.tmd_protein["0"]])
            tmd_lower_coor_xy = np.array([helpers.pbc_center(bb) for bb in analysis.tmd_protein["1"]])
            assert np.allclose(tmd_upper_coor_xy, [[78.333336, 104.46667, 75.333336]], atol=ERROR_TOLERANCE, rtol=0)
            assert np.allclose(tmd_lower_coor_xy, [[81.066666, 76.9, 24.433332]], atol=ERROR_TOLERANCE, rtol=0)

        if test_type == "analysis_no_sterol":
            assert len(analysis.results['HMM_Pred']) == 2
            assert analysis.results['HMM_Pred'].keys() == {'DPPC', 'DIPC'}
        else:
            assert len(analysis.results['HMM_Pred']) == 3
            assert analysis.results['HMM_Pred'].keys() == {'DPPC', 'DIPC', 'CHOL'}
        assert len(analysis.results['Getis_Ord']) == 4
        # The fixed test seed from the default inputs is used and stored
        assert analysis.results["seed"] == utils.TEST_SEED

    def test_domhmm_imported(self):
        """
        Sample test, will always pass so long as import statement worked
        """
        assert "domhmm" in sys.modules

    def test_run(self, analysis):
        """
        Demo run with standard options
        """
        analysis.run(start=0, stop=100)
        self.result_parameter_check(analysis, "analysis")

    def test_run_no_sterols(self, analysis_no_sterol):
        """
        Demo run with no sterol in system
        """
        analysis_no_sterol.run(start=0, stop=100)
        self.result_parameter_check(analysis_no_sterol, "analysis_no_sterol")

    def test_run_reuse_hmm_model(self, analysis_reuse_hmm_model):
        """
        Demo run with reusing of HMM models option
        """
        analysis_reuse_hmm_model.run(start=0, stop=100)
        self.result_parameter_check(analysis_reuse_hmm_model, "analysis_reuse_hmm_model")

    def test_run_asymmetric(self, analysis_asymmetric):
        """
        Demo run with asymmetric membrane option
        """
        analysis_asymmetric.run(start=0, stop=100, step=5)
        self.result_parameter_check(analysis_asymmetric, "analysis_asymmetric")

    def test_parallel_clustering_equals_serial(self, universe):
        """
        The parallel clustering (joblib) must give the same domains, in the same order, as the serial clustering
        """
        analysis = domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                              do_clustering=False,
                                              **self.domhmm_test_inputs())
        analysis.run(start=0, stop=10)
        analysis.result_clustering_serial()
        serial = analysis.results["Clustering"]
        analysis.result_clustering_parallel()
        assert analysis.results["Clustering"] == serial
        assert list(analysis.results["Clustering"]["0"].keys()) == list(serial["0"].keys())

    def test_parallel_clustering_without_main_guard(self, tmp_path):
        """
        A script without an ``if __name__ == "__main__":`` guard must run with parallel clustering (the default).
        With multiprocessing.Pool, it failed with a RuntimeError for the spawn and forkserver start methods
        (macOS, Windows, Linux with Python >= 3.14). The workers must not re-execute the script.
        """
        marker = tmp_path / "executions.txt"
        script = tmp_path / "unguarded_script.py"
        script.write_text(textwrap.dedent(f"""
            import domhmm
            from domhmm.tests import utils
            with open({str(marker)!r}, "a") as f:
                f.write("executed\\n")
            analysis = domhmm.PropertyCalculation(universe_or_atomgroup=utils.make_universe(),
                                                  verbose=False, **utils.default_inputs())
            assert analysis.parallel_clustering
            analysis.run(start=0, stop=5)
            assert len(analysis.results["Clustering"]["0"]) == 5
        """))
        # The tests are not part of the installed package: make the script import domhmm (and domhmm.tests)
        # from the same source tree as this test
        source_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, env.get("PYTHONPATH")]))
        result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600,
                                check=False, env=env)
        assert result.returncode == 0, result.stderr[-3000:]
        # The script body ran exactly once, i.e. no worker process re-imported it
        assert marker.read_text().splitlines() == ["executed"]

    @pytest.mark.parametrize("rates", [{"sterol_leaflet_rate": 5},
                                       {"sterol_leaflet_rate": 3, "lipid_leaflet_rate": 7}])
    def test_leaflet_update_intervals(self, universe, rates):
        """
        Leaflet update intervals > 1 must work (previously UnboundLocalError) and keep the assignment between updates
        """
        default_inputs = self.domhmm_test_inputs()
        analysis = domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                              **default_inputs,
                                              **rates)
        analysis._conclude = lambda: None
        analysis.run(start=0, stop=20)
        assignment = analysis.leaflet_assignment
        assert assignment.shape == (len(analysis.membrane_unique_resids), 20)
        assert np.all(np.isin(assignment, [-1, 0, 1]))
        # Phospholipids never change their leaflet in this short trajectory
        lipids = ~np.isin(analysis.membrane_unique_resids, universe.select_atoms("resname CHOL").resids)
        assert np.all(assignment[lipids] == assignment[lipids, :1])
        # Area per lipid is available for every lipid in every frame
        assert not np.any(np.isnan(analysis.results.train[lipids, :, 0]))

    @pytest.mark.parametrize("name", ["mixture_plot", "plot_hmm_result", "predict_plot", "getis_ord_plot",
                                      "clustering_plot"])
    def test_plot_functions_are_methods(self, name):
        """
        The plot functions of plots.py remain methods of PropertyCalculation (self.<name>(...) works)
        """
        assert getattr(domhmm.PropertyCalculation, name) is getattr(plots, name)
