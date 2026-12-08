"""
Tests for DomHMMResult: collection of the results of a PropertyCalculation run, consistency with the legacy result
dictionaries, saving/loading without the trajectory files, table output and PDB output.
"""
import os
import pickle
import subprocess
import sys
import textwrap

import MDAnalysis as mda
import numpy as np
import pytest

import domhmm
from ..analysis import helpers
from . import utils

N_FRAMES = 10
TMD_LIST = [{"0": "resid 1 and name NC3 PO4 GL1", "1": "resid 361 and name NC3 PO4 GL1"}]


@pytest.fixture(scope="module", name="analysis")
def fixture_analysis():
    """
    Finished PropertyCalculation on the first frames of the test trajectory (run once for all tests)
    """
    analysis = domhmm.PropertyCalculation(universe_or_atomgroup=utils.make_universe(), verbose=False,
                                          **utils.default_inputs())
    analysis.run(start=0, stop=2 * N_FRAMES, step=2)
    return analysis


@pytest.fixture(scope="module", name="result")
def fixture_result(analysis):
    """
    DomHMMResult of the analysis
    """
    return analysis.get_result()


@pytest.fixture(scope="module", name="tmd_result")
def fixture_tmd_result():
    """
    DomHMMResult of a run with (mock) transmembrane domains and pre-trained HMMs
    """
    with open(os.path.join(utils.DATA_DIR, "symmetric_hmm.pickle"), "rb") as file:
        trained_hmms = pickle.load(file)
    analysis = domhmm.PropertyCalculation(universe_or_atomgroup=utils.make_universe(), verbose=False,
                                          tmd_protein_list=TMD_LIST, trained_hmms=trained_hmms,
                                          **utils.default_inputs())
    analysis.run(start=0, stop=5)
    return analysis, analysis.get_result()


class TestResultContent:
    """
    The result contains the same data as the PropertyCalculation results, in lipid x frame arrays
    """

    def test_shapes_and_metadata(self, analysis, result):
        """
        Array shapes, residue information, frames and times
        """
        n_lipids = len(analysis.membrane_unique_resids)
        assert (result.n_lipids, result.n_frames) == (n_lipids, N_FRAMES)
        assert result.lipid_types == ["DPPC", "DIPC", "CHOL"]
        assert result.sterols == ["CHOL"]
        np.testing.assert_array_equal(result.frames, np.arange(0, 2 * N_FRAMES, 2))
        np.testing.assert_array_equal(result.times, analysis.times)
        assert result.scc.shape == (n_lipids, N_FRAMES, 2)
        assert result.seed == utils.TEST_SEED
        assert set(result.models) == {"GMM", "HMM"}
        assert np.all(result.head_names[result.resnames == "CHOL"] == "ROH")

    def test_leaflets_and_order_states(self, analysis, result):
        """
        Leaflet assignment and HMM order states agree with the analysis
        """
        np.testing.assert_array_equal(result.leaflet, analysis.leaflet_assignment)
        for resname, data in analysis.results["train_data_per_type"].items():
            idx = helpers.get_residue_idx(analysis.resids_index_map, data[0])
            np.testing.assert_array_equal(result.order_state[idx], analysis.results["HMM_Pred"][resname])

    def test_domains_agree_with_clustering(self, analysis, result):
        """
        The domain labels contain exactly the clusters of results["Clustering"], largest domain first
        """
        legacy = analysis.results["Clustering"]
        for leaflet in range(2):
            for t, frame in enumerate(result.frames):
                expected = sorted(sorted(int(r) for r in cluster) for cluster in legacy[str(leaflet)][frame])
                clusters = result.clusters(t, leaflet)
                assert sorted(c.tolist() for c in clusters) == expected
                sizes = [len(c) for c in clusters]
                assert sizes == sorted(sizes, reverse=True)
        converted = result.to_clustering_dict()
        assert converted.keys() == legacy.keys()
        assert converted["0"].keys() == legacy["0"].keys()

    def test_getis_ord_and_weights(self, analysis, result):
        """
        G*i, self-influence and weight matrices are stored in the order of the leaflet members
        """
        for t in (0, N_FRAMES - 1):
            for leaflet, name in enumerate(("upper", "lower")):
                weights, members = result.weight_matrix(t, leaflet)
                assert weights is analysis.results[f"{name}_weight_all"][t]
                np.testing.assert_allclose(result.getis_ord[members, t],
                                           analysis.results["Getis_Ord"][leaflet][f"g_star_i_{leaflet}"][t],
                                           rtol=1e-6)
                np.testing.assert_allclose(result.self_influence[members, t], weights.diagonal(), rtol=1e-6)
        excluded = result.leaflet == -1
        assert np.all(np.isnan(result.getis_ord[excluded]))
        assert np.all(np.isnan(result.area_per_lipid[excluded]))

    def test_area_per_lipid_fills_box(self, result):
        """
        Independent check: the Voronoi areas of each leaflet add up to the area of the box
        """
        for t in range(result.n_frames):
            for leaflet in range(2):
                members = result.leaflet_members(t, leaflet)
                assert np.sum(result.area_per_lipid[members, t]) == pytest.approx(
                    result.box[t, 0] * result.box[t, 1], rel=1e-4)

    def test_positions_and_order_parameters(self, analysis, result):
        """
        Head group positions and order parameters agree with the trajectory and the training data
        """
        universe = utils.make_universe()
        _ = universe.trajectory[int(result.frames[3])]
        heads = universe.select_atoms("(resname DPPC DIPC and name PO4) or (resname CHOL and name ROH)")
        np.testing.assert_allclose(result.positions[result.lipid_index(heads.resids), 3], heads.positions,
                                   atol=1e-4)
        np.testing.assert_allclose(result.box[3], universe.dimensions, rtol=1e-6)
        dppc = result.resnames == "DPPC"
        np.testing.assert_allclose(result.scc[dppc], analysis.results["train"][dppc][:, :, 1:3])
        chol = result.resnames == "CHOL"
        assert np.all(np.isnan(result.scc[chol][:, :, 1]))

    def test_transmembrane_domain_positions(self, tmd_result):
        """
        Centers of the transmembrane domains are stored for every frame and leaflet
        """
        analysis, result = tmd_result
        assert result.protein_positions.shape == (5, 1, 2, 3)
        universe = utils.make_universe()
        _ = universe.trajectory[4]
        for leaflet in range(2):
            center = helpers.pbc_center(universe.select_atoms(TMD_LIST[0][str(leaflet)]))
            np.testing.assert_allclose(result.protein_positions[4, 0, leaflet], center, atol=1e-4)
        assert result.models["HMM"].keys() == analysis.trained_hmms.keys()
        env = domhmm.DomainAnalysis(result).protein_environment(radius=20.0)
        assert len(env["n_lipids"]) == 5 * 2
        assert np.all(env["n_lipids"] > 0)

    def test_not_finished(self):
        """
        get_result() before run() raises an error
        """
        analysis = domhmm.PropertyCalculation(universe_or_atomgroup=utils.make_universe(), verbose=False,
                                              **utils.default_inputs())
        with pytest.raises((ValueError, AttributeError, KeyError)):
            analysis.get_result()


class TestResultIO:
    """
    Saving, loading, tables and PDB output
    """

    @pytest.mark.parametrize("filename", ["result.pkl", "result.pkl.gz"])
    def test_save_load(self, result, tmp_path, filename):
        """
        Round trip through a file
        """
        path = tmp_path / filename
        result.save(path)
        loaded = domhmm.DomHMMResult.load(path)
        np.testing.assert_array_equal(loaded.domain, result.domain)
        np.testing.assert_array_equal(loaded.positions, result.positions)
        assert (loaded.weights[2][1] != result.weights[2][1]).nnz == 0

    def test_load_without_trajectory(self, result, tmp_path):
        """
        A saved result can be loaded and analysed in another process and directory, without the topology and
        trajectory files of the analysis (a pickled PropertyCalculation needs them)
        """
        path = tmp_path / "moved" / "result.pkl.gz"
        path.parent.mkdir()
        result.save(path)
        script = textwrap.dedent("""
            import domhmm
            result = domhmm.DomHMMResult.load("result.pkl.gz")
            analysis = domhmm.DomainAnalysis(result).run(n_jobs=1)
            print(result.n_frames, len(analysis.results.leaflets["frame"]))
        """)
        env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(domhmm.__file__))}
        process = subprocess.run([sys.executable, "-c", script], cwd=path.parent, capture_output=True, text=True,
                                 timeout=300, check=False, env=env)
        assert process.returncode == 0, process.stderr[-3000:]
        assert process.stdout.split() == [str(N_FRAMES), str(2 * N_FRAMES)]

    def test_load_wrong_type(self, tmp_path):
        """
        Loading a file that does not contain a DomHMMResult raises a TypeError
        """
        path = tmp_path / "other.pkl"
        with open(path, "wb") as file:
            pickle.dump({"a": 1}, file)
        with pytest.raises(TypeError):
            domhmm.DomHMMResult.load(path)

    def test_select_frames(self, result):
        """
        Subset of frames
        """
        subset = result.select_frames(slice(2, 6))
        assert subset.n_frames == 4
        np.testing.assert_array_equal(subset.domain, result.domain[:, 2:6])
        assert subset.weights[0] is result.weights[2]
        with pytest.raises(ValueError):
            result.select_frames(slice(0, 0))

    def test_to_dict(self, result):
        """
        Long table with one row per lipid and frame
        """
        table = result.to_dict(frames=slice(0, 3))
        assert all(len(column) == 3 * result.n_lipids for column in table.values())
        row = result.n_lipids + 5  # lipid 5 in frame 1
        assert table["resid"][row] == result.resids[5]
        assert table["frame"][row] == result.frames[1]
        assert table["domain"][row] == result.domain[5, 1]
        assert table["x"][row] == result.positions[5, 1, 0]

    def test_to_dataframe(self, result):
        """
        pandas DataFrame indexed by frame and residue ID (only if pandas is installed)
        """
        pytest.importorskip("pandas")
        frame = result.to_dataframe(frames=[0])
        assert frame.index.names == ["frame", "resid"]
        assert len(frame) == result.n_lipids

    def test_lipid_index(self, result):
        """
        Residue ID lookup
        """
        assert result.lipid_index(result.resids[[3, 7]]).tolist() == [3, 7]
        with pytest.raises(KeyError):
            result.lipid_index(10 ** 6)
        assert result.frame_index(int(result.frames[4])) == 4

    @staticmethod
    def read_beta(filename, column=slice(60, 66), dtype=float):
        """
        B-factors (or another column) of every MODEL of a PDB file
        """
        models, current = [], []
        with open(filename, encoding="utf-8") as file:
            for line in file:
                if line.startswith(("ATOM", "HETATM")):
                    current.append(dtype(line[column].strip()))
                elif line.startswith("ENDMDL"):
                    models.append(np.array(current))
                    current = []
        return models

    def test_write_pdb_pseudo_atoms(self, result, tmp_path):
        """
        One pseudo-atom per lipid: the PDB file contains the first selected frame (domain label + 1 as B-factor,
        leaflet as chain ID), the trajectory file the head group positions of all selected frames
        """
        pdb, xtc = tmp_path / "domains.pdb", tmp_path / "domains.xtc"
        result.write_pdb(pdb, frames=[3, 5, 7], trajectory=xtc)
        models = self.read_beta(pdb)
        assert len(models) == 1
        expected = np.where(result.leaflet[:, 3] >= 0, result.domain[:, 3] + 1, -1)
        np.testing.assert_allclose(models[0], expected)
        chains = self.read_beta(pdb, column=slice(21, 22), dtype=str)[0]
        np.testing.assert_array_equal(chains, np.array(["U", "L", "X"])[result.leaflet[:, 3]])

        universe = mda.Universe(str(pdb), str(xtc))
        assert universe.trajectory.n_frames == 3
        assert universe.atoms.resids.tolist() == result.resids.tolist()
        for ts, t in zip(universe.trajectory, [3, 5, 7]):
            np.testing.assert_allclose(ts.positions, result.positions[:, t], atol=0.01)
            np.testing.assert_allclose(ts.dimensions[:3], result.box[t, :3], rtol=1e-5)

    def test_write_pdb_without_trajectory(self, result, tmp_path):
        """
        Without trajectory, only the PDB file of the first frame is written
        """
        result.write_pdb(tmp_path / "domains.pdb", value="ordered")
        assert [path.name for path in tmp_path.iterdir()] == ["domains.pdb"]
        np.testing.assert_allclose(self.read_beta(tmp_path / "domains.pdb")[0], result.lipid_values("ordered")[:, 0])
        with pytest.raises(ValueError, match="No frames"):
            result.write_pdb(tmp_path / "empty.pdb", frames=[])

    def test_write_pdb_universe(self, result, tmp_path):
        """
        All atoms of the membrane carry the value of their residue; the trajectory contains the selected atoms of the
        analysed trajectory frames
        """
        pdb, dcd = tmp_path / "membrane.pdb", tmp_path / "membrane.dcd"
        universe = utils.make_universe()
        select = "resname DPPC DIPC CHOL"
        result.write_pdb(pdb, value="ordered", frames=[1, 2], universe=universe, select=select, trajectory=dcd)
        beta = self.read_beta(pdb)[0]
        atoms = universe.select_atoms(select)
        expected = result.lipid_values("ordered")[result.lipid_index(atoms.resids), 1]
        np.testing.assert_allclose(beta, expected)
        written = mda.Universe(str(pdb), str(dcd))
        assert written.trajectory.n_frames == 2
        for ts, t in zip(written.trajectory, [1, 2]):
            _ = universe.trajectory[int(result.frames[t])]
            np.testing.assert_allclose(ts.positions, atoms.positions, atol=1e-3)

    def test_write_values(self, result, tmp_path):
        """
        Values of every frame as text table (rows: frames, columns: lipids) with frames and resids in the header
        """
        path = tmp_path / "values.txt"
        result.write_values(path, value="ordered", frames=slice(2, 6))
        values = np.loadtxt(path)
        np.testing.assert_array_equal(values, result.lipid_values("ordered")[:, 2:6].T)
        with open(path, encoding="utf-8") as file:
            header = [next(file) for _ in range(3)]
        assert header[1].split()[2:] == [str(f) for f in result.frames[2:6]]
        assert header[2].split()[2:] == [str(r) for r in result.resids]

    def test_lipid_values(self, result):
        """
        Values for visualization
        """
        assert set(np.unique(result.lipid_values("ordered"))) <= {-1.0, 0.0, 1.0}
        with pytest.raises(ValueError):
            result.lipid_values("unknown")
        with pytest.raises(ValueError):
            result.lipid_values(np.zeros((2, 2)))


def test_domain_analysis_on_real_result(result):
    """
    DomainAnalysis on the test membrane: serial and parallel runs agree (up to floating point rounding of the
    Gaussian filter in other processes), and the areas are consistent
    """
    serial = domhmm.DomainAnalysis(result).run(n_jobs=1)
    parallel = domhmm.DomainAnalysis(result).run(n_jobs=2)
    for name in ("domains", "leaflets", "registration"):
        for key, values in serial.results[name].items():
            if np.issubdtype(np.asarray(values).dtype, np.floating):
                np.testing.assert_allclose(values, parallel.results[name][key], rtol=1e-12, atol=1e-15)
            else:
                np.testing.assert_array_equal(values, parallel.results[name][key])
    domains, leaflets = serial.results.domains, serial.results.leaflets
    for t in range(result.n_frames):
        for leaflet in range(2):
            row = (leaflets["frame_index"] == t) & (leaflets["leaflet"] == leaflet)
            mask = (domains["frame_index"] == t) & (domains["leaflet"] == leaflet)
            assert domains["n_lipids"][mask].sum() == leaflets["n_domain_lipids"][row][0]
            assert domains["area"][mask].sum() == pytest.approx(
                leaflets["ordered_area_fraction"][row][0] * leaflets["area"][row][0], rel=1e-5)
    tracks = serial.track_domains()
    assert np.all((tracks.track >= 0) == result.in_domain)
