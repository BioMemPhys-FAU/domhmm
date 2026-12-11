"""
Tests for the composition and interleaflet registration of ordered domains (domhmm.DomainAnalysis) on synthetic lattice
membranes with known results.
"""
import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
import pytest
import scipy.ndimage
import scipy.stats

import domhmm
from . import utils

NX = NY = 10
SPACING = 8.0
N = NX * NY


def block(i_range, j_range, leaflet=0):
    """
    Lipid indices of a rectangular block of grid points
    """
    return [utils.lattice_index(i, j, leaflet=leaflet) for i in i_range for j in j_range]


def labels(*domain_lists, n_frames=1):
    """
    Domain label array with the given lipid lists as domains 0, 1, ... in every frame
    """
    domain = np.full((2 * N, n_frames), -1, dtype=np.int32)
    for label, lipids in enumerate(domain_lists):
        domain[lipids] = label
    return domain


def direct_registration(xy_upper, xy_lower, length, sigma):
    """
    Registration as in LiPyphilic's Registration analysis (numpy histogram, scipy Gaussian filter and pearsonr)
    """
    bins = np.linspace(0, length, length + 1)
    maps = [scipy.ndimage.gaussian_filter(np.histogram2d(xy[:, 0], xy[:, 1], bins=bins)[0], sigma=sigma, mode="wrap")
            for xy in (xy_upper, xy_lower)]
    return scipy.stats.pearsonr(maps[0].ravel(), maps[1].ravel())[0], maps


class TestComposition:
    """
    p(Composition) of ordered and disordered regions
    """

    def test_known_composition(self):
        """
        Domain of 3 A + 1 B lipids in the upper leaflet; the lower leaflet has no domain
        """
        resnames = np.array(["A"] * (2 * N), dtype=object)
        resnames[[1, 3, 5, 7, 9]] = "B"
        domain = labels([0, 1, 2, 4])
        composition = domhmm.DomainAnalysis(utils.lattice_result(domain, resnames=resnames)).composition()

        assert composition["ordered"]["A"][0, 0] == pytest.approx(0.75)
        assert composition["ordered"]["B"][0, 0] == pytest.approx(0.25)
        assert np.isnan(composition["ordered"]["A"][0, 1])
        # Upper disordered: 96 lipids, 4 of them B
        assert composition["disordered"]["B"][0, 0] == pytest.approx(4 / 96)
        assert composition["disordered"]["A"][0, 1] == pytest.approx(1.0)
        np.testing.assert_array_equal(composition["counts"]["ordered"], [[4, 0]])
        np.testing.assert_array_equal(composition["counts"]["disordered"], [[96, 100]])

    def test_excluded_lipids(self):
        """
        Lipids excluded from the leaflets are neither ordered nor disordered
        """
        result = utils.lattice_result(labels([0, 1]))
        result.leaflet[[0, 50, 150], 0] = -1
        result.domain[[0, 50, 150], 0] = -1
        composition = domhmm.DomainAnalysis(result).composition()
        np.testing.assert_array_equal(composition["counts"]["ordered"], [[1, 0]])
        np.testing.assert_array_equal(composition["counts"]["disordered"], [[97, 99]])


class TestDomainStatistics:
    """
    Size and number of the ordered domains
    """

    def test_known_domains(self):
        """
        Frame 0: domains of 4 and 2 lipids in the upper leaflet, 3 lipids in the lower leaflet; frame 1: no domain.
        Excluded lipids are not counted.
        """
        domain = np.full((2 * N, 2), -1, dtype=np.int32)
        domain[[0, 1, 2, 3], 0] = 0
        domain[[50, 51], 0] = 1
        domain[[N, N + 1, N + 2], 0] = 0
        result = utils.lattice_result(domain)
        result.leaflet[N + 2, 0] = -1
        statistics = domhmm.DomainAnalysis(result).domain_statistics()
        np.testing.assert_array_equal(statistics["sizes"][0], [4, 2])
        np.testing.assert_array_equal(statistics["sizes"][1], [2])
        np.testing.assert_array_equal(statistics["numbers"], [[2, 1], [0, 0]])

    def test_matches_clustering_dict(self):
        """
        Same sizes and numbers as counted from the clusters in the format of PropertyCalculation.results["Clustering"]
        """
        rng = np.random.default_rng(5)
        domain = np.where(rng.random((2 * N, 6)) < 0.5, rng.integers(0, 4, (2 * N, 6)), -1).astype(np.int32)
        domain[:, 2] = -1
        result = utils.lattice_result(domain)
        clusters = result.to_clustering_dict()
        statistics = domhmm.DomainAnalysis(result).domain_statistics()
        for leaflet in range(2):
            sizes = [len(d) for c in clusters[str(leaflet)].values() for d in c]
            numbers = [len(c) for c in clusters[str(leaflet)].values()]
            np.testing.assert_array_equal(statistics["sizes"][leaflet], sizes)
            np.testing.assert_array_equal(statistics["numbers"][:, leaflet], numbers)


class TestRegistration:
    """
    Pearson correlation of the smoothed head group densities of both leaflets
    """

    def test_perfect_registration(self):
        """
        The same domain in both leaflets: the ordered and disordered densities are identical
        """
        lipids = block(range(2, 6), range(2, 6))
        domain = labels(lipids + [k + N for k in lipids], n_frames=2)
        registration = domhmm.DomainAnalysis(utils.lattice_result(domain)).registration(sigma=5)
        np.testing.assert_allclose(registration["ordered"], 1.0)
        np.testing.assert_allclose(registration["disordered"], 1.0)
        assert registration["density_ordered"].shape == (2, 80, 80)
        np.testing.assert_allclose(registration["density_ordered"][0], registration["density_ordered"][1])
        np.testing.assert_allclose(registration["edges"], np.arange(81.0))

    @pytest.mark.parametrize("sigma", [3, 10])
    def test_matches_direct_calculation(self, sigma):
        """
        Shifted domains: same values as LiPyphilic's procedure, also for positions outside of the box
        """
        upper = block(range(1, 5), range(1, 5))
        lower = block(range(3, 8), range(2, 6), leaflet=1)
        result = utils.lattice_result(labels(upper + lower))
        result.positions[upper[:4], 0, 0] += 80.0  # periodic images, wrapped into the box
        registration = domhmm.DomainAnalysis(result).registration(sigma=sigma, keep_frames=True)

        xy = np.mod(result.positions[:, 0, :2].astype(np.float64), 80.0)
        in_domain = result.domain[:, 0] >= 0
        for region, mask in (("ordered", in_domain), ("disordered", ~in_domain)):
            expected, maps = direct_registration(xy[:N][mask[:N]], xy[N:][mask[N:]], 80, sigma)
            assert registration[region][0] == pytest.approx(expected, abs=1e-12)
            np.testing.assert_allclose(registration[f"densities_{region}"][0], maps, atol=1e-12)
        assert registration["ordered"][0] < 1.0

    def test_empty_region(self):
        """
        No domain in the lower leaflet: no ordered registration
        """
        registration = domhmm.DomainAnalysis(utils.lattice_result(labels([0, 1, 2]))).registration()
        assert np.isnan(registration["ordered"][0])
        assert np.isfinite(registration["disordered"][0])

    def test_bins_and_box_length(self):
        """
        Number of bins and length of the histogram square
        """
        analysis = domhmm.DomainAnalysis(utils.lattice_result(labels([0, 1, N, N + 1])))
        registration = analysis.registration(n_bins=40, box_length=79.2)
        np.testing.assert_allclose(registration["edges"], np.linspace(0, 80, 41))
        assert registration["density_disordered"].shape == (2, 40, 40)
        assert "densities_ordered" not in registration

    def test_parallel(self):
        """
        Serial and parallel runs agree
        """
        rng = np.random.default_rng(1)
        domain = np.where(rng.random((2 * N, 6)) < 0.3, 0, -1).astype(np.int32)
        analysis = domhmm.DomainAnalysis(utils.lattice_result(domain))
        serial = analysis.registration(keep_frames=True)
        parallel = analysis.registration(keep_frames=True, n_jobs=2)
        for key, values in serial.items():
            np.testing.assert_allclose(values, parallel[key], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(serial["density_ordered"], serial["densities_ordered"].mean(0))

    def test_invalid_input(self):
        """
        Wrong input types and parameters
        """
        with pytest.raises(TypeError):
            domhmm.DomainAnalysis({"domain": 1})
        with pytest.raises(ValueError):
            domhmm.DomainAnalysis(utils.lattice_result(labels([0]))).registration(sigma=-1)


def lattice_universe(z_tails, box_z=100.0):
    """
    Universe with one residue per lipid of the lattice_result and two tails of two atoms each, with z positions
    ``z_tails`` of shape (n_lipids, 4) in the order C1A, C2A, C1B, C2B
    """
    n_res = len(z_tails)
    universe = mda.Universe.empty(4 * n_res, n_residues=n_res, atom_resindex=np.repeat(np.arange(n_res), 4),
                                  trajectory=True)
    universe.add_TopologyAttr("names", ["C1A", "C2A", "C1B", "C2B"] * n_res)
    universe.add_TopologyAttr("resnames", ["LIPA"] * n_res)
    universe.add_TopologyAttr("resids", np.arange(1, n_res + 1))
    universe.atoms.positions = np.column_stack((np.zeros(4 * n_res), np.zeros(4 * n_res), np.ravel(z_tails)))
    universe.dimensions = [80.0, 80.0, box_z, 90.0, 90.0, 90.0]
    return universe


class TestThicknessAndProperties:
    """
    Lipid thickness (LiPyphilic's ZThickness) and average properties of L_o and L_d lipids
    """

    def test_thickness(self):
        """
        Mean of the z extent of both tails, corrected for lipids split across the periodic boundary in z
        """
        result = utils.lattice_result(labels([0, 1]))
        result.parameters["tails"] = {"LIPA": [["C1A", "C2A"], ["C1B", "C2B"]]}
        z_tails = np.tile([60.0, 70.0, 60.0, 74.0], (2 * N, 1))
        z_tails[3] = [99.0, 3.0, 50.0, 56.0]  # first tail split across the boundary: extent 4
        thickness = domhmm.DomainAnalysis(result).calc_thickness(lattice_universe(z_tails))
        assert thickness.shape == (2 * N, 1)
        assert thickness[0, 0] == pytest.approx(12.0)
        assert thickness[3, 0] == pytest.approx(5.0)

    def test_thickness_requires_tails(self):
        """
        Without the tail definitions of the analysis, the thickness cannot be calculated
        """
        with pytest.raises(ValueError):
            analysis = domhmm.DomainAnalysis(utils.lattice_result(labels([0])))
            analysis.calc_thickness(lattice_universe(np.zeros((2 * N, 4))))

    def test_domain_properties(self):
        """
        Averages over the L_o and L_d lipids of each leaflet, sterols separately
        """
        lipids = block(range(2, 6), range(2, 6))
        resnames = np.array(["LIPA"] * (2 * N), dtype=object)
        resnames[[lipids[0], 99, N + 99]] = "CHOL"
        result = utils.lattice_result(labels(lipids), resnames=resnames)
        result.sterols = ["CHOL"]
        result.scc[lipids, :, 0] = 0.8
        result.scc[[lipids[0], 99, N + 99], :, 0] = [[0.9], [0.4], [0.3]]
        result.scc[[lipids[0], 99, N + 99], :, 1] = np.nan
        thickness = np.where(result.domain >= 0, 10.0, 8.0)

        properties = domhmm.DomainAnalysis(result, thickness=thickness).domain_properties()
        ordered, disordered = properties["ordered"], properties["disordered"]
        assert set(ordered) == {"APL", "SCC1", "SCC2", "P2", "d"}
        np.testing.assert_allclose(ordered["APL"], [[64.0, np.nan]])
        np.testing.assert_allclose(ordered["SCC1"][0, 0], 0.8)
        np.testing.assert_allclose(ordered["SCC2"][0, 0], 0.5)
        np.testing.assert_allclose(ordered["P2"], [[0.9, np.nan]])
        np.testing.assert_allclose(disordered["P2"], [[0.4, 0.3]])
        np.testing.assert_allclose(disordered["SCC1"], [[0.5, 0.5]])
        np.testing.assert_allclose(ordered["d"][0, 0], 10.0)
        np.testing.assert_allclose(disordered["d"], [[8.0, 8.0]])

    def test_without_sterols_and_thickness(self):
        """
        No P2 without sterols, no thickness without calc_thickness
        """
        properties = domhmm.DomainAnalysis(utils.lattice_result(labels([0, 1]))).domain_properties()
        assert set(properties["ordered"]) == {"APL", "SCC1", "SCC2"}
        with pytest.raises(ValueError):
            domhmm.DomainAnalysis(utils.lattice_result(labels([0])), thickness=np.zeros((3, 1)))


class TestPlots:
    """
    Figures of the composition and the domain properties
    """

    @pytest.fixture(name="analysis")
    def fixture_analysis(self):
        """
        Random domains in a membrane with two lipid types and cholesterol
        """
        rng = np.random.default_rng(3)
        resnames = np.array(["LIPA", "LIPB", "CHOL"] * 66 + ["LIPA"] * 2, dtype=object)
        domain = np.where(rng.random((2 * N, 4)) < 0.4, 0, -1).astype(np.int32)
        result = utils.lattice_result(domain, resnames=resnames)
        result.sterols = ["CHOL"]
        return domhmm.DomainAnalysis(result, thickness=rng.normal(9.0, 1.0, (2 * N, 4)))

    def test_plot_composition(self, analysis, tmp_path):
        """
        One histogram per lipid type and region, saved to a file
        """
        figure = analysis.plot_composition(filename=tmp_path / "composition.png")
        assert (tmp_path / "composition.png").exists()
        for ax in figure.axes:
            assert [t.get_text() for t in ax.get_legend().get_texts()] == list(analysis.result.lipid_types)
        figure = analysis.plot_composition(leaflet=1, resnames=["LIPA"], colors={"LIPA": "k"})
        assert len(figure.axes[0].patches) == 1
        plt.close("all")

    def test_plot_domain_properties(self, analysis, tmp_path):
        """
        Four panels with sterols and thickness, two without
        """
        figure = analysis.plot_domain_properties(filename=tmp_path / "properties.png")
        assert len(figure.axes) == 4 and (tmp_path / "properties.png").exists()
        analysis.thickness = None
        analysis.result.sterols = []
        figure = analysis.plot_domain_properties(leaflet=0)
        assert len(figure.axes) == 2
        plt.close("all")

    def test_plot_registration(self, analysis, tmp_path):
        """
        Histograms of the registration of both regions
        """
        registration = analysis.registration(sigma=5)
        figure = analysis.plot_registration(registration, filename=tmp_path / "registration.png")
        assert len(figure.axes) == 2 and (tmp_path / "registration.png").exists()
        assert sum(patch.get_height() for patch in figure.axes[0].patches) == np.isfinite(registration["ordered"]).sum()
        plt.close("all")

    def test_plot_domain_sizes_and_numbers(self, analysis, tmp_path):
        """
        Histograms of the domain sizes and numbers of both leaflets with common bins
        """
        statistics = analysis.domain_statistics()
        figure = analysis.plot_domain_sizes(statistics, filename=tmp_path / "sizes.png")
        assert (tmp_path / "sizes.png").exists()
        for ax, sizes in zip(figure.axes, statistics["sizes"]):
            assert sum(patch.get_height() for patch in ax.patches) == len(sizes)
            assert ax.get_xlim()[1] % 10 == 0
        figure = analysis.plot_domain_numbers(statistics, leaflet_names=("exoplasmic", "cytoplasmic"),
                                              filename=tmp_path / "numbers.png")
        assert (tmp_path / "numbers.png").exists()
        assert figure.axes[0].get_title() == "Number of ordered domains in exoplasmic leaflet"
        plt.close("all")
