"""
Unit tests for the check functions in domhmm.analysis.validation: seed, leaflet update rates, simulation box, head
group atoms, manual leaflets and leaflet assignment.
"""
import logging

import numpy as np
import pytest

from ..analysis import base, validation
from . import utils


@pytest.fixture(scope="module", name="universe")
def fixture_universe():
    """
    MDA universe of test environment
    """
    return utils.make_universe()


@pytest.fixture(scope="module", name="analysis")
def fixture_analysis(universe):
    """
    Standard analysis options
    """
    return base.LeafletAnalysisBase(universe_or_atomgroup=universe, **utils.default_inputs())


class TestValidation:
    """
    Tests for the input and result checks, directly and through LeafletAnalysisBase.
    """

    # ------------------------------ DIRECT TESTS OF THE CHECK FUNCTIONS ----------------------------------------- #
    @pytest.mark.parametrize("name", ["check_head_atoms", "check_manual_leaflets", "check_leaflet_assignment"])
    def test_check_functions_are_methods(self, name):
        """
        The check functions with self remain methods of LeafletAnalysisBase (self.<name>(...) works)
        """
        assert getattr(base.LeafletAnalysisBase, name) is getattr(validation, name)

    def test_static_check_functions(self):
        """
        The check functions without self are static methods of LeafletAnalysisBase
        """
        assert base.LeafletAnalysisBase.check_box is validation.check_box
        assert base.LeafletAnalysisBase._check_seed is validation.check_seed  # pylint: disable=protected-access
        assert base.LeafletAnalysisBase._check_rate is validation.check_rate  # pylint: disable=protected-access

    def test_check_seed(self):
        """
        Valid seeds are returned as Python int, None is replaced by a drawn seed, invalid seeds raise a ValueError
        """
        assert validation.check_seed(7) == 7
        assert isinstance(validation.check_seed(np.uint32(7)), int)
        assert 0 <= validation.check_seed(None) < 2 ** 32
        with pytest.raises(ValueError, match="'seed' must be None or an integer"):
            validation.check_seed(-1)

    @pytest.mark.parametrize("rate, allow_none, expected", [(1, False, 1), (np.int64(3), True, 3), (None, True, None)])
    def test_check_rate_valid(self, rate, allow_none, expected):
        """
        Positive integers (and None, if allowed) are accepted
        """
        assert validation.check_rate(rate, "rate", allow_none=allow_none) == expected

    @pytest.mark.parametrize("rate, allow_none", [(None, False), (0, True), (1.0, True), (False, True)])
    def test_check_rate_invalid(self, rate, allow_none):
        """
        None (if not allowed), non-positive and non-integer rates raise a ValueError naming the parameter
        """
        with pytest.raises(ValueError, match="'my_rate' must be"):
            validation.check_rate(rate, "my_rate", allow_none=allow_none)

    def test_check_box(self):
        """
        Rectangular boxes pass (within the tolerance), triclinic boxes and missing box dimensions raise a ValueError
        """
        validation.check_box(np.array([100.0, 100.0, 80.0, 90.0, 90.0, 90.0]))
        validation.check_box(np.array([100.0, 100.0, 80.0, 90.005, 89.995, 90.0]))
        with pytest.raises(ValueError, match="rectangular"):
            validation.check_box(np.array([100.0, 100.0, 80.0, 90.0, 90.0, 60.0]))
        with pytest.raises(ValueError, match="box dimensions"):
            validation.check_box(None)

    # ------------------------------ CHECKS THROUGH LeafletAnalysisBase ------------------------------------------ #

    @staticmethod
    def _new_analysis(uni=None, **kwargs):
        """
        LeafletAnalysisBase on a fresh universe (the module-scoped universe must not be modified)
        """
        uni = utils.make_universe() if uni is None else uni
        if "dimensions" in kwargs:
            uni.dimensions = kwargs.pop("dimensions")
        inputs = utils.default_inputs()
        inputs["universe_or_atomgroup"] = uni
        inputs["leaflet_select"] = "auto"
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
        """
        Valid leaflet update rates are stored as integers, lipid_leaflet_rate is None by default
        """
        analysis = self._new_analysis(lipid_leaflet_rate=np.int64(10), sterol_leaflet_rate=5)
        assert analysis.lipid_leaflet_rate == 10 and analysis.sterol_leaflet_rate == 5
        assert self._new_analysis().lipid_leaflet_rate is None

    @pytest.mark.parametrize("seed", [-1, 2 ** 32, 1.5, "42", True, [1, 2]])
    def test_seed_invalid(self, seed):
        """
        The seed must be None or an integer between 0 and 2**32 - 1
        """
        with pytest.raises(ValueError, match="'seed' must be None or an integer"):
            self._new_analysis(seed=seed)

    def test_seed_valid(self):
        """
        Integer seeds are kept, a missing seed is replaced by a drawn one that is stored on the object
        """
        assert self._new_analysis(seed=0).seed == 0
        assert self._new_analysis(seed=np.int64(2 ** 32 - 1)).seed == 2 ** 32 - 1
        assert self._new_analysis().seed == utils.TEST_SEED
        drawn = [self._new_analysis(seed=None).seed for _ in range(2)]
        for seed in drawn:
            assert isinstance(seed, int) and 0 <= seed < 2 ** 32
        # Without a user seed, every analysis gets a new seed (equal seeds have a chance of 2**-32)
        assert drawn[0] != drawn[1]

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
        uni = utils.make_universe()
        reference = self._new_analysis(uni).leaflet_selection_no_sterol
        with caplog.at_level(logging.WARNING):
            self._new_analysis(uni, leaflet_select=[reference["1"], reference["0"]])
        assert "may be wrong" in caplog.text
