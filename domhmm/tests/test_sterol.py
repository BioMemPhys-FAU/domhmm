import numpy as np
from unittest.mock import Mock
from MDAnalysis.analysis.results import Results
from domhmm.analysis.domhmm import PropertyCalculation

from types import SimpleNamespace
import pytest
from domhmm.analysis import algorithms


def test_asymmetric_sterol_flip_flop():

    """
    Check the behavior of DomHMM handling sterol changing leaflets in asymmetric membranes.

    """

    # Create a minimal analysis object without loading a trajectory.
    a = object.__new__(PropertyCalculation)

    a.asymmetric_membrane = True
    a.unique_resnames = ["CHOL"]
    a.tails = {}
    a.sterol_heads = {"CHOL": "ROH"}
    a.sterol_tails_selection = {"CHOL": None}
    a.max_tail_len = 0

    a.residue_ids = {"CHOL": np.array([101, 102])}
    a.resids_index_map = {101: 0, 102: 1}

    # Include flip-flop, flat sterols and singleton sequences.
    # Remember 0->Upper leaflet, 1->Lower leafet, -1->Flat inside the membrane
    a.leaflet_assignment = np.array([
        [0, 0, -1, 1, 1, 0, 0],
        [1, 1, 1, -1, 0, -1, 0],
    ])

    a.n_init_hmm = 1
    a.result_plots = False
    a.results = Results()

    # Distinct feature values allow us to detect incorrect
    # ordering or duplication of individual observations.
    # Synthetic train data for each fake sterol
    a.results.train = np.arange(
        28, dtype=float
    ).reshape(2, 7, 2)

    # As in the real pipeline -> Train data for cholesterol within the leaflet is excluded
    a.results.train[a.leaflet_assignment == -1] = np.nan

    # Copy original data for checking later if the pipeline modified the data unintended
    original = a.results.train.copy()

    # Initialize fake GMM
    a.results.GMM = {
        "CHOL": {0: object(), 1: object()}
    }

    # Initialize storage directories for HMM and its predictions
    a.results.HMM = {}
    a.results.HMM_Pred = {}

    # Create two mock HMMs instead of fitting actual Gaussian HMMs.
    # This makes the test independent of random initialization,
    # numerical convergence and statistical classification accuracy.
    #
    # Both models have identical mean vectors:
    # State 0: higher APL, lower Scc -> disordered
    # State 1: lower APL, higher Scc -> ordered
    #
    # This ensures that hmm_diff_checker() does not invert
    # the predicted state labels.
    upper = Mock(means_=np.array([
        [60., 0.2], [40., 0.8]
    ]))
    lower = Mock(means_=upper.means_.copy())
    
    # Replace the actual Viterbi decoding with predefined predictions.
    # Irrespective of the structural properties of the input data,
    # the upper-leaflet HMM always predicts state 1 (ordered),
    # whereas the lower-leaflet HMM always predicts state 0 (disordered).
    #
    # Different predictions allow us to verify whether DomHMM
    # selects the correct leaflet-specific HMM for each observation.
    upper.predict.side_effect = (
        lambda X, lengths: np.ones(len(X), dtype=int)
    )
    lower.predict.side_effect = (
        lambda X, lengths: np.zeros(len(X), dtype=int)
    )
    
    # Replace the actual HMM fitting function with a mock function.
    # The first call returns the upper-leaflet HMM, while the
    # second call returns the lower-leaflet HMM.
    #
    # No statistical fitting is performed. However, the mock records
    # all function arguments, allowing us to verify afterwards that
    # the correct observations and sequence lengths were passed.
    a.fit_hmm = Mock(side_effect=[upper, lower])
    
    # Execute the actual DomHMM training data preparation.
    # This separates sterol observations according to their
    # frame-wise leaflet assignments.
    a.prepare_train_data()
    
    # Execute the actual DomHMM HMM workflow using the mock models.
    # This tests the preparation of contiguous sequences, the passing
    # of sequence lengths, leaflet-specific prediction and reconstruction
    # of the original lipid/frame arrangement.
    #
    # An empty dictionary is sufficient for hmm_kwargs because
    # the actual HMM fitting function has been replaced by a mock.
    a.HMM({})

    # Verify the observations and sequence lengths passed
    # to training and prediction for both leaflets.
    for leaflet, model, expected in [ (0, upper, [2, 2, 1, 1]), (1, lower, [2, 3]) ]:

      
        fit_kwargs = (a.fit_hmm.call_args_list[leaflet].kwargs)

        # Check if the prepare_train_data() function returns the expected lengths for each cholesterol molecule
        assert fit_kwargs["external_lengths"] == expected

        X = original[a.leaflet_assignment == leaflet]

        # Test if the correct train data is used for fitting the HMM
        np.testing.assert_array_equal(
            fit_kwargs["data"], X
        )

        # each leaflet-specific HMM should receive all its valid contiguous observation sequences through a single call
        model.predict.assert_called_once()

        # Was the correct train data used to predict states
        np.testing.assert_array_equal(
            model.predict.call_args.args[0], X
        )

        # Was the correct contigious splitting used for predicting states
        assert (
            model.predict.call_args.kwargs["lengths"]
            == expected
        )
    
    prediction = a.results.HMM_Pred["CHOL"]
    leaflet = a.leaflet_assignment
    
    # Upper-leaflet observations must be ordered.
    assert np.all(prediction[leaflet == 0] == 1)
    
    # Lower-leaflet observations must be disordered.
    assert np.all(prediction[leaflet == 1] == 0)
    
    # Flat sterols must retain state 0.
    assert np.all(prediction[leaflet == -1] == 0)

    # Ensure preprocessing did not modify the original data.
    np.testing.assert_array_equal(
        a.results.train, original
    )



from types import SimpleNamespace
import pytest
from domhmm.analysis import algorithms


# Execute the same test for four different combinations of
# sterol order parameters.
#
# scc1: Order parameters of the two CHOL molecules.
# scc2: Order parameters of the two CHX molecules.
# expected: Expected residue indices of all flat sterols.
#
# A sterol is considered flat if its Scc value is below -0.25.
@pytest.mark.parametrize(
    "scc1,scc2,expected",
    [
        # Both sterol species contain a flat sterol.
        ([-0.4, 0.8], [-0.3, 0.7], [0, 2]),

        # Only the first species contains a flat sterol.
        ([-0.4, 0.8], [0.5, 0.7], [0]),

        # Only the second species contains a flat sterol.
        ([0.4, 0.8], [-0.3, 0.7], [2]),

        # Neither species contains a flat sterol.
        ([0.4, 0.8], [0.5, 0.7], []),
    ]
)
def test_flat_sterols_multiple_species(
    monkeypatch, scc1, scc2, expected
):
    # Create a minimal PropertyCalculation object without
    # calling its constructor or loading an MD trajectory.
    a = object.__new__(PropertyCalculation)

    # No phospholipids are required for this test.
    a.resid_tails_selection = {}

    # Define two artificial sterol species, each consisting
    # of two molecules.
    #
    # SimpleNamespace acts as a minimal replacement for an
    # MDAnalysis AtomGroup, providing only the resids attribute
    # required by order_parameter().
    a.sterol_tails_selection = {
        "CHOL": SimpleNamespace(
            resids=np.array([101, 102])
        ),
        "CHX": SimpleNamespace(
            resids=np.array([103, 104])
        ),
    }

    # Map the original residue IDs to the corresponding
    # row indices in the training data array.
    a.resids_index_map = {
        101: 0, 102: 1, 103: 2, 104: 3
    }

    # Initialize the training data array:
    # Axis 0: Four sterol molecules.
    # Axis 1: One analyzed trajectory frame.
    # Axis 2: Three structural feature columns:
    #         Column 0: Area per lipid.
    #         Column 1: Scc of CHOL.
    #         Column 2: Scc of CHX.
    a.results = Results()
    a.results.train = np.zeros((4, 1, 3))

    # Process the first and only trajectory frame.
    a.index = 0

    # No phospholipid order parameter columns are required
    # in this artificial training data layout.
    a.max_tail_len = 0

    # Replace the actual calculation of order parameters
    # with a mock that returns predefined Scc values.
    #
    # The first call returns the order parameters of CHOL,
    # while the second call returns those of CHX.
    #
    # This avoids calculating molecular orientations from
    # actual coordinates and isolates the handling of flat sterols.
    #
    # monkeypatch automatically restores the original function
    # after the test has finished.
    monkeypatch.setattr(
        algorithms,
        "calc_order_parameter",
        Mock(side_effect=[
            np.array(scc1),
            np.array(scc2),
        ]),
    )

    # Execute the actual DomHMM order_parameter() function.
    #
    # All flat sterol indices must be accumulated across
    # both species rather than overwritten when processing
    # the next sterol species.
    #
    # This assertion specifically protects against the
    # previously identified multiple-sterol-species bug.
    assert list(a.order_parameter()) == expected

    # Verify that flat sterols also receive NaN as their
    # order parameter in the training data array.
    #
    # Concatenate the predefined order parameters of both
    # species to iterate over all four sterol molecules.
    for i, scc in enumerate(scc1 + scc2):

        # The first two molecules belong to CHOL (column 1),
        # while the last two belong to CHX (column 2).
        column = 1 if i < 2 else 2

        # The stored order parameter must be NaN if and only
        # if the predefined Scc value is below -0.25.
        #
        # This checks both that flat sterols receive NaN and
        # that non-flat sterols retain finite order parameters.
        assert (
            np.isnan(a.results.train[i, 0, column])
            == (scc < -0.25)
        )

