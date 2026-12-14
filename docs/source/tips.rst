Tips for Usage
================

This page contains useful tips that will improve your experience of DomHMM

.. tip::
    Check the :doc:`limitations` page before running an analysis. Several requirements do not produce an error message
    when they are violated, but silently give wrong results: a planar bilayer with its normal along z, a rectangular box,
    exactly one head group atom per lipid in ``heads`` and ``sterol_heads``, and only lipids and sterols in
    ``membrane_select``.

.. tip::
    If phospholipids can flip between the leaflets in your simulation, use ``lipid_leaflet_rate=1`` to update the leaflet
    assignment in every frame. By default, lipids keep the leaflet of the first frame.

.. tip::
    Save the results with ``model.get_result().save("domhmm_result.pkl.gz")`` instead of pickling the ``model`` itself.
    The :class:`~domhmm.DomHMMResult` does not need the trajectory files and can be loaded and analysed on any machine,
    while a pickled ``PropertyCalculation`` reopens the trajectory from its original location (see :doc:`post-analysis`).

.. tip::
    The lipid thickness is the only post-analysis step that needs the trajectory. Calculate it once with
    ``DomainAnalysis.calc_thickness(universe)``, save it with ``numpy.save`` and pass it back later with
    ``DomainAnalysis(result, thickness=...)``.

.. tip::
    The plot functions of :class:`~domhmm.DomainAnalysis` combine both leaflets by default, as in the publication for
    symmetric membranes. For asymmetric membranes, plot each leaflet separately with ``leaflet=0`` (upper) and
    ``leaflet=1`` (lower).

.. tip::
    The registration analysis runs in parallel with ``n_jobs=-1``. Its Gaussian width ``sigma`` is given in bins, i.e. in
    Å for the default 1 Å bins. If your DomHMM analysis did not start at the first frame of the trajectory, pass the box
    length of the first trajectory frame with ``box_length`` to reproduce the values of LiPyphilic's ``Registration``.

.. tip::
    DomHMM first fits a Gaussian mixture model (GMM) to the lipid features. It then fits a Gaussian hidden Markov model (GHMM) to the time series of individual lipids to infer their order state in each frame.

To initialize the GHMM with the state-specific means and covariance matrices from the GMM, we recommend ``hmm_kwargs={"init_params": "st", "params": "stmc"}``. With ``init_params="st"``, ``hmmlearn`` randomly initializes only the initial state probabilities and the transition matrix. The means and covariance matrices are initialized from the GMM. With ``params="stmc"``, all four sets of parameters are updated during fitting.

After fitting, check that the GHMM means and covariances are consistent with the observed distributions of area per lipid (APL) and the tail order parameters (SCC). The diagnostic plot ``d.pdf`` can help you assess whether the fitted states are physically meaningful.

.. tip::
    DomHMM is a fresh open source project. If you face any problems or bugs, you can refer it in issue pages of project's repository. We are looking forward to improve our project and support our users.

.. tip::
    In our tests, a MARTINI molecular dynamics simulation with 2000 frames with 720 lipids took around 25 to 30 minutes on a Apple M2 chip.

.. tip::
    Simultaneously running more than one DomHMM analysis may cause deadlock due to core allocation logic of ``hmmlearn`` library.

.. tip::
    You can check out :doc:`api` page to gain further information about each functions of DomHMM. It may be useful to learn effects of optimizing parameters.
