How to Run DomHMM
=================

This section explains how to configure and run DomHMM with several different options.

.. note::
    In the project's ``/example`` directory, you can find real-life examples of DomHMM.

.. _preparing-your-simulation:

Preparing Your Simulation
-------------------------

DomHMM assumes that the membrane is a **planar bilayer whose normal is parallel to the z-axis** of the simulation box:

* Leaflets are assigned by their position along z (leaflet ``0`` is the upper leaflet, leaflet ``1`` the lower one).
* The :math:`S_{CC}` order parameters are calculated with respect to the z-axis.
* The area per lipid is obtained from a Voronoi tessellation of the head group positions in the xy-plane.

Curved membranes such as vesicles or buckled bilayers are therefore not supported.

Before running DomHMM, we recommend making all molecules whole and centering the membrane in the box. With GROMACS, this can be done with

.. code-block:: bash

    gmx trjconv -f traj_comp.xtc -s topol.tpr -n membrane.ndx -o traj_centered.xtc -pbc mol -center

* ``membrane.ndx`` is an index file containing a group with all membrane molecules (e.g., created with ``gmx make_ndx``).
* When prompted, select the membrane group for centering and ``System`` for the output, so that the number of atoms in the output trajectory matches ``topol.tpr``.
* ``-pbc mol`` makes all molecules whole and ``-center`` places the center of the membrane in the center of the box.
* Use ``traj_centered.xtc`` together with ``topol.tpr`` to create the MDAnalysis universe (see below).

.. important::
    Please also read :doc:`limitations` before running an analysis. Violating these assumptions can silently lead to wrong results.

Running DomHMM
--------------

DomHMM's main class is ``PropertyCalculation``. In a basic example, it is initialized as

.. code-block::

    model = domhmm.PropertyCalculation(universe_or_atomgroup=universe,
                                       membrane_select=membrane_select,
                                       heads=heads,
                                       sterol_heads=sterol_heads,
                                       sterol_tails=sterol_tails,
                                       tails=tails)

Then it can be run as

.. code-block::

    model.run(start=start_frame, stop=stop_frame, step=step)

``start``, ``stop`` and ``step`` are the standard arguments of MDAnalysis' ``AnalysisBase.run()``. ``stop`` is exclusive, i.e. ``model.run(start=0, stop=100)`` analyses frames 0 to 99.

Apart from the membrane composition (``membrane_select``, ``heads``, ``tails``, ``sterol_heads`` and ``sterol_tails``), no further input is required. The leaflets are assigned automatically, the selection for LeafletFinder is created from ``heads``, and the hierarchical clustering runs in parallel on all CPU cores. All of these defaults can be changed with the optional parameters below.


Main Parameters
----------------

Let's dive into each parameter's details.

* In initialization process, ``universe_or_atomgroup`` parameter stands for MDAnalysis universe. It contains your simulation's trajectory and topology file. It can be created as

.. code-block::

    path2xtc = "YOUR_XTC_FILE.xtc"
    path2tpr = "YOUR_TPR_FILE.tpr"
    universe = mda.Universe(path2tpr, path2xtc)

* ``membrane_select`` argument is for atom group selection of universe. It is useful for simulations that contain non-membrane residues/molecules inside. If the universe contains only membrane elements, the parameter can be left in the default option which is ``all``

.. code-block::

    # An example where simulation contains DPPC and DIPC lipids, and CHOL sterol
    membrane_select = "resname DPPC DIPC CHOL"

* ``leaflet_select`` argument is a selection option for lipids which can be a list of atom groups, a list of string queries, or automatic via LeafletFinder. The default is ``"auto"``, so it only needs to be given for a manual leaflet assignment. In the automatic option, the lipid head groups from the ``heads`` parameter are used for leaflet identification, which can be changed with the optional ``leaflet_kwargs`` parameter.

Throughout DomHMM, leaflet ``"0"`` (or ``0``) is the **upper (exoplasmic)** leaflet and leaflet ``"1"`` (or ``1``) is the **lower (cytoplasmic)** leaflet, i.e. leaflet ``0`` has the larger position along the z-axis. With ``leaflet_select="auto"``, the two groups found by LeafletFinder are sorted by their mean z-position (taking periodic boundary conditions into account), so the labels do not depend on the order of the lipids in the topology. This requires a planar bilayer with its normal along the z-axis. When providing the leaflets manually, give the upper leaflet first; DomHMM logs a warning if the first entry lies below the second one.

Manual leaflet selections must contain **only the head group atoms** defined in ``heads`` (one atom per lipid, without sterols). Sterols are always assigned automatically.

.. code-block::

    # List of atom groups (upper leaflet first, head group atoms only)
    upper_leaflet = universe.select_atoms("name PO4 and resid 1:252")
    lower_leaflet = universe.select_atoms("name PO4 and resid 361:612")
    leaflet_select = [upper_leaflet, lower_leaflet]
    # List of query strings (upper leaflet first, head group atoms only)
    leaflet_select = ["name PO4 and resid 1:252", "name PO4 and resid 361:612"]
    # Leave leaflet detection to DomHMM via LeafletFinder (default)
    leaflet_select = "auto"

.. note::
    The automatic assignment relies on MDAnalysis' ``LeafletFinder``, which requires exactly two separated, connected groups of head groups. It can fail or give wrong assignments for membranes with pores, strongly undulating membranes, lipids undergoing flip-flop, or an unsuitable ``cutoff`` in ``leaflet_kwargs``. DomHMM raises an error if LeafletFinder does not find exactly two groups, and logs a warning if head groups lie on the wrong side of the bilayer midplane. In such cases, adjust ``leaflet_kwargs`` or provide the leaflets manually. Curved systems such as vesicles are not supported by the automatic assignment.

* ``heads`` parameter requires lipids head groups. It must select **exactly one atom per lipid** (e.g., the phosphate bead ``PO4`` in Martini or the phosphorus atom ``P`` in CHARMM36), whose position represents the lipid in the area per lipid calculation.

.. code-block::

    heads = {"DPPC": "PO4", "DIPC": "PO4"}

* ``sterol_heads`` parameter requires sterol head groups. It must select **exactly one atom per sterol** (e.g., ``ROH`` in Martini or ``O3`` in CHARMM36).

.. code-block::

    # Martini Cholesterol example
    sterol_heads = {"CHOL": "ROH"}
    # Atomistic Cholesterol example
    sterol_heads = {"CHL1": "O3"}

* ``sterol_tails`` parameter requires sterol tail groups. It should be considered that each tail should be entered in the same order for each lipid.

.. code-block::

    # Martini Cholesterol example while ROH head as the first element and C1 start of the tail the second element
    sterol_tails = {"CHOL": ["ROH", "C1"]}
    # Atomistic Cholesterol example while O3 head as first element and C20 start of tail as second element
    sterol_tails = {"CHL1": ["O3", "C20"]}

* ``tails`` parameter requires lipids tail groups. It should be considered that each tail should be entered in the same order for each lipid.

.. code-block::

    # Example of tails in order of {"Lipid_1":[[Acyl_Chain_1],[Acyl_Chain_2]], "Lipid_2":[[Acyl_Chain_1],[Acyl_Chain_2]]}
    tails = {"DPPC": [["C1B", "C2B", "C3B", "C4B"], ["C1A", "C2A", "C3A", "C4A"]],
                 "DIPC": [["C1B", "D2B", "D3B", "C4B"], ["C1A", "D2A", "D3A", "C4A"]]}


* For run option, you can have ``start``, ``stop`` and ``step`` options. These options arrange which frame to start or stop. You can also set the model to be trained for each *X* frame by setting ``step=X``.

.. code-block::

    # An example where DomHMM model training starts from the 5th frame and ends in the 1000th frame while taking each 5th step. The first three frames will be the 5th, 10th, and 15th frames.
    model.run(start=5, stop=1000, step=5)

.. warning::
    If detailed post-analysis will be conducted on results such as usage of ``Getis_Ord`` results, the input order of lipids and sterols should be in same order as in simulation. If simulation lipids are in order of ``DPPC, DIPC, CHOL`` with respect to residue IDs, keys of ``heads``, ``tails``, ``sterol_heads``, and ``sterol_tails`` should be in the same order just like in this example.

.. note::

    Since DomHMM uses the Gaussian Mixture Model and Gaussian-based Hidden Markov Model, it is suggested to not use too short or too long simulations. Short simulations may not create sensible results and long ones would take too much time to train the model. In our examples, we used simulations that contains around 2000 frames, and the model run is finished around 25-30 minutes.

Optional Parameters
-------------------

* ``asymmetric_membrane``

It needs to be enabled if leaflets are not symmetric. With this option, models are fitted by separated data for each leaflet.

* ``do_clustering``

Whether to perform the hierarchical clustering or not (Default is True).

* ``parallel_clustering``

Parallelize the hierarchical clustering over all available CPU cores (Default is True). DomHMM uses `joblib <https://joblib.readthedocs.io>`_ for this, which also respects CPU limits set by containers or job schedulers. It works in scripts and Jupyter notebooks on all platforms, without an ``if __name__ == "__main__":`` guard. Set it to ``False`` to run the clustering in a single process.

* ``result_plot``

Plotting option for debugging. While enabled, DomHMM will save these plots at run directory: Hidden Markov model convergence, prediction results, Getis-Ord statistic results, and clustering results of three frames.

* ``verbose``

Verbose option. It shows which steps are done in the analysis (Default is True). Set it to ``False`` for a silent run.

* ``leaflet_kwargs`` parameter stands for MDAnalysis ``LeafletFinder`` function's arguments and used with ``leaflet_select="auto"`` option. It is used to determine each leaflet's lipids. ``leaflet_kwargs`` requires head groups of lipids but not sterols.

By default, it does not need to be given: DomHMM selects the head group atoms defined in ``heads`` and uses periodic boundary conditions together with LeafletFinder's default cutoff (15 Å). For ``heads = {"DPPC": "PO4", "DIPC": "PO4"}``, this is equivalent to

.. code-block::

    leaflet_kwargs={"select": "(name PO4 and resname DPPC) or (name PO4 and resname DIPC)", "pbc": True}

It is only required if LeafletFinder does not find exactly two leaflets with the default settings, e.g., to adjust the cutoff for a system with a different head group spacing.

.. code-block::

    # An example with a custom cutoff (in Å)
    leaflet_kwargs={"select": "name PO4", "pbc": True, "cutoff": 12.0}

* ``lipid_leaflet_rate``

Interval (in analysed frames) at which the leaflet assignment of all lipids and sterols is updated via LeafletFinder. It must be ``None`` or a positive integer. In the default option, it is ``None`` which means the lipid leaflet assignment is only done once, when ``PropertyCalculation`` is created. With ``lipid_leaflet_rate=10``, the assignment is updated every 10th analysed frame and kept in between. Analysed frames are counted after ``start`` and ``step`` of ``model.run()`` are applied.

If phospholipids may undergo flip-flop in your simulation, use ``lipid_leaflet_rate=1`` to follow them in every analysed frame. This has little cost: one LeafletFinder call took 5 ms for a Martini membrane with 720 lipids and 7 ms for an atomistic membrane with 1168 lipids (128k atoms). This adds 5 to 9 ms per frame. For the Martini membrane, this was about 1 % of the run time of the full analysis, which is dominated by the model training and the clustering.

For asymmetric membranes, additional limitations apply to the training and classification of phospholipids undergoing leaflet exchange (see :doc:`limitations`).

* ``sterol_leaflet_rate``

Interval (in analysed frames) at which the leaflet assignment of sterols is updated, based on the minimum distance of each sterol head group to the head groups of each leaflet. It must be a positive integer. In the default option, it is equal to 1 which means the sterol leaflet assignment is updated in every analysed frame to capture flip-flops. With ``sterol_leaflet_rate=5``, it is updated every 5th analysed frame and kept in between.

* ``gmm_kwargs``

Parameter option for Gaussian Mixture Model training. An example of this is

.. code-block::

    gmm_kwargs = {"tol": 1E-4, "init_params": 'random_from_data', "verbose": 0,
                      "max_iter": 10000, "n_init": 20,
                      "warm_start": False, "covariance_type": "full"}

* ``hmm_kwargs``

Parameter option for Gaussian-based Hidden Markov Model training. An example of this is

.. code-block::

    hmm_kwargs = {"verbose": False, "tol": 1E-4, "n_iter": 1000,
                      "algorithm": "viterbi", "covariance_type": "full",
                      "init_params": "st", "params": "stmc"}

* ``trained_hmms``

Parameter option for reusing past DomHMM HMM models. If there are several analyses that will be conducted with slightly different membrane simulations or with different parameter options, the first analysis HMM model can be reusable with this parameter.

.. code-block::

    model.run()
    with open(f'hmm_model_dump.pickle', 'wb') as file:
        pickle.dump(model.results["HMM"], file)
    ...
    with open(f'hmm_model_dump.pickle', 'rb') as file:
        reuse_hmm_model = pickle.load(file)
    model_2 = domhmm.PropertyCalculation( ... ,
                                         trained_hmms=reuse_hmm_models)

* ``n_init_hmm``

Number of repeats for HMM model training. HMM models can be trained multiple times to achieve better performance.

* ``seed``

Seed for the random number generator of the analysis. Several steps of DomHMM are stochastic: the initialization of the Gaussian Mixture Models (``n_init`` random starts), the initialization of the Hidden Markov Models (``n_init_hmm`` random starts), and the permutations that determine the significance thresholds of the Getis-Ord statistic. All of them are controlled by ``seed``, so two runs with the same seed, input and settings give the same models, order states, significance thresholds and domains. DomHMM does not use or change NumPy's global random number generator.

In default, it is ``None``. Then, a seed is drawn randomly, written to the log and stored in ``model.results["seed"]``, so every run can be repeated afterwards.

.. code-block::

    model = domhmm.PropertyCalculation( ... ,
                                       seed=42)
    model.run()

    # Without a user-defined seed, the drawn seed can be used to repeat the run
    model = domhmm.PropertyCalculation( ... )
    model.run()
    model_2 = domhmm.PropertyCalculation( ... ,
                                         seed=model.results["seed"])

Every Gaussian Mixture Model and every Hidden Markov Model receives its own ``random_state`` drawn from this seed. If ``random_state`` is set explicitly in ``gmm_kwargs`` or ``hmm_kwargs``, the given value is used instead. Note that a fixed integer ``random_state`` in ``hmm_kwargs`` gives all ``n_init_hmm`` repeats the same initial conditions.

.. note::

    Results are reproducible for the same versions of DomHMM and its dependencies. With multithreaded linear algebra libraries (BLAS/OpenMP), the last digits of the fitted model parameters (around a relative difference of :math:`10^{-10}`) can vary between runs, because the order of floating-point summations is not fixed. In our tests, this did not change predicted order states, significance thresholds or domains. Bit-identical model parameters can be obtained by restricting the libraries to one thread, e.g., with ``OMP_NUM_THREADS=1``.

* ``frac``

The fraction of box length in x and y outside the unit cell is considered for area per lipid calculation by Voronoi. It is an optimization process parameter that is set to 0.5 as the default.

* ``p_value``

Probability value that is used for z-score calculation. It is a determination percentage for domain identification with the Getis-Ord statistic. In default, it is set to 0.05 or %5.

* ``use_average_getis_ord``

    Reference used to center the local Getis–Ord statistic (G_i*).
    Order states are encoded as 0 (disordered) and 1 (ordered).

    * If True, use the fraction of ordered lipids in the current leaflet
      and frame. A positive score indicates that the weighted local
      fraction of ordered lipids exceeds the leaflet average.
    * If False, use a fixed reference of 0.5, as proposed by Trollmann
      & Böckmann (2024). A positive score indicates that ordered lipids
      account for more than half of the neighborhood weight, including
      the focal lipid.

    DomHMM uses the same reference for the observed and shuffled order
    states. Core-lipid assignment uses permutation-derived thresholds,
    so a positive score alone does not identify a core lipid. Compare
    both settings to assess how sensitive the identified domains are
    to the choice of reference.



* ``tmd_protein_list``

Transmembrane domain (TMD) protein list to include area per lipid calculation. TMD proteins take up space in the exoplasmic, cytoplasmic leaflets. Three backbone atoms of protein that are in close position to lipid head groups should be included in this parameter to increase the success of identification. Backbone atoms can be provided by MDAnalysis atom group or a string query for MDAnalysis selection.

.. code-block::

    # Selecting three backbone atoms that are touching the upper leaflet ("0")
    upBB = uni.select_atoms('name BB')[0:3]
    # Selecting three backbone atoms that are touching the lower leaflet ("1")
    loBB = uni.select_atoms('name BB')[-3:]
    # List can be expended with multiple dictionary objects as in more than one TMD protein scenario.
    tmd_protein_list = [{"0": upBB, "1": loBB}]
    model = domhmm.PropertyCalculation( ... ,
                                     tmd_protein_list=tmd_protein_list)

We encourage you to check :doc:`tips` section which may contain useful information for your progress.
