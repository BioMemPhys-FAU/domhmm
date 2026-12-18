Results and Post-Analysis
=========================

After ``model.run()``, the final results of DomHMM are collected in a :class:`~domhmm.DomHMMResult` with
``model.get_result()``. The result does not depend on the MDAnalysis universe or on the trajectory files: it can be
saved, moved to another machine, loaded and analysed there, e.g. with :class:`~domhmm.DomainAnalysis`.

.. code-block:: python

    model.run()
    result = model.get_result()
    result.save("domhmm_result.pkl.gz")    # compressed if the file name ends with .gz

    # Later, in another script or on another machine (no trajectory needed)
    import domhmm
    result = domhmm.DomHMMResult.load("domhmm_result.pkl.gz")

.. note::

    A pickled ``PropertyCalculation`` object contains the MDAnalysis universe, which reopens the topology and
    trajectory files from their original location when the object is loaded. Save the ``DomHMMResult`` instead.

The DomHMMResult
----------------

All lipid-resolved data are stored as arrays with one row per lipid and one column per analysed frame (a table indexed
by lipid and frame). Lipid ``i`` is the residue with residue ID ``result.resids[i]`` and frame ``t`` is the ``t``-th
analysed frame, i.e. the trajectory frame ``result.frames[t]`` at time ``result.times[t]`` (ps).

=========================  =======================================  ===========================================================
Attribute                  Shape                                    Content
=========================  =======================================  ===========================================================
``resids``, ``resnames``   ``(n_lipids,)``                          Residue IDs (sorted) and residue names
``frames``, ``times``      ``(n_frames,)``                          Trajectory frame numbers and simulation times (ps)
``box``                    ``(n_frames, 6)``                        Box dimensions
``leaflet``                ``(n_lipids, n_frames)``                 ``0`` upper, ``1`` lower leaflet, ``-1`` excluded (flat sterol)
``order_state``            ``(n_lipids, n_frames)``                 HMM state: ``1`` ordered, ``0`` disordered
``domain``                 ``(n_lipids, n_frames)``                 Ordered domain (per frame and leaflet, ``0`` = largest), ``-1`` outside of domains
``area_per_lipid``         ``(n_lipids, n_frames)``                 Area per lipid (Å²)
``scc``                    ``(n_lipids, n_frames, n_chains)``       S\ :sub:`CC` of each chain (sterols: chain 0), NaN for missing chains
``getis_ord``              ``(n_lipids, n_frames)``                 Getis-Ord statistic G*\ :sub:`i`
``self_influence``         ``(n_lipids, n_frames)``                 Self-influence w\ :sub:`ii`
``positions``              ``(n_lipids, n_frames, 3)``              Head group positions (Å)
``weights``                ``n_frames`` × ``[upper, lower]``        Sparse weight matrices w\ :sub:`ij` (rows: ``result.leaflet_members(t, leaflet)``)
``protein_positions``      ``(n_frames, n_proteins, 2, 3)``         Centers of the transmembrane domains (or ``None``)
``models``                 dict                                     Trained ``"GMM"`` and ``"HMM"`` models
=========================  =======================================  ===========================================================

Some examples:

.. code-block:: python

    import numpy as np

    # Fraction of DPPC lipids in ordered domains over time
    dppc = result.resnames == "DPPC"
    fraction = (result.domain[dppc] >= 0).mean(axis=0)

    # Residue IDs of the ordered domains of the upper leaflet in frame 10, largest first
    clusters = result.clusters(10, leaflet=0)

    # Mean area per lipid of ordered and disordered lipids (all frames)
    in_domain = result.in_domain
    apl_ordered = np.nanmean(result.area_per_lipid[in_domain])
    apl_disordered = np.nanmean(result.area_per_lipid[~in_domain & (result.leaflet >= 0)])

    # One long table (one row per lipid and frame) as a pandas DataFrame indexed by (frame, resid)
    df = result.to_dataframe()           # requires pandas; result.to_dict() returns plain numpy columns

    # Only the second half of the trajectory
    equilibrated = result.select_frames(slice(result.n_frames // 2, None))

The domains are also available in the format of ``model.results["Clustering"]`` via ``result.to_clustering_dict()``.

Domain Analysis
---------------

:class:`~domhmm.DomainAnalysis` calculates the lipid composition of the ordered domains, the interleaflet
registration of the ordered and disordered regions, and the average properties (area per lipid, order parameters,
thickness) of the ordered and disordered lipids, the size and number of the ordered domains, and creates the corresponding figures of the DomHMM publication. Lipids in an ordered domain
are L\ :sub:`o` lipids, all other lipids of a leaflet are L\ :sub:`d` lipids. Lipids excluded from the leaflets (flat
sterols) are not considered. Apart from the lipid thickness, no trajectory is needed.

.. code-block:: python

    analysis = domhmm.DomainAnalysis(result)     # or DomainAnalysis("domhmm_result.pkl.gz")

Composition
^^^^^^^^^^^

``composition()`` gives the composition of the L\ :sub:`o` and L\ :sub:`d` region of each leaflet in every frame,

.. math::

    p(\mathrm{Composition}) = \frac{\text{Number of ordered instances of a given lipid type}}
                                   {\text{Total number of ordered instances}},

and the same for the disordered instances. The fractions are arrays of shape ``(n_frames, 2)`` (upper, lower
leaflet), NaN in frames in which a region of a leaflet is empty.

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np

    composition = analysis.composition()
    composition["ordered"]["CHOL"]         # fraction of cholesterol among the L_o lipids, shape (n_frames, 2)
    composition["disordered"]["POPC"]      # fraction of POPC among the L_d lipids
    composition["counts"]["ordered"]       # number of L_o lipids, shape (n_frames, 2)

    # Distribution of the composition of the ordered domains (average of both leaflets in each frame)
    for resname, fraction in composition["ordered"].items():
        plt.hist(fraction.mean(axis=1), bins=np.linspace(0, 1, 101), density=True, histtype="step", label=resname)
    plt.xlabel("Composition")
    plt.ylabel("p(Composition)")
    plt.legend(title="$L_o$ Lipids")

Interleaflet Registration
^^^^^^^^^^^^^^^^^^^^^^^^^

``registration()`` quantifies how well the L\ :sub:`o` (and L\ :sub:`d`) regions of the two leaflets lie on top of
each other, with the method of the ``Registration`` analysis of `LiPyphilic`_. In every frame, the head group
positions of the L\ :sub:`o` lipids of each leaflet are wrapped into the box and binned into a two-dimensional
histogram (1 Å bins), which is smoothed with a periodic Gaussian of standard deviation ``sigma`` (in bins, default 10).
The registration is the Pearson correlation coefficient of the smoothed densities of the upper and lower leaflet:
1 for perfectly registered, 0 for independent and -1 for anti-registered regions. The same is done for the
L\ :sub:`d` lipids. The frames are distributed over ``n_jobs`` processes (``-1`` for all CPU cores).

.. code-block:: python

    registration = analysis.registration(sigma=10, n_jobs=-1)
    registration["ordered"]              # registration of the L_o regions in every frame, shape (n_frames,)
    registration["disordered"]           # registration of the L_d regions
    registration["density_ordered"]      # time-averaged densities of the L_o lipids, shape (2, n_bins, n_bins)
    registration["edges"]                # bin edges (Å)

    print(np.nanmean(registration["ordered"]), np.nanmean(registration["disordered"]))

    # Average density of the L_o lipids of the upper leaflet
    edges = registration["edges"]
    plt.imshow(registration["density_ordered"][0].T, origin="lower",
               extent=[edges[0], edges[-1], edges[0], edges[-1]])

As in LiPyphilic, the histograms cover a square from 0 to the box length in x (rounded up), here of the first frame of
the result. If the analysis did not start at the first frame of the trajectory, pass the box length of the first
trajectory frame with ``box_length`` to reproduce LiPyphilic's values. Use ``n_bins`` for other bin widths, and
``keep_frames=True`` to also get the densities of every frame (``registration["densities_ordered"]``, shape
``(n_frames, 2, n_bins, n_bins)``).

Lipid Thickness and Domain Properties
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``domain_properties()`` averages the area per lipid (``"APL"``, all lipids), the order parameter of each chain
(``"SCC1"``, ``"SCC2"``, phospholipids), the order parameter of the sterols (``"P2"``) and the lipid thickness
(``"d"``) over the L\ :sub:`o` and L\ :sub:`d` lipids of each leaflet in every frame (arrays of shape
``(n_frames, 2)``).

The thickness is the only property that needs the trajectory. ``calc_thickness(universe)`` uses the method of
LiPyphilic's ``ZThickness``: the extent in z (max - min) of the atoms of each tail of the DomHMM analysis, averaged over
the tails of a lipid, with a correction for lipids split across the periodic boundary in z. For sterols, all atoms
selected by ``sterol_selection`` (default ``"name C*"``) are used. Save the thickness to reuse it without the
trajectory.

.. code-block:: python

    import MDAnalysis as mda

    universe = mda.Universe("md.tpr", "md.xtc")          # same files as the DomHMM analysis
    thickness = analysis.calc_thickness(universe)         # (n_lipids, n_frames), also stored in analysis.thickness
    np.save("thickness.npy", thickness)

    # Later, without the trajectory
    analysis = domhmm.DomainAnalysis(result, thickness=np.load("thickness.npy"))
    properties = analysis.domain_properties()
    properties["ordered"]["APL"]          # mean area per lipid of the L_o lipids, shape (n_frames, 2)
    properties["disordered"]["d"]         # mean thickness of the L_d lipids

Without thickness, ``"d"`` is omitted; without sterols, ``"P2"`` is omitted.

Domain Size and Number
^^^^^^^^^^^^^^^^^^^^^^

``domain_statistics()`` counts the lipids (sterols included) of every ordered domain and the number of ordered domains
of each leaflet in every frame. The values are the same as counted from the clusters in ``model.results["Clustering"]``.

.. code-block:: python

    statistics = analysis.domain_statistics()
    statistics["sizes"][0]           # sizes of all domains of the upper leaflet in all frames (1D array)
    statistics["numbers"][:, 1]      # number of domains of the lower leaflet in every frame (0 without a domain)
    statistics["sizes"][0].mean(), statistics["numbers"][:, 0].mean()

Figures
^^^^^^^

The figures of the publication can be created directly. ``plot_composition()`` shows the distributions of
p(Composition) of the L\ :sub:`o` (a) and L\ :sub:`d` (b) lipids; ``plot_domain_properties()`` shows the
distributions of the average area per lipid, S\ :sub:`CC`, P\ :sub:`2` and thickness of the L\ :sub:`o` (black) and
L\ :sub:`d` (red) lipids (panels for missing properties are omitted). ``plot_registration()`` shows the
distributions of the registration of the L\ :sub:`o` and L\ :sub:`d` regions over all frames.
``plot_domain_sizes()`` and ``plot_domain_numbers()`` show the distributions of the domain sizes (bins of
``bin_width`` lipids, default 10) and of the number of domains per frame of the upper (left) and lower (right)
leaflet with common bins, and the mean as a dashed line. Frames without a domain count for the mean number of domains,
but the histogram starts at one domain. All plot functions return a matplotlib figure, which can be adjusted further.

.. code-block:: python

    analysis.plot_composition(filename="composition.pdf")
    analysis.plot_domain_properties(filename="domain_properties.pdf")

    # Registration: histograms of the Pearson coefficients of all frames
    registration = analysis.registration(sigma=10, n_jobs=-1)
    analysis.plot_registration(registration, filename="registration.pdf")

    # Domain sizes and numbers, with custom leaflet names in the titles
    statistics = analysis.domain_statistics()
    analysis.plot_domain_sizes(statistics, leaflet_names=("exoplasmic", "cytoplasmic"), filename="domain_sizes.pdf")
    analysis.plot_domain_numbers(statistics, leaflet_names=("exoplasmic", "cytoplasmic"),
                                 filename="domain_numbers.pdf")

    # Asymmetric membranes: one figure per leaflet (0 upper, 1 lower)
    for leaflet in (0, 1):
        analysis.plot_composition(leaflet=leaflet, filename=f"composition_{leaflet}.pdf")
        analysis.plot_domain_properties(leaflet=leaflet, filename=f"domain_properties_{leaflet}.pdf")

    # Selected lipid types and colors
    analysis.plot_composition(resnames=["PUPC", "POPC", "CHOL"],
                              colors={"PUPC": "tab:blue", "POPC": "tab:orange", "CHOL": "tab:green"})

By default, both leaflets are combined: the compositions of both leaflets are averaged in every frame, and the property
averages of both leaflets are shown together. Lipid types that never occur in a region are not shown.

.. _LiPyphilic: https://lipyphilic.readthedocs.io

Visualization
-------------

``write_pdb`` writes the structure of the first selected frame as PDB file with a per-lipid value in the B-factor (beta)
column, and optionally the coordinates of all selected frames to a separate trajectory file (any format supported by
MDAnalysis, e.g. ``.xtc``, ``.dcd`` or ``.trr``). ``write_values`` writes the values of all frames to a text file with
one row per frame and one column per lipid, which visualization scripts can use to color every frame.

Without a universe, one pseudo-atom per lipid is written at its head group position, with the leaflet as chain ID
(``U`` upper, ``L`` lower, ``X`` excluded). Atom ``i`` of the PDB file is lipid ``i`` (column ``i`` of the values file).
With the universe of the analysis, all selected atoms are written and every atom gets the value of its lipid in the PDB
file.

.. code-block:: python

    result.write_pdb("domains.pdb", trajectory="domains.xtc")   # structure + values of the first frame, coordinates
    result.write_values("domains_values.txt")                   # values of all frames (rows) and lipids (columns)

    # All atoms of selected lipids, every 10th analysed frame
    result.write_pdb("ordered.pdb", value="ordered", universe=universe, select="resname DPPC DIPC CHOL",
                     frames=slice(0, None, 10), trajectory="ordered.xtc")

=====================  ==========================================================================================
``value``              Value (B-factor)
=====================  ==========================================================================================
``"domain"``           Domain label + 1 in its frame and leaflet (1 = largest domain), 0 = not in a domain
``"ordered"``          1 in an ordered domain, 0 otherwise
``"order_state"``      HMM state (1 ordered, 0 disordered)
``"getis_ord"``        G*\ :sub:`i`
``"leaflet"``          0 upper, 1 lower leaflet
array                  Any ``(n_lipids, n_frames)`` array (integer labels: label + 1, 0 = no label)
=====================  ==========================================================================================

Lipids excluded from the leaflets (flat sterols) and atoms of other residues (with a universe) get -1. Domain labels
are assigned per frame and leaflet, so label 1 of two frames is not necessarily the same domain. Labels are best shown
with one color per label: a continuous color scale over many labels makes small labels look like 0 (not in a domain).

Loading the PDB and the trajectory colors all frames by the values of the first frame. To color every frame by its own
values, the values file can be loaded into the viewer (pseudo-atom files):

* **PyMOL** (``run domhmm_pymol.py``): the atoms are recolored whenever the displayed frame changes. You can replace domains.pdb and domains.xtc with a matching PDB/XTC pair containing whole lipids. The XTC must contain exactly the frames analyzed by DomHMM, in the same order, so the domain assignments match the displayed frames.

  .. code-block:: python

    from pymol import cmd
    
    with open("domains_values.txt") as f:
        lines = f.read().splitlines()
    
    # The header gives the residue ID of each label column.
    resids = next(line.split()[2:] for line in lines if line.startswith("# resids:"))
    labels = [list(map(int, line.split()))
              for line in lines if line.strip() and not line.startswith("#")]
    
    cmd.set("retain_order", 1)  # Keep the PDB atom order for the XTC.
    cmd.load("domains.pdb", "membrane") 
    cmd.load_traj("domains.xtc", "membrane", state=1, image=0)
    if cmd.count_states("membrane") != len(labels):
        raise ValueError("The trajectory and label file have different frame counts.")
    
    lipids = "membrane and resi " + "+".join(resids)
    cmd.hide("everything", "membrane")
    cmd.show("sticks", f"({lipids}) and not hydro")
    palette = ["blue", "orange", "green", "magenta", "cyan", "yellow"]
    
    def color_domains(frame):
        row = labels[int(frame) - 1]  # PyMOL frames start at 1.
        cmd.color("grey70", lipids)   # Label 0: outside ordered domains.
        for label in sorted(set(row) - {0}):
            members = "+".join(r for r, value in zip(resids, row) if value == label)
            cmd.color(palette[(label - 1) % len(palette)], f"membrane and resi {members}")
    
    cmd.extend("color_domains", color_domains)
    cmd.mset(f"1 -{len(labels)}")
    for frame in range(1, len(labels) + 1):
        cmd.mdo(frame, f"color_domains {frame}")
    color_domains(1)

  Both leaflets can be compared next to each other in the same top view (e.g. for the registration of domains) by
  shifting a copy of the lower leaflet by one box length (``cmd.create("lower", "domains and chain L", 0, 0)``,
  ``cmd.translate([cmd.get_symmetry("domains")[0] + 20, 0, 0], "lower", state=0, camera=0)``).


* **VMD** (``vmd -e domhmm_values.tcl``): the values are copied into the time-dependent ``user`` field. Color with
  *Coloring Method → Trajectory → User → User*; *Update color every frame* (``mol colupdate``) must be ticked.

  .. code-block:: tcl

      proc domhmm_values {filename {molid top}} {
          set all [atomselect $molid all]
          set fh [open $filename r]
          set frame 0
          while {[gets $fh line] >= 0} {
              if {[string index $line 0] eq "#" || [string trim $line] eq ""} { continue }
              $all frame $frame
              $all set user $line
              incr frame
          }
          close $fh
          $all delete
      }

      mol new domains.pdb waitfor all
      animate delete all                     ;# keep the structure, the frames come from the trajectory
      mol addfile domains.xtc waitfor all
      domhmm_values domains_values.txt
      mol modstyle 0 top VDW 1.5 12
      mol modcolor 0 top User
      mol colupdate 0 top 1
      mol scaleminmax top 0 0.0 1.0          ;# adjust to the range of the values

Intermediate Results
--------------------

The intermediate data of the analysis are available in ``model.results`` (while the universe is available), for example
the trained models (``model.results["GMM"]``, ``model.results["HMM"]``) and the training data per lipid type,
``model.results["train_data_per_type"]``. For each lipid type it contains three entries: the residue IDs, the training
data ``[area per lipid, S_CC chain 1, S_CC chain 2]`` of every lipid and frame, and the leaflet assignment of every lipid
and frame. The same data are contained in the ``DomHMMResult`` in a more convenient form.
