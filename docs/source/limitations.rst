Assumptions and Limitations
===========================

DomHMM makes several assumptions about the simulated system and the input parameters. Violating them does not
always produce an error message, but can silently lead to wrong results. Please check that your system fulfils all of
them before running an analysis.

Membrane geometry
-----------------

* **Planar bilayer with its normal parallel to the z-axis.** Leaflets are assigned by their position along z, the
  :math:`S_{CC}` order parameters are calculated with respect to the z-axis, and the area per lipid is obtained from a
  Voronoi tessellation in the xy-plane. Curved, buckled or strongly undulating membranes and vesicles are not supported.
* **Exactly two leaflets.** Multilamellar systems or several separate bilayers in one simulation box are not supported.

Simulation box
--------------

* **Rectangular box.** All box angles must be 90°. The area per lipid calculation builds the periodic
  images in the xy-plane from the box lengths only, so triclinic boxes (e.g., hexagonal boxes) give wrong areas per
  lipid, and therefore wrong neighbour weights, Getis-Ord statistics and clusters.
* **Periodic boundary conditions.** Molecules may be broken across the box edges: the :math:`S_{CC}` order
  parameters, the leaflet assignment and the center of transmembrane proteins use the minimum image convention.
  We still recommend making molecules whole and centering the membrane before the analysis (see
  :ref:`preparing-your-simulation`).

Input selections
----------------

* **One head group atom per lipid.** ``heads`` and ``sterol_heads`` must select exactly one atom per residue
  (e.g., ``"PO4"`` in Martini or ``"P"`` in CHARMM36). The position of this atom is used as the lipid's position in the
  Voronoi tessellation. Selecting several atoms per lipid (e.g., ``"PO4 NC3"``) treats every atom as a separate lipid
  and gives wrong areas per lipid.
* **Manual leaflet selections contain only head group atoms.** If ``leaflet_select`` is given as a list, each entry must
  contain only the head group atoms defined in ``heads`` (one atom per lipid, no sterols, no other atoms of the lipids).
  Giving whole lipids gives wrong areas per lipid. The upper leaflet must be given first.
* **Only membrane molecules in membrane_select.** ``membrane_select`` must select lipids and sterols only. Proteins are
  included via ``tmd_protein_list``.
* **Tail atoms.** The atoms of each chain in ``tails`` and ``sterol_tails`` are used in the order in which they appear
  in the topology (not in the order in which they are listed), and :math:`S_{CC}` is calculated from consecutive atoms.
  Consecutive selected atoms must therefore be neighbours along the chain, which holds for standard Martini and
  CHARMM topologies. All lipid types must list their chains in the same order (e.g., sn-1 chain first), because the
  chains are compared by their position in the list.

Leaflet assignment
------------------

* **Leaflet labels.** Leaflet ``0`` is always the upper leaflet (larger z) and leaflet ``1`` the lower leaflet. With
  ``leaflet_select="auto"``, this does not depend on the order of the lipids in the topology.
* **Automatic assignment relies on MDAnalysis' LeafletFinder.** It requires exactly two separated, connected groups of
  head group atoms. It can fail or give wrong assignments for membranes with pores, lipids undergoing flip-flop, strong
  undulations, or an unsuitable ``cutoff`` in ``leaflet_kwargs``. DomHMM raises an error if LeafletFinder does not find
  exactly two groups and logs a warning if head groups lie on the wrong side of the bilayer midplane. In such cases,
  adjust ``leaflet_kwargs`` or provide the leaflets manually.
* **Update intervals.** By default (``lipid_leaflet_rate=None``), non-sterol lipids are assigned to leaflets when
  ``PropertyCalculation`` is created, using the current trajectory frame for automatic assignment.
  These assignments remain fixed throughout the analysis, even if a lipid flips to the other leaflet.

  To track leaflet changes, set ``lipid_leaflet_rate`` to a positive integer. LeafletFinder runs
  at the first analysed frame and then at the specified interval, measured in analysed frames.
  For example, ``lipid_leaflet_rate=1`` updates the assignments at every analysed frame. This
  added only a few milliseconds per frame in our benchmark systems. If ``leaflet_select`` is
  specified manually, the first automatic update replaces those selections. To retain manual
  assignments throughout the analysis, leave ``lipid_leaflet_rate=None``.

  Sterol assignments are updated every ``sterol_leaflet_rate`` analysed frames (default ``1``)
  and whenever a full leaflet reassignment is triggered by ``lipid_leaflet_rate``. Between
  updates, sterols retain their most recent assignment.
* **Sterols lying flat in the membrane.** Sterols with :math:`S_{CC} < -0.25` are considered to lie flat between the
  leaflets. In such frames they are excluded from the area per lipid calculation, their properties are set to ``NaN``,
  and their leaflet assignment is set to ``-1``.
* **Phospholipid flip-flop in asymmetric membranes.**
  In asymmetric analysis mode, non-sterol lipids contribute
  their complete trajectories to the training of the
  leaflet-specific GMM and GHMM if they reside in the
  corresponding leaflet for at least 80% of the analyzed
  frames. Lipids that do not meet this criterion are
  excluded from model training, and a warning is issued.
  Their order states can still be predicted using the
  model of the leaflet in which they spend most of the
  analyzed trajectory. In the case of equal residence
  times, the upper-leaflet model is used.

  Consequently, updating the leaflet assignment in every
  frame (``lipid_leaflet_rate=1``) tracks changes in
  leaflet membership but does not switch the GHMM used
  to classify an individual non-sterol lipid. Frequent
  phospholipid flip-flop may therefore complicate the
  interpretation of leaflet-specific classifications.

Transmembrane proteins
----------------------

* Each transmembrane domain is represented by one point per leaflet: the geometric center of the atoms given in
  ``tmd_protein_list`` (e.g., three backbone atoms at the height of the lipid head groups). This point only occupies
  area in the Voronoi tessellation; the protein is not classified as ordered or disordered.
* The selected atoms should be close to each other. The center of a selection that spans more than half of the box
  is not well-defined under periodic boundary conditions.
* **Protein size.** The single point gets one Voronoi cell, like a lipid, irrespective of the actual cross-section of
  the protein. The area the protein occupies beyond this cell is assigned to the neighbouring lipids, which can
  overestimate their area per lipid and bias them towards the disordered state. This approximation has only been
  tested for single-pass transmembrane helices, whose cross-section is comparable to that of a lipid. It becomes
  increasingly inaccurate for larger proteins (multi-pass helical bundles, β-barrels, protein complexes), for which the
  area per lipid of the neighbouring lipids, and therefore their classification, should be interpreted with care.
  Unlike FATSLiM, DomHMM does not include the protein atoms within the lipid Voronoi cells in the tessellation.
