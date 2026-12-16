# Circular DomHMM benchmarks: 25, 50, 60, and 75 mol% DPPC

Each case includes a PDB, a matching 100-frame XTC with 10 ps between
frames, and a ground-truth NPZ in the archive's `trajectory/` directory.
The 75 mol% case is distributed in a separate archive. The NPZ files
record residue IDs, order labels, leaflet indices, periodic translations,
circle geometry, and per-residue jitter.

| DPPC (mol%) | DPPC per leaflet | DIPC per leaflet | Total per leaflet |
|------------:|-----------------:|-----------------:|------------------:|
|          25 |              144 |              432 |               576 |
|          50 |              288 |              288 |               576 |
|          60 |              360 |              240 |               600 |
|          75 |              432 |              144 |               576 |

The 60 mol% case uses 600 lipids per leaflet to achieve the exact
composition. Chains A and B identify the two leaflets in all four cases:

    leaflet_select = ["chainID A and name PO4", "chainID B and name PO4"]

DPPC and DIPC received fixed lateral offsets sampled uniformly within
±0.10 Å along each axis (geometry seed 0). The offsets were limited near
the interface so that lipids stayed on their assigned side of the
circular boundary. Each offset was applied to the entire lipid and
reused across all frames, preserving its internal conformation.

The circular patches in the two leaflets remain laterally registered
and translate together under periodic boundary conditions. In each
trajectory, the mean Voronoi areas per lipid round to 50.00 Å² for
DPPC and 64.00 Å² for DIPC.
