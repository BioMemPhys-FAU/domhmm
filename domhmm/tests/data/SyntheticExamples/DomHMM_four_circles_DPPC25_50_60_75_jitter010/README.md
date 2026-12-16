# DomHMM benchmark: four circular DPPC domains per leaflet

Four synthetic DPPC/DIPC bilayers, each with **100 frames at 10 ps intervals**.
Each PDB, its matching XTC, and a ground-truth NPZ are in `trajectory/`.
These are constructed coordinates for testing and visualization, not
equilibrated MD starting structures.

| DPPC (mol%) | DPPC per leaflet | DIPC per leaflet | DPPC per patch | Approx. radius (Å) |
|------------:|-----------------:|-----------------:|---------------:|-------------------:|
|          25 |              144 |              432 |             36 |               23.3 |
|          50 |              288 |              288 |             72 |               33.4 |
|          60 |              360 |              240 |             90 |               36.8 |
|          75 |              432 |              144 |            108 |               41.4 |

DPPC and DIPC retain the fixed lipid conformations used in the one-patch
benchmark. Each PO4 position received fixed lateral jitter sampled within
±0.10 Å along each axis (geometry seed 0), capped at the domain boundary
and applied rigidly to all beads of the lipid. The four circle centers are
staggered so that a DIPC corridor remains even at 75 mol% DPPC. The 75 mol%
grid phase was adjusted to avoid a single isolated boundary lipid. No
DomHMM thresholds, weights, or label conventions were changed.

Both leaflets are registered and their pattern translates rigidly under
periodic boundary conditions. Mean Voronoi areas per leaflet and species
round to **50.00 Å² for DPPC** and **64.00 Å² for DIPC** in every frame.
Composition, box sizes, and numerical checks are in `geometry.json`.

