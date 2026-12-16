# DomHMM benchmark: DPPC packing and tail order switch together

A synthetic 128-lipid bilayer (64 DPPC per leaflet, chains A and B), with
1,000 frames. It has the same headgroup positions, periodic boxes, switch
schedule, and ground-truth labels as the earlier packing-only fixture.
All 492 dense frames have identical coordinates to that fixture. Only the
internal coordinate template changes in the 508 loose frames.

| Ground-truth state | Mean APL (Å²) | Conformation | Mean S_CC, tail A | Mean S_CC, tail B |
|---|---:|---|---:|---:|
| 1 (ordered) | 50.00 | DPPC reference geometry | 0.847 | 0.777 |
| 0 (disordered) | 64.00 | DIPC reference geometry | 0.518 | −0.096 |

Each lipid uses a fixed **DPPC** topology across all frames: residue and
atom names, residue IDs, chain labels, and bonds do not change. In the
loose state, DIPC reference coordinates are mapped onto the DPPC atoms
bead-for-bead, with DIPC D2/D3 mapped to DPPC C2/C3 on both tails and PO4
anchored to the original grid site. Neither conformation is rescaled.
The DIPC geometries are taken from the first DIPC in each leaflet of
the earlier synthetic circle fixture; they are not newly simulated.

## Files

- `trajectory/dppc_packing_tail_switch_p005.pdb`: frame-0 topology.
- `trajectory/dppc_packing_tail_switch_p005.xtc`: trajectory with per-frame boxes.
- `trajectory/dppc_packing_tail_switch_p005_loose_snapshot.pdb`: frame 3,
  the first disordered frame, for a quick visual comparison.
- `trajectory/dppc_packing_tail_switch_p005_truth.npz`: true labels and IDs.
- `validation/geometry_summary.json`, `switch_schedule.tsv` and
  `voronoi_apl.npz`: readback checks, schedule, per-lipid APL and S_CC.
  The last file stores `scc` in tail A, tail B order, not DomHMM's input
  feature order (APL, tail B, tail A).
- `validation/held_out_hmm.json` and `held_out_hmm.npz`: HMM readback.
- `reference/` and `scripts/`: source conformations and reproducible build
  and validation scripts.

```python
import MDAnalysis as mda
import numpy as np

stem = "trajectory/dppc_packing_tail_switch_p005"
u = mda.Universe(stem + ".pdb", stem + ".xtc")
leaflet_select = ["chainID A and name PO4", "chainID B and name PO4"]
heads = {"DPPC": "PO4"}
tails = {"DPPC": [["C1B", "C2B", "C3B", "C4B"],
                  ["C1A", "C2A", "C3A", "C4A"]]}

with np.load(stem + "_truth.npz", allow_pickle=False) as t:
    resids = t["resid"]
    ordered = t["ordered"]  # (128, 1000), rows follow resids
    state = t["state"]      # (1000,), 1=ordered, 0=disordered
    train_stop = int(t["train_stop"])
```

With DomHMM, MDAnalysis, NumPy, SciPy, scikit-learn and hmmlearn available,
regenerate or validate from the extracted archive root:

```bash
python scripts/build_packing_tail_switch.py reference/dppc_templates.pdb reference/dipc_templates.pdb ../rebuilt
python scripts/validate_packing_tail_switch.py . --report-dir validation_recomputed
```

## Validation and scope

The whole membrane toggles with probability 0.05 per frame. This seed gave
45 switches. The 10 ps frame spacing is metadata, not a physical rate.
There is just one independent switch sequence (shared by all lipids), and
no lateral interface. Use for feature extraction and state recovery,
not for Getis–Ord, spatial clustering, MD initialization, or physical kinetics.

DomHMM recovered 99.75% of held-out labels (trained on frames 0–599,
decoded frames 600–999). The sole missed time point was frame 600:
all training sequences started ordered, whereas the held-out block starts
disordered. Decoding with the fitted transition matrix's stationary start
distribution, without refitting, recovered 100%. The framewise GMM also
recovered 100%, so this fixture verifies recovery, not a temporal
advantage over GMM.
