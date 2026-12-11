domhmm
==============================
[//]: # (Badges)

| **Latest release** | [![Last release tag](https://img.shields.io/github/release-pre/BioMemPhys-FAU/domhmm.svg)](https://github.com/BioMemPhys-FAU/domhmm/releases) ![GitHub commits since latest release (by date) for a branch](https://img.shields.io/github/commits-since/BioMemPhys-FAU/domhmm/latest)  [![Documentation Status](https://readthedocs.org/projects/domhmm/badge/?version=latest)](https://domhmm.readthedocs.io/en/latest/?badge=latest)|
| :------ | :------- |
| **Status** | [![GH Actions Status](https://github.com/BioMemPhys-FAU/domhmm/actions/workflows/gh-ci.yaml/badge.svg)](https://github.com/BioMemPhys-FAU/domhmm/actions?query=branch%3Amain+workflow%3Agh-ci) [![codecov](https://codecov.io/gh/BioMemPhys-FAU/domhmm/branch/main/graph/badge.svg)](https://codecov.io/gh/BioMemPhys-FAU/domhmm/branch/main) [![linting: pylint](https://img.shields.io/badge/linting-pylint-yellowgreen)](https://github.com/pylint-dev/pylint) |
| **Community** | [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)  [![Powered by MDAnalysis](https://img.shields.io/badge/powered%20by-MDAnalysis-orange.svg?logoWidth=16&logo=data:image/x-icon;base64,AAABAAEAEBAAAAEAIAAoBAAAFgAAACgAAAAQAAAAIAAAAAEAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJD+XwCY/fEAkf3uAJf97wGT/a+HfHaoiIWE7n9/f+6Hh4fvgICAjwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACT/yYAlP//AJ///wCg//8JjvOchXly1oaGhv+Ghob/j4+P/39/f3IAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJH8aQCY/8wAkv2kfY+elJ6al/yVlZX7iIiI8H9/f7h/f38UAAAAAAAAAAAAAAAAAAAAAAAAAAB/f38egYF/noqAebF8gYaagnx3oFpUUtZpaWr/WFhY8zo6OmT///8BAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgICAn46Ojv+Hh4b/jouJ/4iGhfcAAADnAAAA/wAAAP8AAADIAAAAAwCj/zIAnf2VAJD/PAAAAAAAAAAAAAAAAICAgNGHh4f/gICA/4SEhP+Xl5f/AwMD/wAAAP8AAAD/AAAA/wAAAB8Aov9/ALr//wCS/Z0AAAAAAAAAAAAAAACBgYGOjo6O/4mJif+Pj4//iYmJ/wAAAOAAAAD+AAAA/wAAAP8AAABhAP7+FgCi/38Axf4fAAAAAAAAAAAAAAAAiIiID4GBgYKCgoKogoB+fYSEgZhgYGDZXl5e/m9vb/9ISEjpEBAQxw8AAFQAAAAAAAAANQAAADcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAjo6Mb5iYmP+cnJz/jY2N95CQkO4pKSn/AAAA7gAAAP0AAAD7AAAAhgAAAAEAAAAAAAAAAACL/gsAkv2uAJX/QQAAAAB9fX3egoKC/4CAgP+NjY3/c3Nz+wAAAP8AAAD/AAAA/wAAAPUAAAAcAAAAAAAAAAAAnP4NAJL9rgCR/0YAAAAAfX19w4ODg/98fHz/i4uL/4qKivwAAAD/AAAA/wAAAP8AAAD1AAAAGwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALGxsVyqqqr/mpqa/6mpqf9KSUn/AAAA5QAAAPkAAAD5AAAAhQAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADkUFBSuZ2dn/3V1df8uLi7bAAAATgBGfyQAAAA2AAAAMwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB0AAADoAAAA/wAAAP8AAAD/AAAAWgC3/2AAnv3eAJ/+dgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9AAAA/wAAAP8AAAD/AAAA/wAKDzEAnP3WAKn//wCS/OgAf/8MAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIQAAANwAAADtAAAA7QAAAMAAABUMAJn9gwCe/e0Aj/2LAP//AQAAAAAAAAAA)](https://www.mdanalysis.org)|

The study of lateral nano- and microdomains in biological lipid membranes is an important area in membrane biophysics.
Molecular Dynamics (MD) simulations are used to investigate these lateral heterogeneities in lipid bilayers, offering complementary insights to experimental studies by shedding light on the underlying dynamics.
However, the identification of Lo or Ld domains from coarse-grained or atomistic MD simulations still poses a huge effort for researchers during the analysis.
**DomHMM** addresses this challenge by providing a reliable and straightforward workflow (see Trollmann & Böckmann, 2024 [1]) for domain identification in membrane simulations at different levels of resolution. This open-source package is built using the cookiecutter template for [MDAKits](https://www.mdanalysis.org/2022/08/24/mdakits-intro/).

[1] M. F. W. Trollmann, R. A. Böckmann, Characterization of domain formation in complex membranes. Methods Enzymol. 701, 1–46 (2024).

DomHMM is bound by a [Code of Conduct](https://github.com/BioMemPhys-FAU/domhmm/blob/main/CODE_OF_CONDUCT.md).

Features
--------------

With DomHMM you can:

- Calculate the area per lipid for each lipid in every leaflet.
- Compute the average S<sub>CC</sub> parameter for each acyl chain of every lipid.
- Identify lateral nano- and microdomains in your membrane simulations.
- Store the final results in a self-contained `DomHMMResult` object that can be saved, loaded and analysed without the trajectory.
- Analyse the ordered (L<sub>o</sub>) and disordered (L<sub>d</sub>) lipids with `DomainAnalysis`: lipid composition, interleaflet registration, lipid thickness and average domain properties, including the corresponding figures.
- Write the domains as a PDB/XTC file for visualization (e.g., in VMD).

Documentation
--------------

The documentation of DomHMM can be found [here](https://domhmm.readthedocs.io/en/latest/?badge=latest).

Installation
--------------

To build DomHMM from source,
we highly recommend using virtual environments.
If possible, we strongly recommend that you use
[Anaconda](https://docs.conda.io/en/latest/) as your package manager.
Below we provide instructions both for `conda`/`mamba` and
for `pip`.

#### Virtual environment

Ensure that you have [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) or [mamba](https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html) installed.

Create a virtual environment and activate it:

```
conda create --name domhmm
conda activate domhmm
```

Or,
```
mamba create --name domhmm
mamba activate domhmm
```

#### Installing with PyPI

DomHMM can be installed directly with pip

```
pip install domhmm
```

#### Installing with uv

DomHMM can also be installed with the [uv](https://docs.astral.sh/uv/) package manager. To add DomHMM to an existing uv project, run

```
uv add domhmm
```

To install DomHMM into a new virtual environment instead, run

```
uv venv
source .venv/bin/activate
uv pip install domhmm
```

The latest version from the repository can be installed with `uv pip install git+https://github.com/BioMemPhys-FAU/domhmm@main`. For development, clone the repository and run `uv sync --extra test --extra doc` to create an environment with the test and documentation dependencies, and `uv run pytest --pyargs domhmm` to run the tests.

#### Installing directly from the repository without cloning

If you want to install the latest version of DomHMM directly from the repository (either from the `main` branch or any other branch), you can use the following command:

```
python3 -m pip install git+https://github.com/BioMemPhys-FAU/domhmm@main
```

#### Installing directly from the repository with cloning

First clone repository:
```
git clone https://github.com/BioMemPhys-FAU/domhmm
cd domhmm
```

Install the development and documentation dependencies (with conda or with mamba):

```
conda env update --name domhmm --file devtools/conda-envs/test_env.yaml
conda env update --name domhmm --file docs/requirements.yaml
```

Build this package from the source:

```
pip install -e .
```

When you are finished, you can exit the virtual environment with the following:

```
conda deactivate
```

#### With pip

To build the package from the source, run the following:

```
pip install -e .
```

If you want to create a development environment, install
the dependencies required for tests and docs with:

```
pip install -e ".[test,doc]"
```

Our test suite requires the installation of `pytest`. To install this package via `conda` or `mamba` run:

```
conda install pytest
```

Or,
```
mamba install pytest
```

To run the test, first clone the repository
```
git clone https://github.com/BioMemPhys-FAU/domhmm
```

Change into the directory and run `pytest`,

```
cd domhmm
pytest --pyargs domhmm
```

Usage
--------------

### Input requirements

DomHMM assumes that the membrane is a **planar bilayer whose normal is parallel to the z-axis** of the simulation box. Leaflets are assigned by their position along z (leaflet `0` is the upper leaflet, leaflet `1` the lower one), the S<sub>CC</sub> order parameters are calculated with respect to the z-axis, and the area per lipid is obtained from a Voronoi tessellation in the xy-plane. Curved membranes such as vesicles or buckled bilayers are not supported.

Before running DomHMM, we recommend making all molecules whole and centering the membrane in the box. With GROMACS, this can be done with

```
gmx trjconv -f traj_comp.xtc -s topol.tpr -n membrane.ndx -o traj_centered.xtc -pbc mol -center
```

- `membrane.ndx` is an index file containing a group with all membrane molecules (e.g., created with `gmx make_ndx`).
- When prompted, select the membrane group for centering and `System` for the output, so that the number of atoms in the output trajectory matches `topol.tpr`.
- `-pbc mol` makes all molecules whole and `-center` places the center of the membrane in the center of the box.
- Use `traj_centered.xtc` together with `topol.tpr` to create the MDAnalysis universe.

### Assumptions and limitations

Violating the following assumptions does not always produce an error message, but can silently lead to wrong results. See the [Assumptions and Limitations](https://domhmm.readthedocs.io/en/latest/limitations.html) page of the documentation for details.

- **Planar bilayer** with its normal parallel to the z-axis and exactly two leaflets. Curved, buckled or strongly undulating membranes and vesicles are not supported.
- **Rectangular simulation box.** Triclinic boxes are not supported by the area per lipid calculation.
- **One head group atom per lipid.** `heads` and `sterol_heads` must select exactly one atom per residue (e.g., `PO4` in Martini, `P` in CHARMM36).
- **Manual leaflet selections** (`leaflet_select` as a list) must contain only these head group atoms (no sterols, no other lipid atoms), with the upper leaflet first.
- **Automatic leaflet assignment** relies on MDAnalysis' `LeafletFinder` and requires two separated, connected leaflets. It can fail for membranes with pores, lipids undergoing flip-flop, or an unsuitable `cutoff` in `leaflet_kwargs`. Leaflet `0` is always the upper leaflet.
- **Leaflet update intervals.** `lipid_leaflet_rate` (default `None`, i.e. assigned once) and `sterol_leaflet_rate` (default `1`, i.e. every analysed frame) must be positive integers. If phospholipids may flip-flop, use `lipid_leaflet_rate=1`; it adds only a few milliseconds per frame.
- **Transmembrane proteins** are represented by the center of a compact group of atoms per leaflet (`tmd_protein_list`); they occupy one Voronoi cell, like a lipid, and are not classified. This has only been tested for single-pass helices; for larger proteins, the area per lipid of the neighbouring lipids is overestimated.

### Example Script
You can use the DomHMM library like in this example script
```
import MDAnalysis as mda
import domhmm

if __name__ == "__main__":
    path2xtc = "CHANGE_IT_TO_YOUR_XTC_FILE.xtc"
    path2tpr = "CHANGE_IT_TO_YOUR_TPR_FILE.tpr"
    uni = mda.Universe(path2tpr, path2xtc)
    membrane_select = "resname DPPC DIPC CHOL"
    heads = {"DPPC": "PO4", "DIPC": "PO4"}
    tails = {"DPPC": [["C1B", "C2B", "C3B", "C4B"], ["C1A", "C2A", "C3A", "C4A"]],
             "DIPC": [["C1B", "D2B", "D3B", "C4B"], ["C1A", "D2A", "D3A", "C4A"]]}
    sterol_heads = {"CHOL": "ROH"}
    sterol_tails = {"CHOL": ["ROH", "C1"]}
    model = domhmm.PropertyCalculation(universe_or_atomgroup=uni,
                                       membrane_select=membrane_select,
                                       heads=heads,
                                       sterol_heads=sterol_heads,
                                       sterol_tails=sterol_tails,
                                       tails=tails,
                                       result_plots=True,
                                       seed=42)
    model.run()
```
- In this example, there are two lipids and one sterol. Besides the membrane composition, no further input is needed: the leaflets are assigned automatically with MDAnalysis' `LeafletFinder` (`leaflet_select="auto"` is the default), using the head groups from `heads`. Use `leaflet_select` to provide the leaflets manually and `leaflet_kwargs` to change the LeafletFinder settings (e.g., its `cutoff`)
- The hierarchical clustering runs in parallel on all available CPU cores by default (`parallel_clustering=True`). Set `parallel_clustering=False` to run it in a single process
- Be aware the order of the tails should be the same such as `{"Lipid_1":[[Acyl_Chain_1],[Acyl_Chain_2]], "Lipid_2":[[Acyl_Chain_1],[Acyl_Chain_2]]}`
- Be aware that for sterol tails configuration first element of the array represents the head part and the second element represents the tail part
- You can change the run configuration to decide start frame, end frame, and step size such as `model.run(start=0, stop=100, step=5)`
- `membrane_select` is used to select residues of membranes. There should be no other residues besides membrane ones
- `seed` makes the analysis reproducible. The model trainings and the significance test of the Getis-Ord statistic are stochastic, and runs with the same seed and settings give the same results. Without a seed, a random one is drawn and stored in `model.results["seed"]`, so the run can be repeated later
- Since `result_plots` option is set to enable, intermediate plots will be shown as in the below image. 
![Example Script Intermediate Plots](docs/images/Figure1_v1.png)

### Results and post-analysis

After `model.run()`, the final results are collected in a `DomHMMResult` object. All per-lipid quantities are arrays of shape `(n_lipids, n_frames)`: leaflet (`0` upper, `1` lower, `-1` excluded), order state (`1` ordered, `0` disordered), domain (`-1` outside ordered domains), area per lipid, S<sub>CC</sub> order parameters, Getis-Ord statistic and head group positions. The result does not depend on the trajectory, so it can be saved and analysed on another machine.

```
result = model.get_result()
result.save("domhmm_result.pkl.gz")
result = domhmm.DomHMMResult.load("domhmm_result.pkl.gz")

# Domains for visualization: structure with the domain labels, coordinates of all analysed frames
result.write_pdb("domains.pdb", trajectory="domains.xtc")
result.write_values("domains_values.txt")
```

`DomainAnalysis` performs the analyses of the ordered (L<sub>o</sub>) and disordered (L<sub>d</sub>) lipids and creates the corresponding figures:

```
analysis = domhmm.DomainAnalysis(result)

composition = analysis.composition()                       # p(Composition) of L_o and L_d lipids per frame and leaflet
registration = analysis.registration(sigma=10, n_jobs=-1)  # interleaflet registration of L_o and L_d regions per frame
thickness = analysis.calc_thickness(uni)                   # lipid thickness (the only step that needs the trajectory)
properties = analysis.domain_properties()                  # average APL, S_CC, sterol order and thickness of L_o and L_d

analysis.plot_composition(filename="composition.pdf")
analysis.plot_domain_properties(filename="domain_properties.pdf")
analysis.plot_registration(registration, filename="registration.pdf")
```

- Results are arrays of shape `(n_frames, 2)` with one column per leaflet, e.g. `composition["ordered"]["CHOL"][:, 0]` is the fraction of cholesterol among the ordered lipids of the upper leaflet in each frame
- The plots combine both leaflets by default. For asymmetric membranes, plot each leaflet with `leaflet=0` or `leaflet=1`
- The thickness can be saved with `numpy.save` and passed back later with `domhmm.DomainAnalysis(result, thickness=thickness)`, so that the trajectory is not needed again
- A pickled `PropertyCalculation` reopens the trajectory files from their original location; save the `DomHMMResult` instead
- See the [Post-Analysis](https://domhmm.readthedocs.io/en/latest/post-analysis.html) page of the documentation for details

### Copyright

The DomHMM source code is hosted at https://github.com/BioMemPhys-FAU/domhmm
and is available under the GNU General Public License, version 3 or (at your option) any later version (see the file [LICENSE](https://github.com/BioMemPhys-FAU/domhmm/blob/main/LICENSE)).

Copyright (c) 2023, Marius FW Trollmann


#### Acknowledgements
 
Project based on the 
[MDAnalysis Cookiecutter](https://github.com/MDAnalysis/cookiecutter-mda) version 0.1.
Please cite [MDAnalysis](https://github.com/MDAnalysis/mdanalysis#citation) when using DomHMM in published work.