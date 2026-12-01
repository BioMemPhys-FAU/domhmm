What Is DomHMM
=========================================================

DomHMM is a Python project written on top of the `MDAnalysis`_ library and shared as an `MDAKit`_.

It is used for automatically determining ordered or disordered lipid domains in bilayer membrane molecular simulations by using the Gaussian-based Hidden Markov Model, Getis-Ord autocorrelation statistics, and hierarchical clustering.

DomHMM assumes a planar lipid bilayer whose normal is parallel to the z-axis of the simulation box. See :ref:`preparing-your-simulation` for how to prepare your trajectory.

DomHMM is an open-source library. Please refer to any bugs, suggestions, and questions via the `issues`_ page of the repository.



.. _issues: https://github.com/BioMemPhys-FAU/domhmm/issues
.. _MDAnalysis: https://www.mdanalysis.org/
.. _MDAKit: https://mdakits.mdanalysis.org/domhmm.html#domhmm