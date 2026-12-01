Installation
=============
DomHMM can be installed with ``pip`` or with the `uv`_ package manager. It requires Python 3.10 or newer.


Environment Creation
---------------------
If you don't have any Python environment, you can create a conda environment by

.. code-block:: console

    conda create --name domhmm
    conda activate domhmm

or a venv environment by

.. code-block:: console

    python3 -m venv venv
    source venv/bin/activate

.. tip::

    ``conda create`` command creates a conda environment named *domhmm* and ``conda activate`` command starts environment in your terminal. Whenever you close your terminal, you need to use activate command again to restart environment.


Installation with PyPI
-----------------------

For installation, you can directly use pip in project directory.

.. code-block:: console

   pip install domhmm


Installation with uv
--------------------

`uv`_ is a fast Python package and project manager. To add DomHMM to an existing uv project, run

.. code-block:: console

    uv add domhmm

To install DomHMM into a new virtual environment instead, run

.. code-block:: console

    uv venv
    source .venv/bin/activate
    uv pip install domhmm

The latest development version can be installed directly from the repository with

.. code-block:: console

    uv pip install git+https://github.com/BioMemPhys-FAU/domhmm@main


Installation for Development
------------------------------

This type of installation can be use when source code will be change for special usage or contribution will be done to DomHMM.

Clone DomHMM's repository and change directory to project directory

.. code-block::

    git clone https://github.com/BioMemPhys-FAU/domhmm
    cd domhmm

Install dependencies and DomHMM's current version via pip command

.. code-block:: console

   pip install -e .

To also install the dependencies for running the tests and building the documentation, use

.. code-block:: console

   pip install -e ".[test,doc]"

With uv, the development environment (including the test and documentation dependencies) is created and the tests are run with

.. code-block:: console

   uv sync --extra test --extra doc
   uv run pytest --pyargs domhmm


Check out the :doc:`how-to-run` section as next step.

.. _uv: https://docs.astral.sh/uv/
