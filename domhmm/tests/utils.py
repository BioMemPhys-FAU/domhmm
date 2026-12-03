"""
Shared helpers for the DomHMM test suite: test system files, universe creation and default inputs.
"""
import os

import MDAnalysis as mda

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TPR_FILE = os.path.join(DATA_DIR, "mem.tpr")
XTC_FILE = os.path.join(DATA_DIR, "md_center_mol_last2mus.xtc")
# Fixed seed for all tests, so that every test run trains the same models and finds the same domains
TEST_SEED = 2024


def make_universe(*transformations):
    """
    Fresh MDA universe of the coarse-grained test membrane, optionally with on-the-fly transformations
    """
    uni = mda.Universe(TPR_FILE, XTC_FILE)
    if transformations:
        uni.trajectory.add_transformations(*transformations)
    return uni


def default_inputs():
    """
    General inputs shared by LeafletAnalysisBase and PropertyCalculation tests.
    A new dictionary is returned on every call, so tests can modify it freely.
    """
    return {"seed": TEST_SEED,
            "membrane_select": "resname DPPC DIPC CHOL",
            "heads": {"DPPC": "PO4",
                      "DIPC": "PO4"},
            "tails": {"DPPC": [["C1B", "C2B", "C3B", "C4B"], ["C1A", "C2A", "C3A", "C4A"]],
                      "DIPC": [["C1B", "D2B", "D3B", "C4B"], ["C1A", "D2A", "D3A", "C4A"]]},
            "sterol_heads": {"CHOL": "ROH"},
            "sterol_tails": {"CHOL": ["ROH", "C1"]}}

def mirror_z(ts):
    ts.positions[:, 2] = ts.dimensions[2] - ts.positions[:, 2]
    return ts

def shift_z(dz):
    def transform(ts):
        ts.positions[:, 2] = (ts.positions[:, 2] + dz) % ts.dimensions[2]
        return ts
    return transform
