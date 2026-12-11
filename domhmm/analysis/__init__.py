"""
Analysis classes of DomHMM: LeafletAnalysisBase (input handling and leaflet assignment), PropertyCalculation
(DomHMM analysis), DomHMMResult (final results, independent of the universe) and DomainAnalysis.
"""
from .base import LeafletAnalysisBase
from .domains import DomainAnalysis
from .domhmm import PropertyCalculation
from .result import DomHMMResult
