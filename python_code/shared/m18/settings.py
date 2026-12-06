"""Fixed data, model and regression specifications for the M18 figures."""

from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
CONDITIONS = ["Coop_NegRep", "Coop_PosRep", "Indi_NegRep", "Indi_PosRep"]
TARGETS = ["trustworthiness", "return_percentage"]
NEURAL = [f"N{i}" for i in range(1, 14)]
BEHAVIOR = [f"B{i}" for i in range(1, 7)]
REPORT_FEATURES = ["N1", "N3", "N5", "N9", "N11", "N12"]
SUMMARY_ORDER = "N1 N11 N3 N9 N12 N10 N8 N5 N7 N4 N6 N2 N13 B1 B3 B5 B4 B2 B6".split()
