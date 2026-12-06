"""Names of simulation groups, partner policies and model readouts used across figures."""

GROUPS = ("BPD", "HC")
PARTNERS = ("affiliative", "neutral", "aggressive")
FAMILIES = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N10", "N11", "N12", "N13"]
STAGE_NAMES = [
    f"{name}_P{phase}" for phase in range(1, 4)
    for name in FAMILIES if name not in ("N7", "N10")
] + ["N7", "N10"]
