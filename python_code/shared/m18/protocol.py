"""Generate nested M18 trustee completions from the recorded investments and partner protocol."""

import json
import numpy as np
from .settings import DATA


def draw_protocol(rows, count=30):
    """Return simulated repayments in the order of the public participant workbook."""
    if count < 1:
        raise ValueError("At least one protocol draw is required.")
    subject_order = json.loads((DATA / "protocol_order.json").read_text())
    contexts = ("Coop_PosRep", "Coop_NegRep", "Indi_PosRep", "Indi_NegRep")
    lookup = {(row["participant_id"], row["context"]): i for i, row in enumerate(rows)}
    observed = np.asarray([row["investments"] for row in rows], dtype=float)
    investments = np.broadcast_to(observed, (count, *observed.shape))
    repayments = np.empty_like(investments)
    rates = np.empty_like(investments)
    # The same draw index uses the same random stream at every sensitivity setting.
    for draw in range(count):
        rng = np.random.default_rng(draw + 1)
        for person in subject_order:
            for context in contexts:
                i = lookup[person, context]
                limits = (3 / 8, 1 / 2) if context.startswith("Coop") else (1 / 8, 1 / 4)
                rates[draw, i] = rng.uniform(*limits, size=observed.shape[1])
                repayments[draw, i] = 4 * observed[i] * rates[draw, i]
    return {"investments": investments, "returns": repayments, "return_rates": rates}
