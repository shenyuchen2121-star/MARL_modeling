"""Fit each investor with the fixed GRU or a tanh RNN, then derive M18 indices."""

import json
import os
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from shared.marl import engine
from .protocol import draw_protocol
from .settings import DATA, CONDITIONS

GRUModel = engine.RoleAwareModel


# The tanh comparator uses the candidate weights of the same untrained initializer.
class TanhCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.weight_ih = nn.Parameter(torch.empty(hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.empty(hidden_size))

    def forward(self, x, h):
        return torch.tanh(F.linear(x, self.weight_ih, self.bias) + F.linear(h, self.weight_hh))


# Initialize the RNN from the candidate rows of the shared untrained weights.
class TanhModel(GRUModel):
    def load_untrained_initializer(self):
        super().load_untrained_initializer()
        source = torch.load(engine.INITIAL, weights_only=False, map_location="cpu")["state"]
        with torch.no_grad():
            for role in ("investor", "trustee"):
                cell = getattr(self, role).cell
                for key, parameter in cell.named_parameters():
                    tensor = source[f"{role}.cell.{key}"]
                    # Historical custom GRU stacks update/reset/candidate rows in this order.
                    rows = tensor[2 * self.cfg.hidden :]
                    assert rows.shape == parameter.shape
                    parameter.copy_(rows)


# Convert protocol completions to one batch per participant and summarize each condition.
def temporal(a):
    return a.mean(-1), np.abs(np.diff(a, axis=-1)).mean(-1)


# Stack the simulated returns across partner conditions within an investor.
def variable_draw_batch(arrays, ix, cfg):
    draws, _, rounds = arrays["investments"].shape
    i = arrays["investments"][:, ix, :].reshape(draws * 4, rounds)
    r = arrays["returns"][:, ix, :].reshape(draws * 4, rounds)
    return engine.make_batch(
        i,
        r,
        cfg,
        conditions=np.tile(np.arange(4), draws),
        reputation=np.tile([-1, 1, -1, 1], draws),
        return_observed=np.zeros_like(i),
        return_likelihood_weight=np.ones_like(i),
    )


# Calculate each index and join it to the two observed ratings.
def variable_draw_features(o, model, rows, arrays, ix):
    # Identical per-round median and temporal definitions to run_m18.feature_rows.
    # The only generalization is the number of protocol draw x condition blocks.
    draws = arrays["investments"].shape[0]
    median = {k: np.median(a.reshape(draws, 4, *a.shape[1:]), axis=0) for k, a in o.items()}
    ni = {}
    for n, series in [
        (1, median["eip"] - median["erp"]),
        (3, median["iv"]),
        (5, median["ie"]),
        (12, median["tl"]),
    ]:
        ni[f"N{n}"], ni[f"N{n + 1}"] = temporal(series)
    ni["N7"] = np.full(4, float(model.investor_baseline.detach()))
    ni["N8"] = np.full(4, float(model.reputation_sensitivity.detach()))
    ni["N9"] = ni["N8"] * np.array([-1, 1, -1, 1])
    ni["N10"] = np.full(4, -float(model.investor_log_temperature.detach()))
    ni["N11"] = model.trustee_log_inverse_temperature.detach().numpy()
    actual = arrays["investments"][:, ix, :]
    rp = arrays["return_rates"][:, ix, :]
    for n, series in [(1, np.median(actual / 10, axis=0)), (3, np.median(rp, axis=0))]:
        ni[f"B{n}"], ni[f"B{n + 1}"] = temporal(series)
    mean_i = actual[0].mean()
    assert mean_i > 0
    ni["B5"] = np.full(4, (actual[0, [1, 3], -1].mean() - actual[0, [0, 2], -1].mean()) / mean_i)
    ni["B6"] = np.full(4, (actual[0, [0, 1], -1].mean() - actual[0, [2, 3], -1].mean()) / mean_i)
    data = []
    for j, k in enumerate(ix):
        r = rows[k]
        data.append(
            dict(
                subject=r["participant_id"],
                condition=r["context"],
                group=r["group"],
                record_id=r["id"],
                **r["reports"],
                **{name: float(value[j]) for name, value in ni.items()},
            )
        )
    return data


def train(architecture, output, changes=None):
    """Recreate the 42 independent fits in the original joint CPU sampling order."""
    # A single nested bank of protocol draws supplies 10, 20, 30 and 50 completions.
    changes = dict(changes or {})
    count = changes.pop("protocol_draws", 30)
    rows = json.loads((DATA / "M18_records.json").read_text(encoding="utf-8"))
    arrays = draw_protocol(rows, count)
    identifiers = list(dict.fromkeys(row["participant_id"] for row in rows))
    lookup = {(row["participant_id"], row["context"]): i for i, row in enumerate(rows)}
    indices = {person: [lookup[person, condition] for condition in CONDITIONS] for person in identifiers}
    config = engine.ModelConfig(**json.loads((DATA / "training_config.json").read_text()))
    config = replace(config, **changes)
    batches = [variable_draw_batch(arrays, indices[person], config) for person in identifiers]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # The original CPU Categorical stream depends on the order of all 42 fitted participants.
    saved_cell, saved_model = engine.Cell, engine.RoleAwareModel
    device_before = os.environ.get("MARL_TRAIN_DEVICE")
    os.environ["MARL_TRAIN_DEVICE"] = "cpu"
    os.environ.setdefault("MARL_TRAIN_THREADS", "4")
    if architecture == "rnn":
        engine.Cell, engine.RoleAwareModel = TanhCell, TanhModel
    try:
        states = engine.train_many(
            batches,
            config,
            output / "models",
            job_ids=identifiers,
            random_seeds=[1000] * len(identifiers),
            device="cpu",
        )
        # Read the fitted policies in float64; observed subjective ratings never enter the loss.
        values = []
        for person, batch, state in zip(identifiers, batches, states, strict=True):
            model = engine.load_model(state).double()
            batch = {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}
            values.extend(
                variable_draw_features(engine.readout(model, batch), model, rows, arrays, indices[person])
            )
        frame = pd.DataFrame(values)
        frame.to_csv(output / "features.csv", index=False)
        return frame, pd.read_csv(output / "models/C19_trace.csv")
    finally:
        engine.Cell, engine.RoleAwareModel = saved_cell, saved_model
        if device_before is None:
            os.environ.pop("MARL_TRAIN_DEVICE", None)
        else:
            os.environ["MARL_TRAIN_DEVICE"] = device_before
