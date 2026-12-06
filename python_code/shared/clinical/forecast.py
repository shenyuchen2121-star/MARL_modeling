"""Partition complete interactions and forecast actions conditional on observed partner moves."""

import hashlib
import math
import numpy as np
import torch
from shared.marl.engine import make_batch

GROUPS = ("BPD", "HC")


# Convert monetary units using the dataset protocol.
def batch(rows, cfg):
    return make_batch([r["investments"] for r in rows], [r["returns"] for r in rows], cfg)


# Keep duplicate trajectories together when drawing held-out records.
def split_records(rows, seed, fraction):
    train = []
    test = []
    for gi, g in enumerate(GROUPS):
        indices = np.array([j for j, r in enumerate(rows) if r["group"] == g])
        n = math.ceil(len(indices) * fraction)
        rng = np.random.default_rng(np.random.SeedSequence([seed, gi]))
        for attempt in range(10000):
            chosen = rng.choice(indices, n, replace=False)
            other = np.setdiff1d(indices, chosen)
            if not {rows[j]["trajectory_sha256"] for j in chosen} & {
                rows[j]["trajectory_sha256"] for j in other
            }:
                break
        else:
            raise RuntimeError("No duplicate-safe split")
        test.extend(chosen)
        train.extend(other)
    return [rows[j] for j in sorted(train)], [rows[j] for j in sorted(test)]


# Generate record-specific random draws for conditional action feedback.
def uniforms(rows, draws=1):
    # Draws tied to immutable record IDs, so changing a split changes no random action uniforms.
    return np.stack(
        [
            np.random.default_rng(
                np.random.SeedSequence(
                    [20261028, int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16)]
                )
            ).random((draws, 10, 2), dtype=np.float32)
            for r in rows
        ]
    )


# Use one record-specific random stream for all observation horizons.
def forecast(model, rows, observed=5, role="investor", sampled=True, draws=1):
    if sampled is not True:
        raise ValueError("Use sampled actions for feedback and policy means for scoring")
    n = len(rows)
    b = batch(rows, model.cfg)
    b = {k: v.repeat_interleave(draws, 0) for k, v in b.items()}
    nall = n * draws
    u = torch.tensor(uniforms(rows, draws).reshape(nall, 10, 2))
    steps = 10
    m = model.cfg.multiplier
    with torch.no_grad():
        ih, th = model.initial_states(nall, b["reputation"])
        oldi = b["i"][:, 0] * 0
        oldr = oldi
        means = []
        actions = []
        for t in range(steps):
            if role == "investor":
                p, l, v, ih = model.investor.step(
                    torch.stack([oldi, oldr / m], -1), ih, model.investor_log_temperature.expand(nall)
                )
                mean = p @ model.investment_grid
                ac = (u[:, t, 0, None] > p.cumsum(-1)).sum(-1).clamp(max=20) / 20.0 if sampled else mean
                oldi = b["i"][:, t] if t < observed else ac
                oldr = b["r"][:, t]
                means.append(mean * 20)
                actions.append(ac * 20)
            else:
                a = b["i"][:, t]
                p, l, v, th = model.trustee.step(
                    torch.stack([a, oldr / m, oldi - oldr / m], -1),
                    th,
                    -model.trustee_log_inverse_temperature[b["condition"]],
                )
                mean = p @ model.return_grid
                ac = (u[:, t, 1, None] > p.cumsum(-1)).sum(-1).clamp(max=100) / 100.0 if sampled else mean
                oldi = a
                oldr = b["r"][:, t] if t < observed else m * a * ac
                means.append(mean)
                actions.append(ac)
    return {
        k: torch.stack(v, 1).numpy().reshape(n, draws, 10)
        for k, v in [("mean", means), ("action", actions)]
    }
