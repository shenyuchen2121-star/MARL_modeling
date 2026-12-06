"""Participant-block permutation and two-dimensional group separation in M18."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from .settings import CONDITIONS, TARGETS, NEURAL, BEHAVIOR


# Permute the four-condition report profiles as complete participant blocks.
def correlation_table(f, repeats=999):
    f = (
        f.set_index(["subject", "condition"])
        .loc[pd.MultiIndex.from_product([sorted(f.subject.unique()), CONDITIONS])]
        .reset_index()
    )
    # Paired report vectors move as complete participant blocks, preserving contexts.
    rng = np.random.default_rng(1)
    perms = np.stack([rng.permutation(42) for _ in range(repeats)])
    rows = []
    for target in TARGETS:
        y = f[target].to_numpy().reshape(42, 4)
        ry = rankdata(y[perms].reshape(repeats, -1), axis=1)
        ry -= ry.mean(1, keepdims=True)
        for col in NEURAL + BEHAVIOR:
            a = rankdata(f[col].to_numpy())
            a -= a.mean()
            den = np.sqrt((ry * ry).sum(1) * (a * a).sum())
            r = float(spearmanr(f[col], y.ravel()).statistic) if np.std(a) > 0 else 0.0
            null = (ry @ a) / np.maximum(den, 1e-15)
            p = float((1 + (abs(null) >= abs(r) - 1e-15).sum()) / (repeats + 1))
            rows.append(
                dict(
                    feature=col,
                    target=target,
                    r=r,
                    p=p,
                    significant=p < 0.05,
                    kind="Neural" if col.startswith("N") else "Behavior",
                )
            )
    return pd.DataFrame(rows)


# Compare the four empirical quadrant probabilities at all observed cut points.
def ks2d(a, b):
    pooled = np.r_[a, b]
    xs = np.unique(pooled[:, 0])
    ys = np.unique(pooled[:, 1])

    def cum(v):
        c = np.zeros((len(xs), len(ys)), dtype=np.int64)
        np.add.at(c, (np.searchsorted(xs, v[:, 0]), np.searchsorted(ys, v[:, 1])), 1)
        return np.pad(c.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    d = cum(a) * len(b) - cum(b) * len(a)
    x = d[:, -1:]
    y = d[-1:, :]
    return float(np.max(abs(np.stack([d, x - d, y - d, d - x - y]))) / (len(a) * len(b)))
