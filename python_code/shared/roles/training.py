"""Rebuild the Figure 4 readouts from an authorized canonical record export."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.marl import engine
from .statistics import COHORTS, FEATURES, GROUPS

# Reuse the acquisition order of the private export when applying fixed partitions.
SETS = dict(zip(COHORTS, ["D14", "unresolved_32", "K08"]))
SIZES = dict(zip(COHORTS, [(195, 284), (7, 8), (55, 38)]))
HERE = Path(__file__).resolve().parent


def load_records(path):
    """Read the external canonical JSON; preserve its row order and stable IDs."""
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cells = {}
    for cohort, dataset in SETS.items():
        for group, count in zip(GROUPS, SIZES[cohort]):
            cell = [r for r in rows if r["dataset"] == dataset and r["group"] == group]
            if len(cell) != count or len({r["id"] for r in cell}) != count:
                raise ValueError(
                    f"{cohort}/{group} needs {count} uniquely identified records in source order."
                )
            for row in cell:
                i, r = np.asarray(row["investments"]), np.asarray(row["returns"])
                if (
                    i.shape != (10,)
                    or r.shape != (10,)
                    or row["endowment"] != 20
                    or row["multiplier"] != 3
                    or not np.isfinite([i, r]).all()
                    or (i < 0).any()
                    or (i > 20).any()
                    or (r < 0).any()
                    or (r > 3 * i + 1e-6).any()
                ):
                    raise ValueError(f"Invalid ten-round interaction in {cohort}/{group}.")
            cells[cohort, group] = cell
    return cells


def configuration(role):
    """Load the shared model coefficients and set the role of interest."""
    cfg = json.loads(Path(engine.__file__).with_name("model_config.json").read_text())
    return engine.ModelConfig(**dict(cfg, interested_role=role))


def group_fits(cells, work, device):
    """Fit group policies to disjoint subsets or whole-group-minus-one subsets."""
    memberships = json.loads((HERE / "group_memberships.json").read_text())
    out = []
    for cohort in COHORTS:
        role = "investor" if cohort == "investor_computer" else "trustee"
        cfg = configuration(role)
        jobs = [j for j in memberships if j["cohort"] == cohort]
        # Leave-one-out fits each start from the same CPU sampler state.
        batches = [[j] for j in jobs] if cohort == "trustee_computer" else [jobs]
        for batch_number, jobs_in_batch in enumerate(batches):
            dest = work / "group" / cohort / str(batch_number)
            dest.mkdir(parents=True, exist_ok=True)
            inputs, payoffs = [], []
            for job in jobs_in_batch:
                cell = cells[cohort, job["group"]]
                subset = [cell[k] for k in job["positions"]]
                i = np.asarray([r["investments"] for r in subset], dtype=float)
                r = np.asarray([r["returns"] for r in subset], dtype=float)
                inputs.append(engine.make_batch(i, r, cfg))
                payoffs.append(np.mean(20 - i + r if role == "investor" else 3 * i - r))
            ids = [j["job"] for j in jobs_in_batch]
            checkpoints = engine.train_many(inputs, cfg, dest, ids, device=device)
            for job, cp, model_input, payoff in zip(jobs_in_batch, checkpoints, inputs, payoffs):
                model = engine.load_model(cp)
                values = engine.neural_indices(model, model_input).mean().to_dict()
                values["human_log_inverse_temperature"] = values["N10" if role == "investor" else "N11"]
                values["human_observed_payoff"] = payoff
                for key, value in values.items():
                    out.append(
                        dict(
                            cohort=cohort,
                            group=job["group"],
                            replicate=job["replicate"],
                            job=job["job"],
                            index=key,
                            value=value,
                        )
                    )
    return pd.DataFrame(out)


def augment(row):
    """Keep one observed history and draw 29 feasible local perturbations."""
    key = hashlib.sha256(("2026111720|" + row["id"]).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    i = np.tile(np.asarray(row["investments"], float), (30, 1))
    r = np.tile(np.asarray(row["returns"], float), (30, 1))
    for t, (iv, rv) in enumerate(zip(i[0], r[0])):
        # Draw uniformly from the joint feasible tenth-unit grid.
        ig = (
            np.arange(
                max(0, int(np.ceil(10 * (iv - 0.5) - 1e-8))),
                min(200, int(np.floor(10 * (iv + 0.5) + 1e-8))) + 1,
            )
            / 10
        )
        rg = (
            np.arange(
                max(0, int(np.ceil(10 * (rv - 0.5) - 1e-8))), int(np.floor(10 * (rv + 0.5) + 1e-8)) + 1
            )
            / 10
        )
        ai, ar = np.meshgrid(ig, rg, indexing="ij")
        valid = ar <= 3 * ai + 1e-10
        pairs = np.column_stack([ai[valid], ar[valid]])
        i[1:, t], r[1:, t] = pairs[rng.integers(len(pairs), size=29)].T
    return i, r


def individual_fits(cells, work, device):
    """Fit records independently, then use diagnosis to form matched FDA panels."""
    means = []
    for role in ["investor", "trustee"]:
        group_rows = [
            (r, cohort, group)
            for (cohort, group), records in cells.items()
            if (cohort == "investor_computer") == (role == "investor")
            for r in records
        ]
        group_rows.sort(key=lambda v: hashlib.sha256(("order|" + v[0]["id"]).encode()).hexdigest())
        cfg = configuration(role)
        for start in range(0, len(group_rows), 64):
            current = group_rows[start : start + 64]
            folder = work / "individual" / role / str(start)
            folder.mkdir(parents=True, exist_ok=True)
            inputs = []
            for row, _, _ in current:
                i, r = augment(row)
                observed = np.zeros_like(r)
                observed[0] = 1
                inputs.append(
                    engine.make_batch(
                        i, r, cfg, return_observed=observed, return_likelihood_weight=np.ones_like(r)
                    )
                )
            ids = ["individual_" + row["id"] for row, _, _ in current]
            checkpoints = engine.train_many(inputs, cfg, folder, ids, device=device)
            for (row, cohort, group), model_input, cp in zip(current, inputs, checkpoints):
                model = engine.load_model(cp, device=device)
                fitted = engine.neural_indices(model, model_input)[FEATURES].mean().to_dict()
                means.append(dict(record=row["id"], cohort=cohort, group=group, **fitted))
    # Draw one fixed matched sample per setting, using the original identifier sort.
    fitted = pd.DataFrame(means)
    rng = np.random.default_rng(20261122)
    matched = []
    for cohort in COHORTS:
        for group, n in zip(GROUPS, [7, 8]):
            cell = fitted[fitted.cohort.eq(cohort) & fitted.group.eq(group)].sort_values("record")
            which = np.arange(n) if len(cell) == n else np.sort(rng.choice(len(cell), n, replace=False))
            matched.append(cell.iloc[which])
    return pd.concat(matched, ignore_index=True)
