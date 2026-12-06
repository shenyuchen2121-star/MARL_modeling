"""Refit the five simulation generators and the individual baselines using authorized D14 data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from shared.marl import engine
from .settings import GROUPS, PARTNERS


# Preserve the original record positions and independent optimizer lanes.
def refit(records_file, output, device, protocol):
    rows = [r for r in json.loads(records_file.read_text(encoding="utf-8-sig")) if r["dataset"] == "D14"]
    signature = hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()
    if signature != protocol["d14_order_sha256"]:
        raise ValueError("Expected the D14 records in the original workbook order.")
    # Rank HC interactions by average repayment proportion over positive investments.
    positions = np.array([j for j, r in enumerate(rows) if r["group"] == "HC"])
    i = np.array([rows[j]["investments"] for j in positions], dtype=float)
    t = np.array([rows[j]["returns"] for j in positions], dtype=float)
    valid = i > 0
    if not valid.any(axis=1).all():
        raise ValueError("A style-ranking record contains no positive investments.")
    mean_rp = np.divide(t, 3 * i, out=np.zeros_like(t), where=valid).sum(1) / valid.sum(1)
    ranked = positions[np.argsort(mean_rp, kind="stable")]
    mid = (len(ranked) - 10) // 2
    memberships = protocol["training_jobs"]
    style_memberships = dict(memberships)
    for partner, indices in zip(
        ("aggressive", "neutral", "affiliative"), (ranked[:10], ranked[mid : mid + 10], ranked[-10:])
    ):
        style_memberships["personality_" + partner] = indices.tolist()
    cfg = engine.ModelConfig(**protocol["config"])
    states = {}

    def train_batch(batch, job_rows, directory):
        names = batch["jobs"]
        inputs = []
        for key in names:
            selected = [rows[j] for j in job_rows[key]]
            inputs.append(
                engine.make_batch(
                    [r["investments"] for r in selected], [r["returns"] for r in selected], cfg
                )
            )
        cps = engine.train_many(
            inputs,
            cfg,
            directory,
            job_ids=names,
            device=device,
            lr_end=batch["lr_end"],
            sampling_mode="torch_categorical",
        )
        return dict(zip(names, cps))

    for number, batch in enumerate(protocol["group_batches"]):
        states.update(train_batch(batch, memberships, output / "group_batches" / str(number)))
    # The three final trustees came from a separate batch. Keep the original full-group
    # and half-sample investor weights, including all models in that earlier batch.
    style_states = train_batch(protocol["style_batch"], style_memberships, output / "trustee_batch")
    # Save only model settings and weights for the full-cohort investors and style trustees.
    for group, key in zip(GROUPS, protocol["group_sources"]):
        torch.save({k: states[key][k] for k in ("state", "config")}, output / (group + ".pt"))
    for partner in PARTNERS:
        cp = style_states["personality_" + partner]
        torch.save({k: cp[k] for k in ("state", "config")}, output / (partner + ".pt"))
    baselines = {
        k: float(v["state"]["investor_baseline"]) for k, v in states.items() if k.startswith("half_")
    }
    personal = [baselines[k] for k in protocol["baseline_sources"]]
    paired = []
    quantiles = np.random.default_rng(2026111101).uniform(0, 1, 25)
    for group in GROUPS:
        subs = [v for k, v in baselines.items() if k.startswith("half_" + group + "_")]
        paired.extend((min(subs) + quantiles * (max(subs) - min(subs))).tolist())
    (output / "baselines.json").write_text(
        json.dumps({"baselines": personal, "single_partner_baselines": paired}), encoding="utf-8"
    )


# Run this optional step outside the distribution directory because the source data are private.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True, help="External simulation protocol JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    refit(args.data, args.output_dir, args.device, json.loads(args.protocol.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
