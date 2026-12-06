"""Load authorized records and train or restore the fixed clinical group models."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from shared.marl import engine
from .forecast import batch, split_records


# Keep inputs outside the package. Derived checkpoints may be shared between runs.
def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True, help="Authorized canonical_records.json")
    parser.add_argument("--output", "--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--cache", type=Path, default=Path("clinical_fit_cache"))
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--checkpoint-map", type=Path, help="Optional JSON mapping model keys to trusted existing .pt files"
    )
    return parser.parse_args()


class ClinicalStudy:
    """Fit the published models using fixed cohort, role and optimizer settings."""

    def __init__(self, args):
        raw = args.data.read_bytes()
        self.rows = json.loads(raw.decode("utf-8-sig"))
        self.device = args.device
        self.cache = args.cache / hashlib.sha256(raw).hexdigest()[:20] / self.device
        self.cache.mkdir(parents=True, exist_ok=True)
        self.output = args.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.imports = {}
        if args.checkpoint_map:
            directory = args.checkpoint_map.resolve().parent
            self.imports = {
                key: directory / value
                for key, value in json.loads(args.checkpoint_map.read_text(encoding="utf-8-sig")).items()
            }

    def records(self, dataset):
        rows = [r for r in self.rows if r["dataset"] == dataset]
        if not rows:
            raise ValueError(f"Missing data for {dataset}")
        for r in rows:
            investment = np.asarray(r["investments"])
            repayment = np.asarray(r["returns"])
            if (
                investment.shape != (10,)
                or repayment.shape != (10,)
                or not np.isfinite(investment).all()
                or not np.isfinite(repayment).all()
                or not ((0 <= investment) & (investment <= 20)).all()
                or not ((0 <= repayment) & (repayment <= 3 * investment)).all()
            ):
                raise ValueError(f"Invalid ten-round transfer record {r['id']}")
        return rows

    def checkpoint(self, key, role, epochs, sampler):
        path = self.imports.get(key, self.cache / (key + ".pt"))
        if not path.exists():
            if key in self.imports:
                raise FileNotFoundError(path)
            return None
        cp = torch.load(path, map_location="cpu", weights_only=False)
        cfg = cp["config"]
        expected_sampler = (
            "fixed_uniform_inverse_cdf"
            if sampler == "fixed_uniform_inverse_cdf"
            else "torch.distributions.Categorical.sample"
        )
        if (
            cp["epochs"] != epochs
            or cfg["interested_role"] != role
            or cfg["game"] != "standard"
            or cfg["initialization"] != "role_specific"
            or not np.allclose(
                [cfg[k] for k in ("a2c_weight", "critic_weight", "scalar_weight", "network_weight")],
                [3.0, 0.5, 0.025, 0.1],
            )
            or cp["sampling_method"] != expected_sampler
        ):
            raise ValueError(f"Incompatible checkpoint for {key}")
        return cp

    # Train only the requested fits, preserving the original categorical RNG lane and batch width.
    def paired_models(
        self,
        keys,
        cohorts,
        role,
        *,
        sampler="torch_categorical",
        lanes=2,
        positions=(0, 1),
        continuation=False,
    ):
        epochs = 1000 if continuation else 500
        loaded = [self.checkpoint(k, role, epochs, sampler) for k in keys]
        if all(cp is not None for cp in loaded):
            return [engine.load_model(cp) for cp in loaded]
        cfg = engine.ModelConfig(interested_role=role, initialization="role_specific")
        batches = [batch(r, cfg) for r in cohorts]
        # Independent vmap lanes share no weights or gradients. Repeated lanes maintain the
        # archived CPU categorical stream without evaluating any alternative data partition.
        slots = [i % 2 for i in range(lanes)]
        for index, lane in enumerate(positions):
            slots[lane] = index
        padded = [batches[i] for i in slots]
        ids = [f"lane_{i:03d}" for i in range(lanes)]
        if len(positions) != len(keys):
            raise ValueError("Each returned fit requires one stream lane")
        kw = dict(job_ids=ids, random_seeds=[1000] * lanes, device=self.device, sampling_mode=sampler)
        if sampler == "fixed_uniform_inverse_cdf":
            kw["uniform_group_indices"] = slots
        with tempfile.TemporaryDirectory(dir=self.cache) as temp:
            work = Path(temp)
            fitted = engine.train_many(padded, cfg, work / "first", **kw)
            if continuation:
                fitted = engine.train_many(
                    padded,
                    replace(cfg, learning_rate=0.0005),
                    work / "second",
                    initial_checkpoints=fitted,
                    lr_end=0.00005,
                    **kw,
                )
            result = []
            for key, lane in zip(keys, positions):
                cp = fitted[lane]
                path = self.cache / (key + ".pt")
                path.parent.mkdir(exist_ok=True, parents=True)
                with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as f:
                    torch.save(cp, f)
                    tmp = Path(f.name)
                tmp.replace(path)
                result.append(engine.load_model(cp))
        return result

    # K08 uses the first two of nine categorical streams; K05 and T06 share a batch of two.
    def full_k08(self):
        groups = [[r for r in self.records("K08") if r["group"] == g] for g in ("BPD", "HC")]
        return self.paired_models(["full/K08/BPD", "full/K08/HC"], groups, "trustee", lanes=9)

    def full_partner_conditions(self):
        datasets = ("K05", "T06")
        groups = [[r for r in self.records(ds) if r["group"] == "HC"] for ds in datasets]
        return self.paired_models([f"full/{ds}/HC" for ds in datasets], groups, "both")

    def event_models(self):
        train, test = split_records(self.records("K08"), 323, 1 / 3)
        groups = [[r for r in train if r["group"] == g] for g in ("BPD", "HC")]
        return self.paired_models(
            ["event323/BPD", "event323/HC"],
            groups,
            "trustee",
            lanes=160,
            positions=(124, 125),
            continuation=True,
        ), test

    # Shared uniforms are pinned by diagnosis for each D14 split.
    def d14(self, seed, test_fraction):
        train, test = split_records(self.records("D14"), seed, test_fraction)
        groups = [[r for r in train if r["group"] == g] for g in ("BPD", "HC")]
        keys = [f"D14/f{test_fraction:.1f}_s{seed:03d}/{g}" for g in ("BPD", "HC")]
        return self.paired_models(keys, groups, "investor", sampler="fixed_uniform_inverse_cdf"), test
