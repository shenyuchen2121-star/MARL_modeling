"""Regenerate simulated games, refit independent policies, and build the three figures' input archive."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from shared.marl import engine
from .settings import GROUPS, PARTNERS, FAMILIES, STAGE_NAMES
from .three_trustee import ThreeTrusteeModel
from .trajectories import simulate_group

# At fixed investment and pre-update hidden state compare the actual return with zero return.
def sensitivity(investor, baseline, i, t):
    model = investor.to("cpu")
    count, steps = i.shape
    h = torch.tensor(baseline, dtype=torch.float32).tanh()[:, None].expand(-1, 16).clone()
    result = np.full((count, steps), np.nan)
    with torch.no_grad():
        for j in range(steps):
            inv = i[:, j - 1].astype(float) if j else np.zeros(count)
            ret = t[:, j - 1].astype(float) if j else np.zeros(count)
            x = torch.tensor(np.column_stack([inv / 20, ret / 60]), dtype=torch.float32)
            p, _, _, next_h = model.investor.step(x, h, model.investor_log_temperature.expand(count))
            x[:, 1] = 0
            ref = model.investor.step(x, h, model.investor_log_temperature.expand(count))[0]
            delta = (p.double() - ref.double()).numpy() @ model.investment_grid.double().numpy()
            rp = np.divide(ret, 3 * inv, out=np.full(count, np.nan), where=inv > 0)
            result[:, j] = np.divide(delta, rp, out=np.full(count, np.nan), where=(rp > 0))
            h = next_h
    return result


# Generate each person from their group weights and a personal baseline held across games.
def trajectories(weights, device, protocol):
    models = {k: engine.load_model(weights / (k + ".pt")) for k in (*GROUPS, *PARTNERS)}
    trustees = {k: models[k] for k in PARTNERS}
    parameters = protocol
    if (weights / "baselines.json").exists():
        parameters = json.loads((weights / "baselines.json").read_text())
    groups = np.asarray(protocol["group"])
    arrays = {"group": groups}
    chunks = {}

    def add(key, v):
        chunks.setdefault(key, []).append(v)

    for gi, g in enumerate(GROUPS):
        base = np.asarray(parameters["baselines"])[groups == g]
        paired = np.asarray(parameters["single_partner_baselines"])[groups == g]
        model = models[g]
        for length in (10, 30, 50):
            roll = simulate_group(
                model, trustees, base, length, 10, 2026102801 + gi, sequence=PARTNERS, device="cpu"
            )
            for k in ("I", "T"):
                add(k + str(length), roll[k])
            if length == 10:
                add("sensitivity", sensitivity(model, base, roll["I"][:, 0], roll["T"][:, 0]))
        for partner in PARTNERS:
            # Match the first ten uniforms of the three-stage schedule on every game.
            roll = simulate_group(
                model, trustees, base, 10, 10, 2026102801 + gi, sequence=(partner,) * 3, device=device
            )
            for k in ("I", "T"):
                add(f"fixed10_{partner}_{k}", roll[k][:, :, :10])
            roll = simulate_group(
                model, trustees, paired, 30, 10, 2026111102, sequence=(partner,), device=device
            )
            for k in ("I", "T"):
                add(f"fixed30_{partner}_{k}", roll[k])
    arrays.update({k: np.concatenate(v) for k, v in chunks.items()})
    return arrays


# Use the same fitting engine for one fixed trustee or a different trustee in each stage.
@contextmanager
def architecture(staged):
    original = engine.RoleAwareModel
    if staged:
        engine.RoleAwareModel = ThreeTrusteeModel
    try:
        yield
    finally:
        engine.RoleAwareModel = original


# Convert a simulated history into the observation arrays used for model fitting.
def simulated_batch(i, t, config):
    return engine.make_batch(
        i, t, config, return_observed=np.zeros_like(i), return_likelihood_weight=np.ones_like(i)
    )


# Read out nine stage-specific measures per stage and two investor-level scalars.
def feature_row(model, batch, staged):
    o = engine.readout(model, batch)
    if not staged:
        return engine.neural_indices(model, batch, o)[FAMILIES].mean().to_numpy()
    row = {}
    stage_length = batch["i"].shape[1] // 3
    for stage in (1, 2, 3):
        begin, end = (stage - 1) * stage_length, stage * stage_length
        for n, v in ((1, o["eip"] - o["erp"]), (3, o["iv"]), (5, o["ie"]), (12, o["tl"])):
            portion = v[:, begin:end]
            row[f"N{n}_P{stage}"] = float(portion.mean())
            row[f"N{n + 1}_P{stage}"] = float(np.abs(np.diff(portion, axis=1)).mean())
        row[f"N11_P{stage}"] = float(model.trustee_log_inverse_temperature[stage - 1].detach())
    row["N7"] = float(model.investor_baseline.detach())
    row["N10"] = -float(model.investor_log_temperature.detach())
    return np.array([row[k] for k in STAGE_NAMES])


def fit(i, t, folder, device, staged, protocol, epochs=None):
    """Fit each agent without diagnosis labels and report indices over the specified games."""
    config = engine.ModelConfig(**protocol["config"])
    people = len(i)
    ids = [f"S{k + 1:03d}" for k in range(people)]
    readouts = [simulated_batch(x, y, config) for x, y in zip(i, t)]
    if epochs is None:
        inputs = readouts
    else:
        sel = protocol["train_games"]
        inputs = [simulated_batch(x[sel], y[sel], config) for x, y in zip(i, t)]
    with architecture(staged):
        # Epochs are fixed per person in the two validation-based panels.
        states = engine.train_many(
            inputs,
            config,
            folder,
            ids,
            device=device,
            lr_end=0.0005,
            snapshot_epochs=sorted(set(epochs or [])),
        )
        rows = []
        for k, (uid, cp, readout) in enumerate(zip(ids, states, readouts)):
            if epochs is not None and epochs[k] != config.epochs:
                cp = torch.load(
                    folder / f"checkpoint_{epochs[k]}" / (uid + ".pt"),
                    map_location="cpu",
                    weights_only=False,
                )
            rows.append(feature_row(engine.load_model(cp), readout, staged))
    return np.stack(rows)


# Save completed design-specific summaries so a long rebuild can be resumed.
def rebuild(arrays, work, device, protocol, protocol_path, subsets):
    # Cache keys cover the simulated observations, fitted settings, and computation device.
    signature = hashlib.sha256((device + "|" + torch.__version__).encode())
    signature.update(protocol_path.read_bytes())
    for key in sorted(arrays):
        signature.update(key.encode())
        signature.update(arrays[key].tobytes())
    work = work / signature.hexdigest()[:20]
    def run(key, i, t, staged, epochs=None):
        folder = work / key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "features.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        result = fit(i, t, folder, device, staged, protocol, epochs)
        pending = path.with_suffix(".pending.npy")
        np.save(pending, result)
        pending.replace(path)
        return result

    for length in (10, 30, 50):
        for g in range(1, 11):
            key = f"stage_{length}_{g}"
            arrays[key] = run(key, arrays["I" + str(length)][:, :g], arrays["T" + str(length)][:, :g], True)
    arrays["ablation"] = run("ablation", arrays["I10"], arrays["T10"], True, protocol["ablation_epochs"])
    for partner in PARTNERS:
        i, t = (arrays[f"fixed10_{partner}_{k}"] for k in ("I", "T"))
        for g in range(1, 11):
            key = f"{partner}_{g}"
            arrays[key] = run(key, i[:, :g], t[:, :g], False)
        i, t = (arrays[f"fixed30_{partner}_{k}"] for k in ("I", "T"))
        rows = run("paired_" + partner, i, t, False, protocol["fixed_epochs"][partner])
        for group in GROUPS:
            arrays[f"points_{group}_{partner}"] = rows[arrays["group"] == group]
    arrays["subsets"] = np.load(subsets, allow_pickle=False)
    return arrays


def main():
    """Build the figure-ready archive or generate only the trajectories for inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True, help="External simulation protocol JSON")
    parser.add_argument("--subsets", type=Path, help="External ablation subsets, beside the protocol by default")
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz file")
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Use a separate working directory for each set of weights.",
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--trajectories-only", action="store_true", help="Skip neural fitting for a trajectory check."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    arrays = trajectories(args.weights, args.device, protocol)
    if not args.trajectories_only:
        arrays = rebuild(arrays, args.work_dir, args.device, protocol, args.protocol,
                         args.subsets or args.protocol.with_name("ablation_subsets.npy"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        np.savez_compressed(f, **arrays)


if __name__ == "__main__":
    main()
