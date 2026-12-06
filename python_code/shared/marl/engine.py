"""Role-aware MARL, independently retrained from a frozen *untrained* initializer.

The observation model uses investments and repayments; diagnoses and subjective reports are not model inputs.
The original custom GRU equations, action supports, normalized payoffs, optimizer,
gradient clipping, and scalar/matrix penalty conventions are retained.
"""

from __future__ import annotations
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json, hashlib, math, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical
from torch.func import functional_call, vmap

ASSETS = Path(__file__).resolve().parent
INITIAL = ASSETS / "initial.pt"
TRACE_COLUMNS = [
    "loss",
    "nll",
    "a2c",
    "penalty",
    "actor",
    "critic",
    "reward_investor",
    "reward_trustee",
    "reward_joint",
    "investor_nll",
    "trustee_nll",
]


# Set the game protocol, optimizer and recurrent initialization.
@dataclass(frozen=True)
class ModelConfig:
    game: str = "standard"
    interested_role: str = "investor"
    initialization: str = "role_specific"
    hidden: int = 16
    a2c_weight: float = 3.0
    critic_weight: float = 0.5
    scalar_weight: float = 0.025
    network_weight: float = 0.1
    epochs: int = 500
    learning_rate: float = 0.01
    rollouts: int = 30
    initialization_seed: int = 20261002
    detach_baseline_in_a2c: bool = True

    def __post_init__(self):
        assert self.game in ["standard", "M18"]
        assert self.interested_role in ["investor", "trustee", "both"]
        assert self.initialization in ["role_specific", "both_scalar"]
        assert self.hidden == 16

    @property
    def endowment(self):
        return 10.0 if self.game == "M18" else 20.0

    @property
    def multiplier(self):
        return 4.0 if self.game == "M18" else 3.0

    @property
    def investor_categories(self):
        return 11 if self.game == "M18" else 21

    @property
    def conditions(self):
        return 4 if self.game == "M18" else 1

    @property
    def hyperparameters(self):
        return [self.a2c_weight, self.critic_weight, self.scalar_weight, self.network_weight]

    def scalar_role(self, role):
        return self.initialization == "both_scalar" or self.interested_role in [role, "both"]


# Compute the hidden state update for one agent.
class Cell(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.hidden_size = h
        self.input_size = d
        self.weight_ih = nn.Parameter(torch.empty(3 * h, d))
        self.weight_hh = nn.Parameter(torch.empty(3 * h, h))
        self.bias = nn.Parameter(torch.empty(3 * h))

    def forward(self, x, h):
        wi = nn.functional.linear(x, self.weight_ih, self.bias)
        wh = nn.functional.linear(h, self.weight_hh)
        iz, ir, ih = wi.chunk(3, -1)
        hz, hr, _ = wh.chunk(3, -1)
        z = torch.sigmoid(iz + hz)
        g = torch.sigmoid(ir + hr)
        candidate = torch.tanh(ih + nn.functional.linear(g * h, self.weight_hh[2 * self.hidden_size :]))
        return (1 - z) * h + z * candidate


# Map the hidden state to an action distribution and scalar value.
class Actor(nn.Module):
    def __init__(self, d, h, actions):
        super().__init__()
        self.cell = Cell(d, h)
        self.policy = nn.Linear(h, actions)
        self.critic = nn.Linear(h, 1)

    def step(self, x, h, log_temperature):
        h = self.cell(x, h)
        logits = self.policy(h) / log_temperature.exp()[..., None]
        lp = logits.log_softmax(-1)
        return lp.exp(), lp, self.critic(h).squeeze(-1), h

    def categorical_step(self, x, h, log_temperature):
        # Restore original Categorical(logits).sample() and its CPU RNG stream.
        h = self.cell(x, h)
        logits = self.policy(h) / log_temperature.exp()[..., None]
        distribution = Categorical(logits=logits, validate_args=False)
        if logits.device.type == "cpu":
            action = distribution.sample()
        else:
            # CPU and CUDA RNG states are not interchangeable. Draw on CPU even
            # when the numerical forward/backward pass uses CUDA; never pretend
            # a CUDA manual_seed recreates the historical CPU random state.
            action = Categorical(logits=logits.cpu(), validate_args=False).sample().to(logits.device)
        return action, distribution.log_prob(action), self.critic(h).squeeze(-1), h

    def inverse_cdf_step(self, x, h, log_temperature, uniform):
        h = self.cell(x, h)
        logits = self.policy(h) / log_temperature.exp()[..., None]
        distribution = Categorical(logits=logits, validate_args=False)
        action = (
            (uniform[..., None] > distribution.probs.cumsum(-1)).sum(-1).clamp(max=logits.shape[-1] - 1)
        )
        return action, distribution.log_prob(action), self.critic(h).squeeze(-1), h


# Model a dyad using separate investor and trustee policies.
class RoleAwareModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.training_sampler = "torch_categorical"
        self.investor = Actor(2, cfg.hidden, cfg.investor_categories)
        self.trustee = Actor(3, cfg.hidden, 101)
        self.investor_log_temperature = nn.Parameter(torch.zeros(()))
        self.trustee_log_inverse_temperature = nn.Parameter(torch.zeros(cfg.conditions))
        for role in ["investor", "trustee"]:
            if cfg.scalar_role(role):
                self.register_parameter(role + "_baseline", nn.Parameter(torch.ones(())))
            else:
                self.register_parameter(role + "_initial_bias", nn.Parameter(torch.zeros(cfg.hidden)))
        if cfg.game == "M18":
            self.reputation_sensitivity = nn.Parameter(torch.zeros(()))
        self.register_buffer("investment_grid", torch.linspace(0, 1, cfg.investor_categories))
        self.register_buffer("return_grid", torch.linspace(0, 1, 101))
        self.load_untrained_initializer()

    def load_untrained_initializer(self):
        """Only the frozen initialization artifact is used, NEVER trained checkpoints."""
        initial = torch.load(INITIAL, weights_only=False, map_location="cpu")["state"]
        current = self.state_dict()
        for k, v in current.items():
            if k in initial and initial[k].shape == v.shape:
                current[k] = initial[k].detach().clone()
        for role in ["investor", "trustee"]:
            key = role + "_baseline" if self.cfg.scalar_role(role) else role + "_initial_bias"
            current[key] = (
                initial["individual_parameters"][0, 0].clone()
                if self.cfg.scalar_role(role)
                else initial[role + ".initial.bias"].clone()
            )
        current["investor_log_temperature"] = initial["individual_parameters"][0, 1].clone()
        current["trustee_log_inverse_temperature"] = initial["trustee.log_inverse_temperature"][
            : self.cfg.conditions
        ].clone()
        if self.cfg.game == "M18":
            current["reputation_sensitivity"] = initial["individual_parameters"][0, 2].clone()
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.cfg.initialization_seed)
                head = nn.Linear(self.cfg.hidden, self.cfg.investor_categories)
            current["investor.policy.weight"] = head.weight.detach().clone()
            current["investor.policy.bias"] = head.bias.detach().clone()
        self.load_state_dict(current, strict=True)

    # Initialize hidden states and include M18 reputation where applicable.
    def initial_states(self, n, reputation=None, rollout=False):
        out = []
        for role in ["investor", "trustee"]:
            if self.cfg.scalar_role(role):
                v = getattr(self, role + "_baseline")
                if rollout and self.cfg.detach_baseline_in_a2c:
                    v = v.detach()
                v = v.expand(n)
                if role == "investor" and self.cfg.game == "M18":
                    v = v + self.reputation_sensitivity * reputation
                out.append(v.tanh()[:, None].expand(-1, self.cfg.hidden))
            else:
                out.append(getattr(self, role + "_initial_bias").tanh().expand(n, -1))
        return tuple(out)

    # Replay the observed history to evaluate each policy before the corresponding action.
    def observations(self, b):
        n, steps = b["i"].shape
        ih, th = self.initial_states(n, b["reputation"])
        out = {k: [] for k in ["ip", "tp", "iv", "tv", "ie", "te", "il", "tl", "ih", "th", "eip", "erp"]}
        m = self.cfg.multiplier
        for t in range(steps):
            a = b["i"][:, t]
            ret = b["r"][:, t]
            oldi = b["i"][:, t - 1] if t else a * 0
            oldr = b["r"][:, t - 1] if t else a * 0
            pi, li, iv, ih = self.investor.step(
                torch.stack([oldi, oldr / m], -1), ih, self.investor_log_temperature.expand(n)
            )
            pt, lt, tv, th = self.trustee.step(
                torch.stack([a, oldr / m, oldi - oldr / m], -1),
                th,
                -self.trustee_log_inverse_temperature[b["condition"]],
            )
            ai = (
                (a * (self.cfg.investor_categories - 1))
                .round()
                .long()
                .clamp(0, self.cfg.investor_categories - 1)
            )
            at = (torch.where(a > 0, ret / (m * a).clamp_min(1e-8), 0) * 100).round().long().clamp(0, 100)
            il = -li.gather(-1, ai[:, None]).squeeze(-1)
            tl = -lt.gather(-1, at[:, None]).squeeze(-1) * (a > 0)
            ei = -(pi * li).sum(-1)
            et = -(pt * lt).sum(-1)
            for k, v in zip(
                out,
                [pi, pt, iv, tv, ei, et, il, tl, ih, th, pi @ self.investment_grid, pt @ self.return_grid],
            ):
                out[k].append(v)
        return {k: torch.stack(v, 1) for k, v in out.items()}

    # Simulate interacting policies and accumulate the actor and critic losses.
    def rollout_fixed(self, u, critic_weight):
        # One set of MC trajectories per context; these are not empirical records.
        n = u.shape[1]
        condition = torch.arange(n, device=u.device) % self.cfg.conditions
        reputation = (
            torch.where(condition % 2 == 1, 1.0, -1.0) if self.cfg.game == "M18" else u[0, :, 0] * 0
        )
        ih, th = self.initial_states(n, reputation, True)
        oldi = u[0, :, 0] * 0
        oldr = oldi
        lp = [[], []]
        val = [[], []]
        rew = [[], []]
        m = self.cfg.multiplier
        steps = u.shape[0]
        for t in range(steps):
            fixed = self.training_sampler == "fixed_uniform_inverse_cdf"
            step_i = self.investor.inverse_cdf_step if fixed else self.investor.categorical_step
            step_t = self.trustee.inverse_cdf_step if fixed else self.trustee.categorical_step
            ai, li, vi, ih = step_i(
                torch.stack([oldi, oldr / m], -1),
                ih,
                self.investor_log_temperature.expand(n),
                *([u[t, :, 0]] if fixed else []),
            )
            a = ai / (self.cfg.investor_categories - 1)
            at, lt, vt, th = step_t(
                torch.stack([a, oldr / m, oldi - oldr / m], -1),
                th,
                -self.trustee_log_inverse_temperature[condition],
                *([u[t, :, 1]] if fixed else []),
            )
            ret = m * a * (at / 100.0)
            for j, l, ac, v, r in [(0, li, ai, vi, (1 - a + ret) / m), (1, lt, at, vt, (m * a - ret) / m)]:
                lp[j].append(l)
                val[j].append(v)
                rew[j].append(r)
            oldi = a
            oldr = ret
        actor = oldi.sum() * 0
        critic = actor
        for j in range(2):
            r = torch.stack(rew[j], 1)
            returns = r.flip(1).cumsum(1).flip(1) / steps
            advantage = returns - torch.stack(val[j], 1)
            actor = actor - (torch.stack(lp[j], 1) * advantage.detach()).mean()
            critic = critic + advantage.square().mean()
        ri, rt = [torch.stack(r, 1).mean() * self.cfg.endowment * m for r in rew]
        return actor + critic_weight * critic, actor, critic, ri, rt

    # Penalize scalar parameters and network weights separately.
    def penalty(self, scalar_weight, network_weight):
        # Retain old .5*(baseline^2 + rho^2) rule; add each active role's scalar.
        scalar = sum(
            getattr(self, r + "_baseline").square()
            for r in ["investor", "trustee"]
            if self.cfg.scalar_role(r)
        )
        if self.cfg.game == "M18":
            scalar = scalar + self.reputation_sensitivity.square()
        matrices = [p for _, p in self.named_parameters() if p.ndim == 2]
        return scalar_weight * 0.5 * scalar + network_weight * sum(
            p.square().sum() for p in matrices
        ) / sum(p.numel() for p in matrices)

    # Combine the likelihood, policy optimization and regularization terms.
    def forward(self, b, u, hp, mode="loss"):
        if mode == "observations":
            return self.observations(b)
        o = self.observations(b)
        w = b["weight"]
        ow = b["return_likelihood_weight"] * w
        il = (o["il"] * w).sum() / w.sum().clamp_min(1)
        tl = (o["tl"] * ow).sum() / w.sum().clamp_min(1)
        nll = il + tl
        a2c, actor, critic, ri, rt = self.rollout_fixed(u, hp[1])
        pen = self.penalty(hp[2], hp[3])
        return torch.stack([nll + hp[0] * a2c + pen, nll, a2c, pen, actor, critic, ri, rt, ri + rt, il, tl])


# Build tensors from observed or protocol-simulated trajectories.
def make_batch(
    investments,
    returns,
    cfg: ModelConfig,
    conditions=None,
    reputation=None,
    weights=None,
    return_observed=None,
    return_likelihood_weight=None,
):

    i = np.asarray(investments, float)
    r = np.asarray(returns, float)
    if i.ndim != 2 or i.shape != r.shape:
        raise ValueError("Expected matching [record,round] arrays")
    if not np.isfinite(i).all() or not np.isfinite(r).all():
        raise ValueError("Missing real feedback requires an explicitly declared latent-data likelihood")
    # Float32 simulation of a full return can exceed the float64-recomputed
    # bound by a few ulps. This tolerance changes validation only: no clipping,
    # remapping or alteration of the supplied investment/return arrays occurs.
    return_bound = cfg.multiplier * i
    return_tolerance = 1e-6 + 4 * np.finfo(np.float32).eps * np.maximum(abs(return_bound), 1.0)
    if not ((i >= 0) & (i <= cfg.endowment) & (r >= 0) & (r <= return_bound + return_tolerance)).all():
        raise ValueError("Invalid actual game amounts")
    n = len(i)
    w = np.ones_like(i) if weights is None else np.asarray(weights, float)
    c = np.zeros(n, int) if conditions is None else np.asarray(conditions, int)
    rep = np.zeros(n, float) if reputation is None else np.asarray(reputation, float)
    if cfg.game != "M18" and np.any(rep):
        raise ValueError("Reputation is inactive outside M18")
    ro = np.ones_like(i) if return_observed is None else np.asarray(return_observed, float)
    rw = ro.copy() if return_likelihood_weight is None else np.asarray(return_likelihood_weight, float)
    return {
        "i": torch.tensor(i / cfg.endowment, dtype=torch.float32),
        "r": torch.tensor(r / cfg.endowment, dtype=torch.float32),
        "weight": torch.tensor(w, dtype=torch.float32),
        "return_observed": torch.tensor(ro, dtype=torch.float32),
        "return_likelihood_weight": torch.tensor(rw, dtype=torch.float32),
        "condition": torch.tensor(c, dtype=torch.long),
        "reputation": torch.tensor(rep, dtype=torch.float32),
    }


# Convert interaction records to model inputs.
def batch_records(rows, cfg, train_rounds=None):
    ts = sorted(int(c[1:]) for c in rows.columns if c.startswith("I") and c[1:].isdigit())
    i = rows[["I" + str(t) for t in ts]].to_numpy(float)
    r = rows[["T" + str(t) for t in ts]].to_numpy(float)
    w = np.ones_like(i)
    if train_rounds is not None:
        w[:, train_rounds:] = 0
    cond = rows["condition_id"].to_numpy(int) if "condition_id" in rows else None
    rep = rows["reputation_code"].to_numpy(float) if "reputation_code" in rows else None
    return make_batch(i, r, cfg, cond, rep, w)


# Pad independent fits for batched computation.
def stack_batches(batches, device="cpu"):
    n = max(len(b["i"]) for b in batches)
    out = {}
    for key in batches[0]:
        ts = []
        for b in batches:
            v = b[key]
            extra = n - len(v)
            if extra:
                v = torch.cat([v, torch.zeros((extra, *v.shape[1:]), dtype=v.dtype)])
            ts.append(v)
        out[key] = torch.stack(ts).to(device)
    return out


# Fit one model per batch with independent weights.
def train_many(
    batches,
    cfg: ModelConfig,
    out_dir,
    job_ids=None,
    hyperparameters=None,
    random_seeds=None,
    device="cuda",
    snapshot_epochs=(),
    initial_checkpoints=None,
    lr_end=None,
    share_uniforms=True,
    sampling_mode="torch_categorical",
    uniform_group_indices=None,
):

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(batches)
    job_ids = job_ids or [f"job_{j:04d}" for j in range(n)]
    if len(set(job_ids)) != n:
        raise ValueError("Unique job IDs required")
    device = os.environ.get("MARL_TRAIN_DEVICE", device)
    torch.set_num_threads(int(os.environ.get("MARL_TRAIN_THREADS", "1")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.initialization_seed)
    model = RoleAwareModel(cfg).to(device)
    if sampling_mode not in ["torch_categorical", "fixed_uniform_inverse_cdf"]:
        raise ValueError("Unknown training sampler")
    model.training_sampler = sampling_mode
    parent_hashes = [None] * n
    parent_epochs = [0] * n
    if initial_checkpoints is None:
        params = {
            k: nn.Parameter(v.detach().unsqueeze(0).repeat(n, *([1] * v.ndim)))
            for k, v in model.named_parameters()
        }
        buffers = {k: v.detach().unsqueeze(0).repeat(n, *([1] * v.ndim)) for k, v in model.named_buffers()}
    else:
        if len(initial_checkpoints) != n:
            raise ValueError("One continuation checkpoint is required per job")
        sources = []
        for j, source in enumerate(initial_checkpoints):
            if isinstance(source, (str, Path)):
                path = Path(source).resolve()
                cp = torch.load(path, weights_only=False, map_location="cpu")
                parent_hashes[j] = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                cp = source
                digest = hashlib.sha256(
                    json.dumps({"config": cp["config"], "epochs": cp["epochs"]}, sort_keys=True).encode()
                )
                for key, value in sorted(cp["state"].items()):
                    digest.update(key.encode())
                    digest.update(value.detach().cpu().numpy().tobytes())
                parent_hashes[j] = digest.hexdigest()
            if not cp.get("freshly_trained", False):
                raise ValueError("Continuation requires a fresh-fit lineage")
            for key in ["game", "interested_role", "initialization", "hidden"]:
                if cp["config"][key] != getattr(cfg, key):
                    raise ValueError("Continuation architecture mismatch: " + key)
            if set(cp["state"]) != set(model.state_dict()):
                raise ValueError("Continuation state schema mismatch")
            sources.append(cp)
            parent_epochs[j] = int(cp["epochs"])
        params = {
            k: nn.Parameter(torch.stack([cp["state"][k] for cp in sources]).to(device))
            for k, _ in model.named_parameters()
        }
        buffers = {
            k: torch.stack([cp["state"][k] for cp in sources]).to(device) for k, _ in model.named_buffers()
        }
    hp = np.asarray(
        hyperparameters if hyperparameters is not None else [cfg.hyperparameters] * n, dtype=np.float32
    )
    if hp.shape != (n, 4):
        raise ValueError("hyperparameters must have shape [jobs,4]")
    hpt = torch.tensor(hp, device=device)
    data = stack_batches(batches, device)
    seeds = random_seeds or [1000] * n
    count = cfg.rollouts * cfg.conditions
    steps = batches[0]["i"].shape[1]
    # u now specifies trajectory shape only and contains no random draws.
    u = torch.zeros((steps, count, 2), device=device)
    common_uniform = False
    fn = vmap(
        lambda pa, bu, b, z, h: functional_call(model, (pa, bu), (b, z, h)),
        in_dims=(0, 0, 0, None, 0),
        randomness="different",
    )
    if sampling_mode == "fixed_uniform_inverse_cdf":
        if cfg.game != "standard" or steps != 10 or count != 30 or cfg.epochs > 500:
            raise ValueError(
                "Figure3 fixed-uniform protocol requires standard 10-round, 30-rollout training"
            )
        group_indices = np.asarray(uniform_group_indices, dtype=int)
        if group_indices.shape != (n,) or not np.isin(group_indices, [0, 1]).all():
            raise ValueError("Each fit needs BPD=0 or HC=1 uniform group slot")
        uniform_path = ASSETS.parents[1] / "assets/main_figure_3/figure3_original_fixed_uniforms.npz"
        uniform_array = np.load(uniform_path)["train"]
        assert uniform_array.shape == (500, 2, 10, 30, 2)
        fixed_uniforms = torch.tensor(uniform_array, device=device)
        group_tensor = torch.tensor(group_indices, device=device)
        uniform_sha = hashlib.sha256(uniform_path.read_bytes()).hexdigest()
        common_uniform = True
        fn = vmap(
            lambda pa, bu, b, z, h: functional_call(model, (pa, bu), (b, z, h)),
            in_dims=(0, 0, 0, 0, 0),
            randomness="error",
        )
    original_rng = torch.load(INITIAL, weights_only=False, map_location="cpu")["rng_state"].clone()
    torch.set_rng_state(original_rng)
    rng_sha = hashlib.sha256(original_rng.numpy().tobytes()).hexdigest()
    # legacy random_seeds are provenance labels only: the saved historical RNG
    # state is restored once per complete batch, exactly as batched_train.run.
    opt = torch.optim.Adam(
        params.values(), lr=cfg.learning_rate, betas=(0.9, 0.999), eps=1e-8, foreach=True
    )
    end_lr = cfg.learning_rate * 0.05 if lr_end is None else float(lr_end)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs, eta_min=end_lr)
    history = []
    start = time.perf_counter()
    for e in range(cfg.epochs):
        if sampling_mode == "fixed_uniform_inverse_cdf":
            u = fixed_uniforms[e, group_tensor]
        opt.zero_grad()
        values = fn(params, buffers, data, u, hpt)
        values[:, 0].sum().backward()
        norms = (
            torch.stack(
                [p.grad.reshape(n, -1).square().sum(1) for p in params.values() if p.grad is not None]
            )
            .sum(0)
            .sqrt()
        )
        scales = (1 / (norms + 1e-6)).clamp(max=1)
        for p in params.values():
            if p.grad is not None:
                p.grad.mul_(scales.reshape(n, *([1] * (p.ndim - 1))))
        opt.step()
        sch.step()
        history.append(values.detach())
        if e + 1 in snapshot_epochs:
            directory = out_dir / f"checkpoint_{e + 1}"
            directory.mkdir(exist_ok=True)
            for j, jid in enumerate(job_ids):
                torch.save(
                    {
                        "state": {k: v[j].detach().cpu() for k, v in {**params, **buffers}.items()},
                        "config": asdict(cfg),
                        "epochs": e + 1,
                        "hyperparameters": hp[j].tolist(),
                    },
                    directory / f"{jid}.pt",
                )
        if e == 0 or (e + 1) % 50 == 0 or e + 1 == cfg.epochs:
            vv = values.detach().cpu().numpy()
            if not np.isfinite(vv).all():
                raise FloatingPointError("Nonfinite MARL loss")
            progress = {
                "jobs": n,
                "epoch": e + 1,
                "epochs": cfg.epochs,
                "seconds": time.perf_counter() - start,
                "mean_loss": float(vv[:, 0].mean()),
                "device": str(device),
            }
            (out_dir / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print("TRAIN", progress, flush=True)
    hist = torch.stack(history).detach().cpu().numpy()
    states = []
    initializer_sha = hashlib.sha256(INITIAL.read_bytes()).hexdigest()
    for j, jid in enumerate(job_ids):
        config = asdict(cfg)
        config.update(
            dict(zip(["a2c_weight", "critic_weight", "scalar_weight", "network_weight"], map(float, hp[j])))
        )
        cp = {
            "state": {k: v[j].detach().cpu().clone() for k, v in {**params, **buffers}.items()},
            "config": config,
            "epochs": cfg.epochs + parent_epochs[j],
            "job_id": jid,
            "random_seed": int(seeds[j]),
            "source_initializer_sha256": initializer_sha,
            "freshly_trained": True,
            "observed_records": len(batches[j]["i"]),
            "observed_rounds": int(batches[j]["weight"].sum()),
            "observed_return_rounds": int((batches[j]["weight"] * batches[j]["return_observed"]).sum()),
            "training_seconds_batch": time.perf_counter() - start,
            "training_device": str(device),
        }
        cp.update(
            sampling_method="torch.distributions.Categorical.sample",
            sampling_device="cpu",
            rng_initial_state_sha256=rng_sha,
            rng_source="initial.pt:rng_state",
            rng_batch_job_order=list(job_ids),
            rng_batch_index=j,
            rng_legacy_seed_not_used=True,
            rng_state_end=torch.get_rng_state().clone(),
            stage_epochs=cfg.epochs,
            parent_epochs=parent_epochs[j],
            continuation_of_checkpoint_sha256=parent_hashes[j],
            learning_rate_end=end_lr,
            optimizer_state_reset=True,
            common_uniform_storage=common_uniform,
        )
        if sampling_mode == "fixed_uniform_inverse_cdf":
            cp.update(
                sampling_method="fixed_uniform_inverse_cdf",
                sampling_device=str(device),
                uniform_source="figure3_original_fixed_uniforms.npz:train",
                uniform_source_sha256=uniform_sha,
                uniform_seed=2026100601,
                uniform_group_index=int(group_indices[j]),
                uniform_reused_across_splits=True,
                rng_source="fixed uniform array; torch RNG is not used for A2C actions",
            )
        cp["simulated_return_likelihood_rounds"] = int(
            (
                batches[j]["weight"]
                * (batches[j]["return_likelihood_weight"] - batches[j]["return_observed"]).clamp_min(0)
            ).sum()
        )
        frame = pd.DataFrame(hist[:, j, :], columns=TRACE_COLUMNS)
        frame.insert(0, "epoch", np.arange(1, cfg.epochs + 1) + parent_epochs[j])
        trace_path = out_dir / f"{jid}_trace.csv"
        trace_tmp = trace_path.with_suffix(".csv.tmp")
        frame.to_csv(trace_tmp, index=False)
        trace_tmp.replace(trace_path)
        cp_path = out_dir / f"{jid}.pt"
        cp_tmp = cp_path.with_suffix(".pt.tmp")
        torch.save(cp, cp_tmp)
        cp_tmp.replace(cp_path)
        states.append(cp)
    return states


# Restore a fitted investor-trustee model.
def load_model(checkpoint, device="cpu"):
    cp = (
        torch.load(checkpoint, weights_only=False, map_location="cpu")
        if not isinstance(checkpoint, dict)
        else checkpoint
    )
    model = RoleAwareModel(ModelConfig(**cp["config"])).to(device)
    model.load_state_dict(cp["state"], strict=True)
    model.eval()
    return model


# Evaluate policies along supplied observed trajectories.
def readout(model, batch, device=None):
    device = device or next(model.parameters()).device
    with torch.no_grad():
        return {
            k: v.detach().cpu().numpy()
            for k, v in model.observations({k: v.to(device) for k, v in batch.items()}).items()
        }


# Summarize fitted policies, expectations and prediction errors.
def neural_indices(model, batch, outputs=None):
    """N12/N13 quantify surprise caused by the partner action.

    Investor surprise uses Trustee action NLL (zero when investment is zero);
    Trustee surprise uses Investor action NLL. Training likelihoods remain
    role-own-action quantities and are not relabeled.

    Returns one row per real trajectory. N8/N9 are included only for M18.
    For both-interest datasets, names use N3^1/N3^2 etc. (1 Investor,2 Trustee).
    """
    o = readout(model, batch) if outputs is None else outputs
    n = len(batch["i"])
    x = {}

    def masd(a):
        return np.abs(np.diff(a, axis=1)).mean(1)

    gap = o["eip"] - o["erp"]
    x["N1"] = gap.mean(1)
    x["N2"] = masd(gap)
    roles = ["investor", "trustee"] if model.cfg.interested_role == "both" else [model.cfg.interested_role]
    for role in roles:
        prefix = "i" if role == "investor" else "t"
        suffix = ("^1" if role == "investor" else "^2") if len(roles) == 2 else ""
        partner_surprisal_key = "tl" if role == "investor" else "il"
        for base, key in [(3, prefix + "v"), (5, prefix + "e"), (12, partner_surprisal_key)]:
            x[f"N{base}{suffix}"] = o[key].mean(1)
            x[f"N{base + 1}{suffix}"] = masd(o[key])
        if not model.cfg.scalar_role(role):
            raise ValueError("The role of interest must have an identifiable scalar baseline")
        x["N7" + suffix] = np.full(n, float(getattr(model, role + "_baseline").detach().cpu()))
    if model.cfg.game == "M18":
        rho = float(model.reputation_sensitivity.detach().cpu())
        x["N8"] = np.full(n, rho)
        x["N9"] = rho * batch["reputation"].cpu().numpy()
    x["N10"] = np.full(n, -float(model.investor_log_temperature.detach().cpu()))
    x["N11"] = (
        model.trustee_log_inverse_temperature.detach().cpu().numpy()[batch["condition"].cpu().numpy()]
    )
    return pd.DataFrame(x)


# Forecast unobserved actions conditional on the observed prefix.
def conditional_forecast(model, batch, observed_rounds=5, role="investor", sampled=True, seed=1001):

    if sampled is not True:
        raise ValueError("This revision requires sampled action feedback and policy-expectation scoring")
    device = next(model.parameters()).device
    b = {k: v.to(device) for k, v in batch.items()}
    n, steps = b["i"].shape
    u = torch.tensor(np.random.default_rng(seed).random((n, steps), dtype=np.float32), device=device)
    with torch.no_grad():
        ih, th = model.initial_states(n, b["reputation"])
        oldi = b["i"][:, 0] * 0
        oldr = oldi
        means = []
        actions = []
        m = model.cfg.multiplier
        for t in range(steps):
            if role == "investor":
                p, l, v, ih = model.investor.step(
                    torch.stack([oldi, oldr / m], -1), ih, model.investor_log_temperature.expand(n)
                )
                mean = p @ model.investment_grid
                ac = (
                    (u[:, t, None] > p.cumsum(-1)).sum(-1).clamp(max=model.cfg.investor_categories - 1)
                    / (model.cfg.investor_categories - 1)
                    if sampled
                    else mean
                )
                oldi = b["i"][:, t] if t < observed_rounds else ac
                oldr = b["r"][:, t]
                means.append(mean * model.cfg.endowment)
                actions.append(ac * model.cfg.endowment)
            else:
                a = b["i"][:, t]
                p, l, v, th = model.trustee.step(
                    torch.stack([a, oldr / m, oldi - oldr / m], -1),
                    th,
                    -model.trustee_log_inverse_temperature[b["condition"]],
                )
                mean = p @ model.return_grid
                ac = (u[:, t, None] > p.cumsum(-1)).sum(-1).clamp(max=100) / 100.0 if sampled else mean
                oldi = a
                oldr = b["r"][:, t] if t < observed_rounds else m * a * ac
                means.append(mean)
                actions.append(ac)
        return {
            "mean": torch.stack(means, 1).cpu().numpy(),
            "action": torch.stack(actions, 1).cpu().numpy(),
        }
