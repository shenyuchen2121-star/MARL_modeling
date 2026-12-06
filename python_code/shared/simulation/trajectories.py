"""Generate continuous games with a persistent investor and phase-specific trustees."""

import numpy as np
import torch


# Draw categorical actions by inverse CDF.
def sample(probs, u):
    return (u[:, None] > probs.cumsum(-1)).sum(-1).clamp(max=probs.shape[-1] - 1)


# Simulate every game in its original round order.
def simulate_group(
    investor,
    partners,
    baselines,
    block_length,
    sessions=10,
    seed=2026102801,
    sequence=("neutral", "aggressive", "affiliative"),
    device="cpu",
):
    """Investor state persists between partner switches; each new partner resets.

    Independent partner networks have unrelated latent coordinates: their hidden
    states cannot be passed from one network into another. At each new session
    both players reset, retaining the same person's baseline and fixed weights.
    """
    investor = investor.to(device)
    partners = {p: m.to(device) for p, m in partners.items()}
    n = len(baselines)
    base = torch.tensor(baselines, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    # Same random streams across designs, indexed by person/session/phase/round.
    uniforms = rng.random((sessions, len(sequence), 50, n, 2), dtype=np.float32)
    result = {
        k: np.empty((n, sessions, len(sequence) * block_length), np.float32)
        for k in ["I", "T", "EIP", "ERP", "human_value", "human_entropy"]
    }
    with torch.no_grad():
        for session in range(sessions):
            ih = base.tanh()[:, None].expand(-1, 16).clone()
            oldi = torch.zeros(n, device=device)
            oldr = oldi
            for phase, p in enumerate(sequence):
                trustee = partners[p]
                _, th = trustee.initial_states(n, torch.zeros(n, device=device))
                for t in range(block_length):
                    u = torch.tensor(uniforms[session, phase, t], device=device)
                    pi, li, vi, ih = investor.investor.step(
                        torch.stack([oldi, oldr / 3], -1), ih, investor.investor_log_temperature.expand(n)
                    )
                    ai = sample(pi, u[:, 0])
                    a = ai / 20.0
                    pt, lt, vt, th = trustee.trustee.step(
                        torch.stack([a, oldr / 3, oldi - oldr / 3], -1),
                        th,
                        -trustee.trustee_log_inverse_temperature[0].expand(n),
                    )
                    at = sample(pt, u[:, 1])
                    ret = 3 * a * at / 100.0
                    k = phase * block_length + t
                    values = [
                        a * 20,
                        ret * 20,
                        pi @ investor.investment_grid,
                        pt @ trustee.return_grid,
                        vi,
                        -(pi * li).sum(-1),
                    ]
                    for key, val in zip(result, values):
                        result[key][:, session, k] = val.cpu().numpy()
                    oldi = a
                    oldr = ret
    return result
