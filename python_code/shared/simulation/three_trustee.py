"""One continuous Investor and three independently parameterized phase-specific Trustees.
Uses the original MARL objective, initializer, optimizer, action sampler and inputs.
Only the known three-stage partner architecture and its necessary resets differ.
"""

import copy
import torch
from torch import nn
from shared.marl import engine

BaseModel = engine.RoleAwareModel


# Keep the same investor and pair it with a separate trustee policy at each stage.
class ThreeTrusteeModel(BaseModel):
    # Init for the phase-specific trustee model.
    def __init__(self, cfg):
        super().__init__(cfg)
        assert cfg.game == "standard" and cfg.interested_role == "investor" and cfg.conditions == 1
        self.other_trustees = nn.ModuleList([copy.deepcopy(self.trustee), copy.deepcopy(self.trustee)])
        self.other_trustee_initial_bias = nn.Parameter(self.trustee_initial_bias.detach().repeat(2, 1))
        self.trustee_log_inverse_temperature = nn.Parameter(
            self.trustee_log_inverse_temperature.detach().repeat(3)
        )

    # Trustee at for the phase-specific trustee model.
    def trustee_at(self, phase):
        return self.trustee if phase == 0 else self.other_trustees[phase - 1]

    # Trustee initial for the phase-specific trustee model.
    def trustee_initial(self, phase, n):
        bias = self.trustee_initial_bias if phase == 0 else self.other_trustee_initial_bias[phase - 1]
        return bias.tanh().expand(n, -1)

    # Observations for the phase-specific trustee model.
    def observations(self, b):
        n, steps = b["i"].shape
        assert steps in (30, 90, 150)
        length = steps // 3
        ih, _ = self.initial_states(n, b["reputation"])
        out = {k: [] for k in ["ip", "tp", "iv", "tv", "ie", "te", "il", "tl", "ih", "th", "eip", "erp"]}
        m = self.cfg.multiplier
        for t in range(steps):
            phase = t // length
            if t % length == 0:
                th = self.trustee_initial(phase, n)
            a = b["i"][:, t]
            ret = b["r"][:, t]
            oldi = b["i"][:, t - 1] if t else a * 0
            oldr = b["r"][:, t - 1] if t else a * 0
            pi, li, iv, ih = self.investor.step(
                torch.stack([oldi, oldr / m], -1), ih, self.investor_log_temperature.expand(n)
            )
            pt, lt, tv, th = self.trustee_at(phase).step(
                torch.stack([a, oldr / m, oldi - oldr / m], -1),
                th,
                -self.trustee_log_inverse_temperature[phase].expand(n),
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

    # Rollout fixed for the phase-specific trustee model.
    def rollout_fixed(self, u, critic_weight):
        n = u.shape[1]
        steps = u.shape[0]
        assert steps in (30, 90, 150)
        length = steps // 3
        ih, _ = self.initial_states(n, u[0, :, 0] * 0, True)
        oldi = u[0, :, 0] * 0
        oldr = oldi
        lp = [[], []]
        val = [[], []]
        rew = [[], []]
        m = self.cfg.multiplier
        assert self.training_sampler == "torch_categorical"
        for t in range(steps):
            phase = t // length
            if t % length == 0:
                th = self.trustee_initial(phase, n)
            ai, li, vi, ih = self.investor.categorical_step(
                torch.stack([oldi, oldr / m], -1), ih, self.investor_log_temperature.expand(n)
            )
            a = ai / (self.cfg.investor_categories - 1)
            at, lt, vt, th = self.trustee_at(phase).categorical_step(
                torch.stack([a, oldr / m, oldi - oldr / m], -1),
                th,
                -self.trustee_log_inverse_temperature[phase].expand(n),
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
