"""Simulator over the check cache. One episode = one field-year, one task.

Because the frozen update model is additive, asking check k just adds its cached contribution, so an episode
is table lookups only:   logits(mask) = base + sum_k mask_k ck_k + sum_(a,b) mask_a mask_b cp_ab
Reward = -lambda * cost(k) per ask; at STOP, log p(true label). (Dense variant: change in log p per step.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..checks.registry import REGISTRY
from ..config import COST, UNCERTAIN_BINARY, UNCERTAIN_MARGIN


@dataclass
class Episodes:
    names: list[str]
    base: torch.Tensor        # N x C
    ck: torch.Tensor          # N x K x C
    cp: torch.Tensor          # N x P x C
    pairs: list[tuple[int, int]]
    y: torch.Tensor           # N (true class; -1 unknown)
    types: torch.Tensor       # N (field-type id)
    rows: np.ndarray          # row index into fields.parquet
    cost: torch.Tensor        # K
    lam: float = 0.05
    available: torch.Tensor | None = None   # K bool: checks the agent may ask (ablations)

    @property
    def N(self):
        return self.base.shape[0]

    @property
    def K(self):
        return len(self.names)

    def subset(self, idx):
        idx = torch.as_tensor(idx)
        return Episodes(self.names, self.base[idx], self.ck[idx], self.cp[idx], self.pairs, self.y[idx],
                        self.types[idx], self.rows[idx.numpy()], self.cost, self.lam, self.available)

    def logits(self, mask: torch.Tensor, idx=None) -> torch.Tensor:
        """mask: (..., K) float for episodes idx (default all; leading dims broadcast over episodes)."""
        b, ck, cp = (self.base, self.ck, self.cp) if idx is None else (self.base[idx], self.ck[idx], self.cp[idx])
        extra = mask.dim() - 2
        for _ in range(extra):
            b, ck, cp = b.unsqueeze(1), ck.unsqueeze(1), cp.unsqueeze(1)
        out = b + (mask.unsqueeze(-1) * ck).sum(-2)
        for p, (a, c) in enumerate(self.pairs):
            out = out + (mask[..., a] * mask[..., c]).unsqueeze(-1) * cp[..., p, :]
        return out

    def logp_true(self, mask, idx=None):
        lg = self.logits(mask, idx)
        y = self.y if idx is None else self.y[idx]
        for _ in range(mask.dim() - 2):
            y = y.unsqueeze(1)
        return torch.log_softmax(lg, -1).gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    def objective(self, mask, idx=None):
        return self.logp_true(mask, idx) - self.lam * (mask * self.cost).sum(-1)


def check_costs(names) -> torch.Tensor:
    return torch.tensor([COST[REGISTRY[n].tier] for n in names], dtype=torch.float32)


def uncertain(base_logits: np.ndarray) -> np.ndarray:
    p = torch.softmax(torch.tensor(base_logits), -1).numpy()
    if p.shape[1] == 2:
        return (p[:, 1] >= UNCERTAIN_BINARY[0]) & (p[:, 1] <= UNCERTAIN_BINARY[1])
    s = np.sort(p, 1)
    return (s[:, -1] - s[:, -2]) < UNCERTAIN_MARGIN


def make_episodes(names, base, ck, cp, pairs, y, types, rows, lam) -> Episodes:
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    return Episodes(list(names), t(base[rows]), t(ck[rows]), t(cp[rows]), pairs, t(y[rows], torch.long),
                    t(types[rows], torch.long), np.asarray(rows), check_costs(names), lam)


def field_types(fields, rights) -> tuple[np.ndarray, list[str]]:
    """Field type for the greedy policy and the policy input: source type x HUC8."""
    st = fields["id"].map(rights.set_index("id")["source_type"]).fillna("none")
    key = (st + "|" + fields["huc8"].fillna("?")).values
    names, ids = np.unique(key, return_inverse=True)
    return ids, list(names)
