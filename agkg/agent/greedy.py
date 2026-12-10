"""Greedy policy (EDDI-style acquisition by average gain).

For each field type and task: starting from no checks, add the check with the largest average gain in
log p(true label) on that type's training episodes, given the checks already chosen; stop when the best gain is
below lambda * cost. Types with fewer than MIN_EPISODES episodes use the sequence learned on all episodes.
"""
from __future__ import annotations

import numpy as np
import torch

from .env import Episodes

MIN_EPISODES = 50


def _sequence(env: Episodes, idx, budget):
    K = env.K
    mask = torch.zeros(len(idx), K)
    seq = []
    avail = env.available if env.available is not None else torch.ones(K, dtype=torch.bool)
    cur = env.logp_true(mask, idx).mean()
    for _ in range(budget):
        best, bk = -np.inf, None
        for k in range(K):
            if k in seq or not avail[k]:
                continue
            m = mask.clone()
            m[:, k] = 1
            g = (env.logp_true(m, idx).mean() - cur).item() - env.lam * env.cost[k].item()
            if g > best:
                best, bk = g, k
        if bk is None or best <= 0:
            break
        seq.append(bk)
        mask[:, bk] = 1
        cur = env.logp_true(mask, idx).mean()
    return seq


class Greedy:
    def __init__(self, budget=6):
        self.budget, self.seqs, self.default = budget, {}, []

    def fit(self, env: Episodes):
        self.default = _sequence(env, torch.arange(env.N), self.budget)
        for t in torch.unique(env.types).tolist():
            idx = torch.nonzero(env.types == t).squeeze(1)
            if len(idx) >= MIN_EPISODES:
                self.seqs[t] = _sequence(env, idx, self.budget)
        return self

    def masks(self, env: Episodes) -> torch.Tensor:
        m = torch.zeros(env.N, env.K)
        for i, t in enumerate(env.types.tolist()):
            for k in self.seqs.get(t, self.default):
                m[i, k] = 1
        return m
