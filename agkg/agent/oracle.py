"""Oracle: beam search over check sets with the true label (width 5, budget 6), objective
log p(true label) - lambda * sum cost. Returns, for each start state, the best next action (K = STOP)."""
from __future__ import annotations

import torch

from .env import Episodes

WIDTH, BUDGET = 5, 6


@torch.no_grad()
def best_next(env: Episodes, start: torch.Tensor, idx=None, width=WIDTH, budget=BUDGET, chunk=4096) -> torch.Tensor:
    """start: N x K masks (already asked). Returns N actions in [0, K] (K = stop)."""
    idx = torch.arange(env.N) if idx is None else torch.as_tensor(idx)
    out = []
    for s in range(0, len(idx), chunk):
        out.append(_search(env, start[s:s + chunk], idx[s:s + chunk], width, budget))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.long)


def _search(env, start, idx, width, budget):
    N, K = start.shape
    avail = env.available if env.available is not None else torch.ones(K, dtype=torch.bool)
    pow2 = (2 ** torch.arange(K, dtype=torch.float64))
    beams = start.unsqueeze(1).clone()                    # N x 1 x K
    first = torch.full((N, 1), K, dtype=torch.long)       # first action taken from the start (K = none yet)
    best = env.objective(start, idx)                      # stopping now
    best_first = torch.full((N,), K, dtype=torch.long)
    used = start.sum(1)
    for depth in range(budget):
        W = beams.shape[1]
        cand = beams.unsqueeze(2).repeat(1, 1, K, 1)       # N x W x K x K
        eye = torch.eye(K)
        cand = torch.maximum(cand, eye.view(1, 1, K, K))
        valid = (beams == 0) & avail.view(1, 1, K)        # N x W x K (action k unasked)
        valid &= ((used + depth) < budget).view(N, 1, 1)
        cf = torch.where(first.unsqueeze(2) == K, torch.arange(K).view(1, 1, K), first.unsqueeze(2))
        cand = cand.view(N, W * K, K)
        cf = cf.reshape(N, W * K)
        valid = valid.reshape(N, W * K)
        score = env.objective(cand, idx)                  # N x (W*K)
        score = torch.where(valid, score, torch.full_like(score, -1e9))
        key = (cand.double() * pow2).sum(-1)
        order = torch.argsort(score.double() * 1e6 - key * 1e-9, dim=1, descending=True)
        score_s = score.gather(1, order)
        key_s = key.gather(1, order)
        dup = torch.zeros_like(score_s, dtype=torch.bool)
        dup[:, 1:] = (key_s[:, 1:] == key_s[:, :-1])
        score_s = torch.where(dup, torch.full_like(score_s, -1e9), score_s)
        top = torch.topk(score_s, min(width, score_s.shape[1]), dim=1)
        sel = order.gather(1, top.indices)
        ok = top.values > -1e8
        if not ok.any():
            break
        beams = cand.gather(1, sel.unsqueeze(-1).expand(-1, -1, K))
        first = cf.gather(1, sel)
        better = top.values[:, 0] > best
        best = torch.where(better, top.values[:, 0], best)
        best_first = torch.where(better, first[:, 0], best_first)
        beams = torch.where(ok.unsqueeze(-1), beams, beams[:, :1].expand_as(beams))
    return best_first
