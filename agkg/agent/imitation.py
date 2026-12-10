"""Policy network trained to copy the oracle, with DAgger.

State encoding (order-invariant over the asked checks, as in Shim et al.): current log p (C), entropy, asked
mask (K), the asked checks' contributions (K x C, zero when unasked: a set encoding), cost spent, field type
(embedding). Output: K + 1 logits (ask k, or STOP = K); asked / unavailable checks are masked out.
DAgger: roll out the learned policy, have the oracle label every state it reaches, retrain on the union.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import SEED
from . import oracle
from .env import Episodes


class Policy(nn.Module):
    def __init__(self, K, C, n_types, h=128):
        super().__init__()
        self.K, self.C = K, C
        self.type_emb = nn.Embedding(max(n_types, 1), 8)
        d = C + 1 + K + K * C + 1 + 8
        self.body = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.pi = nn.Linear(h, K + 1)
        self.v = nn.Linear(h, 1)

    def encode(self, env: Episodes, mask, idx):
        lg = env.logits(mask, idx)
        lp = torch.log_softmax(lg, -1)
        ent = -(lp.exp() * lp).sum(-1, keepdim=True)
        contrib = (mask.unsqueeze(-1) * env.ck[idx]).flatten(1)
        spent = (mask * env.cost).sum(-1, keepdim=True) / 10
        t = self.type_emb(env.types[idx].clamp(max=self.type_emb.num_embeddings - 1))
        return torch.cat([lp, ent, mask, contrib, spent, t], -1)

    def forward(self, env, mask, idx, budget):
        h = self.body(self.encode(env, mask, idx))
        logits = self.pi(h)
        avail = env.available if env.available is not None else torch.ones(env.K, dtype=torch.bool)
        bad = (mask > 0) | ~avail.view(1, -1) | (mask.sum(-1, keepdim=True) >= budget)
        logits = torch.cat([logits[:, :-1].masked_fill(bad, -1e9), logits[:, -1:]], -1)
        return logits, self.v(h).squeeze(-1)


@torch.no_grad()
def rollout(policy, env: Episodes, budget=oracle.BUDGET, idx=None, sample=False):
    """Run the policy from no checks; returns final masks and the visited (mask, idx) states."""
    idx = torch.arange(env.N) if idx is None else torch.as_tensor(idx)
    mask = torch.zeros(len(idx), env.K)
    alive = torch.ones(len(idx), dtype=torch.bool)
    states = []
    for _ in range(budget + 1):
        if not alive.any():
            break
        a_idx = torch.nonzero(alive).squeeze(1)
        states.append((mask[a_idx].clone(), idx[a_idx]))
        lg, _ = policy(env, mask[a_idx], idx[a_idx], budget)
        act = torch.distributions.Categorical(logits=lg).sample() if sample else lg.argmax(-1)
        stop = act == env.K
        go = a_idx[~stop]
        mask[go, act[~stop]] = 1
        alive[a_idx[stop]] = False
    return mask, states


def oracle_states(env: Episodes, budget, idx=None):
    """States along the oracle's own path from no checks, each labelled with the oracle action."""
    idx = torch.arange(env.N) if idx is None else torch.as_tensor(idx)
    mask = torch.zeros(len(idx), env.K)
    alive = torch.ones(len(idx), dtype=torch.bool)
    S, I, A = [], [], []
    for _ in range(budget + 1):
        if not alive.any():
            break
        a = torch.nonzero(alive).squeeze(1)
        act = oracle.best_next(env, mask[a], idx[a], budget=budget)
        S.append(mask[a].clone()), I.append(idx[a]), A.append(act)
        go = act != env.K
        mask[a[go], act[go]] = 1
        alive[a[~go]] = False
    return torch.cat(S), torch.cat(I), torch.cat(A)


def train_policy(policy, env, S, I, A, budget, epochs=30, bs=2048, lr=2e-3):
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n = len(A)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, n, bs):
            j = perm[k:k + bs]
            lg, _ = policy(env, S[j], I[j], budget)
            loss = nn.functional.cross_entropy(lg, A[j])
            opt.zero_grad(), loss.backward(), opt.step()
    return policy


def imitation(env: Episodes, n_types: int, budget=oracle.BUDGET, dagger_rounds=3, seed=SEED, log=print):
    torch.manual_seed(seed)
    C = env.base.shape[1]
    pol = Policy(env.K, C, n_types)
    S, I, A = oracle_states(env, budget)
    log(f"  oracle: {len(A):,} labelled states; STOP share {(A == env.K).float().mean():.1%}")
    train_policy(pol, env, S, I, A, budget)
    for r in range(dagger_rounds):
        _, visited = rollout(pol, env, budget)
        Sm = torch.cat([s for s, _ in visited])
        Im = torch.cat([i for _, i in visited])
        Am = oracle.best_next(env, Sm, Im, budget=budget)
        S, I, A = torch.cat([S, Sm]), torch.cat([I, Im]), torch.cat([A, Am])
        train_policy(pol, env, S, I, A, budget, epochs=15)
        agree = (pol(env, Sm, Im, budget)[0].argmax(-1) == Am).float().mean().item()
        log(f"  DAgger round {r + 1}: {len(A):,} states, policy agrees with oracle on {agree:.1%} of visited")
    return pol
