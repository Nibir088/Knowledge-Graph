"""Policy wrappers with one interface: masks(env) -> N x K asked-check masks."""
from __future__ import annotations

import torch

from .env import Episodes
from .imitation import rollout


class AllChecks:
    name = "all_checks"

    def masks(self, env: Episodes):
        m = torch.ones(env.N, env.K)
        return m * env.available.float() if env.available is not None else m


class NoChecks:
    name = "base"

    def masks(self, env: Episodes):
        return torch.zeros(env.N, env.K)


class RandomOrder:
    def __init__(self, budget, seed=0):
        self.budget, self.seed, self.name = budget, seed, f"random_{budget}"

    def masks(self, env: Episodes):
        g = torch.Generator().manual_seed(self.seed)
        r = torch.rand(env.N, env.K, generator=g)
        if env.available is not None:
            r = r.masked_fill(~env.available, 2.0)
        order = r.argsort(1)[:, :self.budget]
        m = torch.zeros(env.N, env.K)
        m.scatter_(1, order, 1.0)
        return m


class FixedOrder:
    """Cheapest checks first (tier, then name), the first `budget` of them."""
    def __init__(self, order: list[int], budget):
        self.order, self.budget, self.name = order, budget, f"fixed_{budget}"

    def masks(self, env: Episodes):
        m = torch.zeros(env.N, env.K)
        ks = [k for k in self.order if env.available is None or env.available[k]][:self.budget]
        m[:, ks] = 1
        return m


class Neural:
    def __init__(self, policy, budget, name):
        self.policy, self.budget, self.name = policy, budget, name

    def masks(self, env: Episodes):
        self.policy.eval()
        m, _ = rollout(self.policy, env, self.budget)
        return m


class GreedyPolicy:
    def __init__(self, greedy, name="greedy"):
        self.g, self.name = greedy, name

    def masks(self, env: Episodes):
        return self.g.masks(env)
