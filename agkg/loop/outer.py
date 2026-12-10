"""Prediction system with the outer loop (neighbour-prediction rounds).

Round 0: neighbour / same-right / cross-task checks read the base predictions; the agent asks checks for the
gated fields (base p0 uncertain); the frozen update model gives p. Later rounds: recompute those checks from the
current predictions and re-run only fields whose inputs changed; stop at < 0.5% flips or MAX_ROUNDS.
Guard: a label that only the neighbour checks flip (removing their contribution restores the label without
them) keeps the label without them.
Network with missing labels (--transductive): neighbour checks read the observed labels where the training
mask holds them, predictions elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..checks.registry import REGISTRY
from ..config import TASKS
from ..models.features import blocks
from ..agent.env import Episodes, check_costs, uncertain

ORDER = ("crop", "fallow", "irrigation")    # crop first: its predictions feed pred_crop
MAX_ROUNDS, MIN_FLIPS = 3, 0.005
NEIGHBOUR = {"neighbour_pred", "same_right_pred"}


@dataclass
class TaskModel:
    task: str
    names: list
    enc: dict
    model: object          # UpdateModel
    base: np.ndarray       # N x C logits (calibrated; out-of-fold on train rows)
    static_phi: dict = field(default_factory=dict)


def softmax(x):
    return torch.softmax(torch.as_tensor(x), -1).numpy()


class System:
    def __init__(self, fields, ctx, checks, tms: dict, types: np.ndarray):
        self.f, self.ctx, self.checks, self.tms, self.types = fields, ctx, checks, tms, types
        for t, tm in tms.items():
            st = [n for n in tm.names if not REGISTRY[n].dynamic]
            tm.static_phi = dict(zip(st, blocks(st, t, tm.enc, checks)))

    def phis(self, task, probs, observed=None):
        tm = self.tms[task]
        dyn = [n for n in tm.names if REGISTRY[n].dynamic]
        d = dict(zip(dyn, blocks(dyn, task, tm.enc, self.checks, self.ctx, probs, observed))) if dyn else {}
        return [tm.static_phi[n] if n in tm.static_phi else d[n] for n in tm.names]

    def episodes(self, task, probs, rows, lam=0.0, observed=None, available=None) -> Episodes:
        tm = self.tms[task]
        ph = self.phis(task, probs, observed)
        with torch.no_grad():
            ck, cp = tm.model.parts([torch.tensor(p[rows]) for p in ph])
        y = torch.as_tensor(self.f[f"label_{task}"].values[rows], dtype=torch.long)
        return Episodes(tm.names, torch.tensor(tm.base[rows]), ck, cp, tm.model.pairs, y,
                        torch.as_tensor(self.types[rows], dtype=torch.long), np.asarray(rows),
                        check_costs(tm.names), lam, available)

    def run(self, policies: dict, gate="uncertain", rounds=MAX_ROUNDS, observed=None, guard=True,
            available: dict | None = None, log=print):
        """policies: task -> policy. Returns per task: probs, masks, attributions (N x K x C), rounds log."""
        N = len(self.f)
        probs = {t: softmax(tm.base) for t, tm in self.tms.items()}
        masks = {t: np.zeros((N, len(tm.names)), np.float32) for t, tm in self.tms.items()}
        attr = {t: np.zeros((N, len(tm.names), len(TASKS[t].classes)), np.float32) for t, tm in self.tms.items()}
        gates = {t: (uncertain(tm.base) if gate == "uncertain" else np.ones(N, bool)) for t, tm in self.tms.items()}
        prev_dyn = {}
        hist = []
        for r in range(rounds):
            flips = 0
            for t in [x for x in ORDER if x in self.tms]:
                tm = self.tms[t]
                dyn = [k for k, n in enumerate(tm.names) if REGISTRY[n].dynamic]
                if r == 0:
                    rows = np.flatnonzero(gates[t])
                else:
                    ph = self.phis(t, probs, observed)
                    cur = np.hstack([ph[k] for k in dyn]) if dyn else np.zeros((N, 0))
                    changed = np.abs(cur - prev_dyn[t]).max(1) > 1e-6 if dyn else np.zeros(N, bool)
                    rows = np.flatnonzero(gates[t] & changed)
                if dyn:
                    ph = self.phis(t, probs, observed)
                    prev_dyn[t] = np.hstack([ph[k] for k in dyn])
                if len(rows) == 0:
                    continue
                av = available.get(t) if available else None
                env = self.episodes(t, probs, rows, observed=observed, available=av)
                pol = policies[t]
                m = pol.masks(env)
                with torch.no_grad():
                    lg = env.logits(m)
                    if guard:
                        nb = torch.tensor([n in NEIGHBOUR for n in tm.names], dtype=torch.float32)
                        lg_wo = env.logits(m * (1 - nb))
                        p0 = env.base.argmax(-1)
                        only_nb = (lg.argmax(-1) != lg_wo.argmax(-1)) & (lg_wo.argmax(-1) == p0)
                        lg = torch.where(only_nb.unsqueeze(-1), lg_wo, lg)
                        m = torch.where(only_nb.unsqueeze(-1), m * (1 - nb), m)
                    a = tm.model.attributions(env.ck, env.cp, m)
                newp = torch.softmax(lg, -1).numpy()
                flips += int((newp.argmax(1) != probs[t][rows].argmax(1)).sum())
                probs[t][rows], masks[t][rows], attr[t][rows] = newp, m.numpy(), a.numpy()
            share = flips / max(N * len(self.tms), 1)
            hist.append({"round": r, "flips": flips, "flip_share": share})
            log(f"  round {r}: {flips:,} label flips ({share:.2%})")
            if r > 0 and share < MIN_FLIPS:
                break
        return probs, masks, attr, hist
