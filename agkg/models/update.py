"""Masked additive update model (one per task), trained once and then frozen.

    logit p(v) = logit p0(v) + sum_{k asked} g_k(x_k) + sum_{(a,b) both asked} g_ab(x_a, x_b)

g_k(x) = phi_k(x) W_k: a per-bin (num), per-category (cat) or linear (vec) push on every class logit. Pairwise
terms (e.g. priority x supply) are per-bin-pair pushes, active only when both checks are asked. There is no bias:
with no checks asked the model returns p0 exactly. Training masks each row's checks at a random rate in [0, 1],
so the model works with any subset the agent asks. Each asked check's contribution is exact (a pair term is
split equally between its two checks).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..checks.registry import REGISTRY
from ..config import SEED

PAIRS = [("senior_priority", "basin_supply"), ("source_type", "basin_supply"),
         ("senior_priority", "upstream_storage"), ("source_type", "precip_pct"), ("last_label", "basin_supply")]


class UpdateModel(nn.Module):
    def __init__(self, names: list[str], dims: list[int], C: int, pairs=None):
        super().__init__()
        self.names, self.dims, self.C = list(names), list(dims), C
        idx = {n: i for i, n in enumerate(names)}
        self.pairs = [(idx[a], idx[b]) for a, b in (pairs or PAIRS) if a in idx and b in idx
                      and REGISTRY[a].kind != "vec" and REGISTRY[b].kind != "vec"]
        self.W = nn.ParameterList([nn.Parameter(torch.zeros(d, C)) for d in dims])
        self.P = nn.ParameterList([nn.Parameter(torch.zeros(dims[a] * dims[b], C)) for a, b in self.pairs])

    @property
    def K(self):
        return len(self.names)

    def parts(self, phis: list[torch.Tensor]):
        """Per-check contributions (N x K x C) and per-pair contributions (N x P x C)."""
        ck = torch.stack([phis[k] @ self.W[k] for k in range(self.K)], 1)
        if self.pairs:
            cp = torch.stack([(phis[a][:, :, None] * phis[b][:, None, :]).flatten(1) @ self.P[p]
                              for p, (a, b) in enumerate(self.pairs)], 1)
        else:
            cp = torch.zeros(ck.shape[0], 0, self.C)
        return ck, cp

    def combine(self, base, ck, cp, mask):
        out = base + (mask[:, :, None] * ck).sum(1)
        for p, (a, b) in enumerate(self.pairs):
            out = out + (mask[:, a] * mask[:, b])[:, None] * cp[:, p]
        return out

    def forward(self, base, phis, mask):
        ck, cp = self.parts(phis)
        return self.combine(base, ck, cp, mask)

    def attributions(self, ck, cp, mask) -> torch.Tensor:
        """N x K x C exact contributions of the asked checks (pair terms split half / half)."""
        a = mask[:, :, None] * ck
        for p, (i, j) in enumerate(self.pairs):
            both = (mask[:, i] * mask[:, j])[:, None] * cp[:, p] / 2
            a[:, i] += both
            a[:, j] += both
        return a


def train_update(names, dims, C, base, phis, y, rows_tr, rows_va, l2=1e-3, epochs=60, bs=4096, lr=0.03, seed=SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = UpdateModel(names, dims, C)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    B = torch.tensor(base, dtype=torch.float32)
    PH = [torch.tensor(p) for p in phis]
    Y = torch.tensor(y)
    tr, va = np.flatnonzero(rows_tr), np.flatnonzero(rows_va)
    K = len(names)
    va_mask = torch.tensor((rng.random((len(va), K)) < rng.random((len(va), 1))).astype(np.float32))
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for k in range(0, len(perm), bs):
            i = torch.tensor(perm[k:k + bs])
            q = torch.rand(len(i), 1)
            mask = (torch.rand(len(i), K) < q).float()
            out = m(B[i], [p[i] for p in PH], mask)
            reg = sum((w ** 2).sum() for w in m.W) + sum((w ** 2).sum() for w in m.P)
            loss = nn.functional.cross_entropy(out, Y[i]) + l2 * reg / max(len(tr), 1) * 100
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            j = torch.tensor(va)
            vl = nn.functional.cross_entropy(m(B[j], [p[j] for p in PH], va_mask), Y[j]).item() if len(va) else 0
        if vl < best - 1e-5:
            best, state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    if state:
        m.load_state_dict(state)
    m.eval()
    return m


@torch.no_grad()
def contributions(m: UpdateModel, phis, chunk=65536):
    """Cached contributions for every row: ck (N x K x C), cp (N x P x C) as numpy float32."""
    n = len(phis[0])
    cks, cps = [], []
    for k in range(0, n, chunk):
        ck, cp = m.parts([torch.tensor(p[k:k + chunk]) for p in phis])
        cks.append(ck.numpy()), cps.append(cp.numpy())
    return np.concatenate(cks), np.concatenate(cps)
