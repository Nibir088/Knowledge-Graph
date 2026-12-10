"""Baselines written to predictions/<name>.npz (scored by `evaluate` with the agent methods).

  last_year     last year's label of the same field (previous_year, IoU >= 0.9); p0 where there is none
  flat          one model on embeddings + every static check (one-hot, as the update model sees them). Gradient
                boosting (LightGBM) if installed, else an MLP
  cs            Correct & Smooth (Huang et al. 2021) on ADJACENT_TO from p0; labelled nodes = training rows
                (inductive) or the observed labels (network with missing labels)
  rgcn          relational GCN, plain torch: ADJACENT_TO, PREVIOUS_YEAR (earlier year only; not with --temporal
                off), shared water right / delivery area this year (mean over the group). Inputs: embeddings + static checks; loss on training rows
Base, all-checks, random and fixed order come from `predict`; the LLM planner from `llm`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..config import SEED, TASKS
from ..models.base import embedding_matrix, fit_mlp, fit_temperature, predict


def _softmax(x):
    return torch.softmax(torch.as_tensor(x, dtype=torch.float32), -1).numpy()


def static_features(w, t) -> np.ndarray:
    """One-hot blocks of every static check of task t, with the update model's encoders."""
    from ..checks.registry import REGISTRY
    from ..models.features import blocks
    tm = w.task_models()[t]
    st = [n for n in tm.names if not REGISTRY[n].dynamic]
    b = blocks(st, t, tm.enc, w.checks())
    return np.hstack(b) if b else np.zeros((len(w.fields), 0), np.float32)


def embeddings(w) -> np.ndarray:
    emb = pd.read_parquet(w.p("embeddings.parquet")).set_index("id").reindex(w.fields["id"]).reset_index()
    X, _ = embedding_matrix(emb)
    return X


def _standardise(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


def last_year(w, t):
    f = w.fields
    lab = f.set_index("id")[f"label_{t}"]
    prev = f["prev_id"].map(lab).fillna(-1).astype(int).values
    P = _softmax(w.base(t))
    C = P.shape[1]
    ok = prev >= 0
    P[ok] = 0.02 / C
    P[ok, prev[ok]] += 0.98
    return P


def flat(w, t):
    f = w.fields
    y = f[f"label_{t}"].values
    tr = (f["split"].values == "train") & (y >= 0)
    va = (f["split"].values == "val") & (y >= 0)
    X = np.hstack([embeddings(w), static_features(w, t)])
    X = _standardise(X, tr)
    C = len(TASKS[t].classes)
    try:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                               colsample_bytree=0.5, random_state=SEED, verbose=-1)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(30, verbose=False)])
        P = np.zeros((len(f), C), np.float32)
        P[:, m.classes_] = m.predict_proba(X)
        return P, "lightgbm"
    except ImportError:
        m = fit_mlp(X[tr], y[tr], X[va], y[va], C)
        lg = predict(m, X)
        T = fit_temperature(lg[va], y[va])
        return _softmax(lg / T), "mlp"


def _norm_adj(i, j, n):
    deg = np.bincount(i, minlength=n).astype(np.float32)
    d = 1 / np.sqrt(np.maximum(deg, 1))
    v = torch.tensor(d[i] * d[j], dtype=torch.float32)
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([i, j])), v, (n, n)).coalesce()


def correct_smooth(w, t, labelled, a1=0.8, a2=0.6, iters=50, scale=1.0):
    f = w.fields
    ctx = w.ctx()
    y = f[f"label_{t}"].values
    P0 = _softmax(w.base(t))
    n, C = P0.shape
    S = _norm_adj(ctx.adj_i, ctx.adj_j, n)
    L = labelled & (y >= 0)
    Y = np.zeros_like(P0)
    Y[L] = np.eye(C)[y[L]]
    E0 = torch.tensor(np.where(L[:, None], Y - P0, 0), dtype=torch.float32)
    E = E0.clone()
    for _ in range(iters):           # correct: spread the residuals of labelled nodes
        E = (1 - a1) * E0 + a1 * torch.sparse.mm(S, E)
    sig = E0[torch.tensor(L)].abs().sum(1).mean() if L.any() else torch.tensor(0.0)
    norm = E.abs().sum(1, keepdim=True).clamp(min=1e-9)
    Pc = torch.tensor(P0) + scale * sig * E / norm
    Pc[torch.tensor(L)] = torch.tensor(Y[L])
    G0 = Pc.clamp(min=0)
    G = G0.clone()
    for _ in range(iters):           # smooth
        G = (1 - a2) * G0 + a2 * torch.sparse.mm(S, G)
    G = G.clamp(min=1e-6)
    return (G / G.sum(1, keepdim=True)).numpy()


class RGCN(nn.Module):
    def __init__(self, d, C, R, h=64, drop=0.2):
        super().__init__()
        self.inp = nn.Linear(d, h)
        self.l1 = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(R + 1)])
        self.l2 = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(R + 1)])
        self.out = nn.Linear(h, C)
        self.drop = nn.Dropout(drop)

    def layer(self, H, A, lins):
        out = lins[0](H)
        for r, a in enumerate(A):
            out = out + a(lins[r + 1](H))
        return torch.relu(out)

    def forward(self, X, A):
        H = self.drop(torch.relu(self.inp(X)))
        H = self.drop(self.layer(H, A, self.l1))
        H = self.drop(self.layer(H, A, self.l2))
        return self.out(H)


def _mean_op(i, j, n):
    deg = np.bincount(i, minlength=n).astype(np.float32)
    v = torch.tensor(1 / np.maximum(deg[i], 1), dtype=torch.float32)
    M = torch.sparse_coo_tensor(torch.tensor(np.vstack([i, j])), v, (n, n)).coalesce()
    return lambda H: torch.sparse.mm(M, H)


def _group_op(rows, groups, n):
    codes, gi = np.unique(groups, return_inverse=True)
    m = len(codes)
    G = torch.sparse_coo_tensor(torch.tensor(np.vstack([rows, gi])), torch.ones(len(rows)), (n, m)).coalesce()
    gs = np.bincount(gi, minlength=m).astype(np.float32)
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    Gt = torch.sparse_coo_tensor(torch.tensor(np.vstack([gi, rows])), torch.tensor(1 / gs[gi]), (m, n)).coalesce()
    dn = torch.tensor(1 / np.maximum(deg, 1)).unsqueeze(1)
    return lambda H: dn * torch.sparse.mm(G, torch.sparse.mm(Gt, H))


def relations(w):
    f, ctx = w.fields, w.ctx()
    n = len(f)
    row = pd.Series(np.arange(n), index=f["id"].values)
    A = [_mean_op(ctx.adj_i, ctx.adj_j, n)]
    if w.temporal:
        pv = f["prev_id"].map(row)
        ok = pv.notna().values
        a, b = np.flatnonzero(ok), pv[ok].astype(int).values
        A += [_mean_op(a, b, n)]      # a field reads its earlier year only (no future imagery)
    g = ctx.groups[ctx.groups["id"].isin(row.index)]
    if len(g):
        r = row.loc[g["id"]].values
        A.append(_group_op(r, g["group"].astype(str).values + "|" + f["year"].values[r].astype(str), n))  # same year
    return A


def rgcn(w, t, epochs=120, patience=4, lr=5e-3, every=5):
    torch.manual_seed(SEED)
    f = w.fields
    y = f[f"label_{t}"].values
    tr = (f["split"].values == "train") & (y >= 0)
    va = (f["split"].values == "val") & (y >= 0)
    X = torch.tensor(_standardise(np.hstack([embeddings(w), static_features(w, t)]), tr))
    A = relations(w)
    C = len(TASKS[t].classes)
    m = RGCN(X.shape[1], C, len(A))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    Y = torch.tensor(np.maximum(y, 0))
    itr, iva = torch.tensor(np.flatnonzero(tr)), torch.tensor(np.flatnonzero(va))
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        out = m(X, A)
        loss = nn.functional.cross_entropy(out[itr], Y[itr])
        opt.zero_grad(), loss.backward(), opt.step()
        if (ep + 1) % every:
            continue
        m.eval()
        with torch.no_grad():
            vl = nn.functional.cross_entropy(m(X, A)[iva], Y[iva]).item() if len(iva) else loss.item()
        if vl < best - 1e-4:
            best, state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if state:
        m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        lg = m(X, A).numpy()
    T = fit_temperature(lg[va], y[va]) if va.any() else 1.0
    return _softmax(lg / T)


def run_baselines(w, which=("last_year", "flat", "cs", "rgcn"), log=print):
    from ..pipeline import save_pred
    f = w.fields
    obs = w.observed
    labelled = obs if obs is not None else (f["split"].values == "train")
    out = {}
    if not w.temporal and "last_year" in which:
        log("[baselines] last_year skipped (--temporal off)")
        which = [x for x in which if x != "last_year"]
    for name in which:
        probs, masks = {}, {}
        for t in w.tasks:
            if name == "last_year":
                P = last_year(w, t)
            elif name == "flat":
                P, kind = flat(w, t)
                log(f"[baselines] flat {t}: {kind}")
            elif name == "cs":
                P = correct_smooth(w, t, labelled)
            elif name == "rgcn":
                P = rgcn(w, t)
            else:
                raise ValueError(name)
            probs[t] = P
            masks[t] = np.zeros((len(f), len(w.task_models()[t].names)), np.uint8)
        save_pred(w, f"bl_{name}", probs, masks)
        out[name] = probs
        log(f"[baselines] {name} written")
    return out
