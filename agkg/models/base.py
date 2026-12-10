"""Per-task base model p0 = softmax(f(z_v)) on the field-year embeddings (AlphaEarth + TESSERA means).

- MLP (d -> 256 -> C), trained on the train split, early stopping on validation loss.
- Training rows get out-of-fold logits (K folds grouped by HUC12), so the update model and the agent never see
  in-sample (overconfident) p0.
- Temperature scaling on the validation split (2024).
- No embeddings at all -> the class prior (a warning; everything downstream still runs).
writes <work>/models/base_<task>.pt and <work>/base_logits_<task>.npy (row order = fields.parquet)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..config import SEED

FOLDS = 5


def embedding_matrix(emb: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [c for c in emb.columns if c.startswith(("aef_", "tes_"))]
    X = emb[cols].to_numpy(np.float32)
    flags = []
    for src in ("aef_", "tes_"):
        cs = [i for i, c in enumerate(cols) if c.startswith(src)]
        if cs:
            flags.append(np.isnan(X[:, cs[0]]).astype(np.float32)[:, None])
    X = np.nan_to_num(X)
    return (np.hstack([X] + flags) if flags else X), cols


class MLP(nn.Module):
    def __init__(self, d, c, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(h, c))

    def forward(self, x):
        return self.net(x)


def fit_mlp(X, y, Xv, yv, C, epochs=100, patience=6, bs=1024, seed=SEED):
    torch.manual_seed(seed)
    m = MLP(X.shape[1], C)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    X, y = torch.tensor(X), torch.tensor(y)
    Xv, yv = torch.tensor(Xv), torch.tensor(yv)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(X))
        for k in range(0, len(X), bs):
            i = perm[k:k + bs]
            loss = nn.functional.cross_entropy(m(X[i]), y[i])
            opt.zero_grad(), loss.backward(), opt.step()
        m.eval()
        with torch.no_grad():
            vl = nn.functional.cross_entropy(m(Xv), yv).item() if len(Xv) else 0.0
        if vl < best - 1e-4:
            best, state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if state:
        m.load_state_dict(state)
    m.eval()
    return m


def predict(m, X) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([m(torch.tensor(X[k:k + 65536])) for k in range(0, len(X), 65536)]).numpy() \
            if len(X) else np.zeros((0, m.net[-1].out_features), np.float32)


def fit_temperature(logits, y) -> float:
    if len(y) == 0:
        return 1.0
    L, Y = torch.tensor(logits, dtype=torch.float64), torch.tensor(y)
    logt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(L / logt.exp(), Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logt.detach().exp())


def fold_of(huc12: pd.Series) -> np.ndarray:
    return huc12.fillna("").map(lambda h: int(hashlib.md5(h.encode()).hexdigest()[:6], 16) % FOLDS).values


def train_base(task: str, C: int, fields: pd.DataFrame, emb: pd.DataFrame | None, work: Path) -> dict:
    y = fields[f"label_{task}"].values
    tr = (fields["split"].values == "train") & (y >= 0)
    va = (fields["split"].values == "val") & (y >= 0)
    if emb is None or not any(c.startswith(("aef_", "tes_")) for c in emb.columns):
        prior = np.bincount(y[tr], minlength=C) + 1.0
        logits = np.tile(np.log(prior / prior.sum()), (len(fields), 1)).astype(np.float32)
        print(f"[base {task}] WARNING: no embeddings; p0 = class prior")
        np.save(work / f"base_logits_{task}.npy", logits)
        return {"task": task, "T": 1.0, "prior_only": True}
    E = emb.set_index("id").reindex(fields["id"]).reset_index()
    X, cols = embedding_matrix(E)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = ((X - mu) / sd).astype(np.float32)
    logits = np.zeros((len(fields), C), np.float32)
    folds = fold_of(fields["huc12"])
    for k in range(FOLDS):  # out-of-fold logits for the training rows
        fit = tr & (folds != k)
        hold = tr & (folds == k)
        if hold.sum() == 0 or fit.sum() == 0:
            continue
        m = fit_mlp(X[fit], y[fit], X[va], y[va], C, seed=SEED + k)
        logits[hold] = predict(m, X[hold])
    m = fit_mlp(X[tr], y[tr], X[va], y[va], C)
    rest = ~tr
    logits[rest] = predict(m, X[rest])
    T = fit_temperature(logits[va], y[va])
    logits = (logits / T).astype(np.float32)
    (work / "models").mkdir(exist_ok=True)
    torch.save({"state": m.state_dict(), "mu": mu, "sd": sd, "cols": cols, "T": T, "C": C, "d": X.shape[1]},
               work / "models" / f"base_{task}.pt")
    np.save(work / f"base_logits_{task}.npy", logits)
    return {"task": task, "T": T, "prior_only": False}
