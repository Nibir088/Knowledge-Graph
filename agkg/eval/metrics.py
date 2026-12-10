"""Metrics per task: accuracy, macro-F1, log-loss, balanced accuracy, ECE, flip precision, conflict-case gains,
checks / cost per field; bootstrap over HUC8s for 95% intervals of differences between methods."""
from __future__ import annotations

import numpy as np


def accuracy(y, p):
    return float((p.argmax(1) == y).mean()) if len(y) else np.nan


def macro_f1(y, p, C):
    pred = p.argmax(1)
    f = []
    for c in range(C):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f)) if f else np.nan


def balanced_accuracy(y, p, C):
    pred = p.argmax(1)
    r = [((pred == c) & (y == c)).sum() / (y == c).sum() for c in range(C) if (y == c).sum()]
    return float(np.mean(r)) if r else np.nan


def log_loss(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()) if len(y) else np.nan


def ece(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def flip_precision(y, p_base, p):
    """Of the predictions the system changed, the share that became correct."""
    ch = p_base.argmax(1) != p.argmax(1)
    return float((p.argmax(1)[ch] == y[ch]).mean()) if ch.any() else np.nan, int(ch.sum())


def summary(y, p, p_base, masks, cost, C) -> dict:
    fp, n_flip = flip_precision(y, p_base, p)
    return {"n": int(len(y)), "accuracy": accuracy(y, p), "macro_f1": macro_f1(y, p, C),
            "balanced_acc": balanced_accuracy(y, p, C), "log_loss": log_loss(y, p), "ece": ece(y, p),
            "flip_precision": fp, "flips": n_flip,
            "checks_per_field": float(masks.sum(1).mean()) if len(masks) else 0.0,
            "cost_per_field": float((masks * cost).sum(1).mean()) if len(masks) else 0.0}


def bootstrap_diff(y, pa, pb, groups, B=1000, seed=0):
    """95% interval of accuracy(a) - accuracy(b), resampling HUC8s."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    u = np.unique(g)
    ca, cb = (pa.argmax(1) == y).astype(float), (pb.argmax(1) == y).astype(float)
    if len(u) < 2:
        d = ca.mean() - cb.mean()
        return float(d), np.nan, np.nan
    idx = {h: np.flatnonzero(g == h) for h in u}
    ds = []
    for _ in range(B):
        s = np.concatenate([idx[h] for h in rng.choice(u, len(u))])
        ds.append(ca[s].mean() - cb[s].mean())
    return float(ca.mean() - cb.mean()), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))
