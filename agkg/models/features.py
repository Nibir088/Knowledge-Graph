"""Feature blocks phi_k for one task: static checks from checks.parquet, dynamic checks from current predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..checks import library  # noqa: F401
from ..checks.encode import Encoder
from ..checks.registry import REGISTRY
from ..cache.precompute import column


def raw_values(name: str, task: str, checks: pd.DataFrame, ctx=None, probs=None, observed=None):
    c = REGISTRY[name]
    if c.dynamic:
        return c.fn(ctx, task, probs, observed)
    col = column(name, task)
    return checks[col].values, checks[col + "__missing"].values.astype(bool)


def fit_encoders(names, task, checks, fit_rows, ctx=None, probs=None) -> dict[str, Encoder]:
    enc = {}
    for n in names:
        v, m = raw_values(n, task, checks, ctx, probs)
        enc[n] = Encoder(REGISTRY[n].kind).fit(v[fit_rows], m[fit_rows])
    return enc


def blocks(names, task, enc, checks, ctx=None, probs=None, observed=None) -> list[np.ndarray]:
    out = []
    for n in names:
        v, m = raw_values(n, task, checks, ctx, probs, observed)
        out.append(enc[n].transform(v, m))
    return out


def answer_text(name, task, enc, checks, rows, ctx=None, probs=None) -> list[str]:
    """The answer of a check for some rows, as text (for explanations)."""
    v, m = raw_values(name, task, checks, ctx, probs)
    v, m = v[rows], m[rows]
    if REGISTRY[name].kind == "vec":
        return ["missing" if mi else ", ".join(f"{x:.2f}" for x in np.asarray(vi)) for vi, mi in zip(v, m)]
    return ["missing" if mi else (f"{float(vi):.4g}" if REGISTRY[name].kind == "num" else str(vi))
            for vi, mi in zip(v, m)]
