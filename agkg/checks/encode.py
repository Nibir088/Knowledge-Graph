"""Turn a check's answer into a feature block phi_k(x). An unasked check is the zero vector, so its
contribution is exactly 0; an asked check always has one active entry (a bin, a category, or the missing slot).

num  quantile bins fitted on training rows (up to N_BINS) + missing slot
cat  categories seen >= MIN_COUNT times on training rows + other + missing slot
vec  the vector itself + missing slot
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_BINS, MIN_COUNT = 8, 20


@dataclass
class Encoder:
    kind: str
    edges: np.ndarray = field(default=None)
    cats: list = field(default=None)
    dim_vec: int = 0

    @property
    def dim(self) -> int:
        if self.kind == "num":
            return len(self.edges) + 1 + 1
        if self.kind == "cat":
            return len(self.cats) + 1 + 1
        return self.dim_vec + 1

    def labels(self) -> list[str]:
        """Human-readable name of each slot (for explanations)."""
        if self.kind == "num":
            e = [f"{x:.4g}" for x in self.edges]
            b = [f"< {e[0]}"] + [f"{e[i]}-{e[i + 1]}" for i in range(len(e) - 1)] + [f">= {e[-1]}"] if len(e) else ["all"]
            return b + ["missing"]
        if self.kind == "cat":
            return list(self.cats) + ["other", "missing"]
        return [f"p{i}" for i in range(self.dim_vec)] + ["missing"]

    def fit(self, values, missing):
        if self.kind == "num":
            v = np.asarray(values, float)[~missing]
            q = np.unique(np.nanquantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1])) if len(v) else np.array([])
            self.edges = q
        elif self.kind == "cat":
            v, c = np.unique(np.asarray(values, dtype=str)[~missing], return_counts=True)
            self.cats = [x for x, n in sorted(zip(v, c), key=lambda t: -t[1]) if n >= MIN_COUNT]
        else:
            self.dim_vec = np.asarray(values).shape[1]
        return self

    def slot(self, values, missing) -> np.ndarray:
        """Index of the active slot (num / cat)."""
        n = len(missing)
        if self.kind == "num":
            s = np.searchsorted(self.edges, np.asarray(values, float), side="right")
        else:
            idx = {c: i for i, c in enumerate(self.cats)}
            s = np.array([idx.get(x, len(self.cats)) for x in np.asarray(values, dtype=str)])
        s = np.where(missing, self.dim - 1, s)
        return s.astype(np.int64) if n else np.zeros(0, np.int64)

    def transform(self, values, missing) -> np.ndarray:
        n = len(missing)
        out = np.zeros((n, self.dim), np.float32)
        if self.kind == "vec":
            v = np.nan_to_num(np.asarray(values, np.float32))
            out[:, :-1] = np.where(missing[:, None], 0, v)
            out[:, -1] = missing
        else:
            out[np.arange(n), self.slot(values, missing)] = 1.0
        return out
