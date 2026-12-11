"""Step 2a: network statistics for each training field-year (the information an agent can collect).

Labels: the agent may read the TRUE labels of OTHER TRAINING field-years of the SAME YEAR only.
  never: the field's own label; any label of another year; any validation / test label.

Blocks (one row per training field-year), partners as in context.py:
  path       hop 1          hop 2           hop 3
  adjacency  adjacent       adjacent_2      adjacent_3      (rings: exactly 1 / 2 / 3 boundary steps away)
  water      place_of_use   same_right      same_source     (same place of use / water right / diversion point)
  area       huc12          huc10
  delivery   delivery                                       (same canal delivery area)
  facts      water_facts    catchment                       (the field's own water-right and catchment facts)
A label block = label shares of the partners (count of class c / labelled partners) + log(1 + number labelled)
+ a flag "no labelled partner", so a model can tell "no evidence" from "evidence for nothing".
PREREQ: the agent may look at a hop only after the hop before it on the same path.
"""
from __future__ import annotations

import numpy as np

from .context import Context, group_mean, pair_mean

LABEL_BLOCKS = ["adjacent", "adjacent_2", "adjacent_3", "place_of_use", "same_right", "same_source",
                "delivery", "huc12", "huc10"]
FACT_BLOCKS = ["water_facts", "catchment"]
BLOCKS = LABEL_BLOCKS + FACT_BLOCKS
PREREQ = {"adjacent_2": "adjacent", "adjacent_3": "adjacent_2", "same_right": "place_of_use",
          "same_source": "same_right", "huc10": "huc12"}
HOP1 = [b for b in BLOCKS if b not in PREREQ]
CHAINS = {"adjacency": ["adjacent", "adjacent_2", "adjacent_3"], "water": ["place_of_use", "same_right", "same_source"],
          "area": ["huc12", "huc10"]}

_PARTNERS = {}


def partners(ctx: Context):
    """the partner lists of every label block (computed once per Context)."""
    if id(ctx) not in _PARTNERS:
        rings = ctx.adjacency_rings(3)
        p = {"adjacent": ("pairs", rings[1]), "adjacent_2": ("pairs", rings[2]), "adjacent_3": ("pairs", rings[3])}
        p.update({k: ("groups", v) for k, v in ctx.groups().items()})
        _PARTNERS[id(ctx)] = p
        print("[evidence] partners per field-year (mean): " +
              ", ".join(f"{k} {(len(v[0]) / ctx.N if t == 'pairs' else 0):.1f}" for k, (t, v) in p.items() if t == "pairs"))
    return _PARTNERS[id(ctx)]


def label_shares(ctx: Context, y_visible: np.ndarray, C: int) -> dict:
    """y_visible: class index for field-years whose label may be read (other training fields), else -1."""
    N = ctx.N
    Z = np.zeros((N, C + 1))
    ok = y_visible >= 0
    Z[ok, y_visible[ok]] = 1
    Z[:, C] = ok                                  # last column counts the labelled partners
    res = {}
    for k, (kind, v) in partners(ctx).items():
        m, n = pair_mean(*v, Z, N) if kind == "pairs" else group_mean(*v, Z, N)
        lab_n = m[:, C] * n                       # labelled partners
        shares = np.where(lab_n[:, None] > 0, m[:, :C] * n[:, None] / np.maximum(lab_n, 1)[:, None], 0.0)
        res[k] = (shares.astype(np.float32), lab_n.astype(np.float32))
    return res


def block_matrix(name, shares: dict, facts: dict) -> np.ndarray:
    if name in shares:
        s, n = shares[name]
        return np.c_[s, np.log1p(n), n == 0].astype(np.float32)
    return facts[name]
