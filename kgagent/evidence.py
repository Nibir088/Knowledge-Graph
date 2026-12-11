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

def partners(ctx: Context):
    """the partner lists of every label block (computed once per Context)."""
    if getattr(ctx, "_partners", None) is None:
        rings = ctx.adjacency_rings(3)
        p = {"adjacent": ("pairs", rings[1]), "adjacent_2": ("pairs", rings[2]), "adjacent_3": ("pairs", rings[3])}
        p.update({k: ("groups", v) for k, v in ctx.groups().items()})
        ctx._partners = p
        print("[evidence] partners per field-year (mean): " +
              ", ".join(f"{k} {(len(v[0]) / ctx.N if t == 'pairs' else 0):.1f}" for k, (t, v) in p.items() if t == "pairs"))
    return ctx._partners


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


def matched_shares(ctx: Context, y_visible: np.ndarray, p0: np.ndarray, C: int) -> dict:
    """like label_shares, but only partners whose AlphaEarth class p0 is the SAME as the field's own p0:
    "the labelled partners that AlphaEarth called the same as me: what are they really?" (AlphaEarth's errors
    cluster, so a labelled neighbour's correction is likely to be mine too)."""
    N = ctx.N
    Z = np.zeros((N, C + 1))
    ok = y_visible >= 0
    Z[ok, y_visible[ok]] = 1
    Z[:, C] = ok
    res = {}
    for k, (kind, v) in partners(ctx).items():
        if kind == "pairs":
            i, j = v
            same = p0[i] == p0[j]
            m, n = pair_mean(i[same], j[same], Z, N)
        else:
            r, key = v
            m, n = group_mean(r, np.asarray(key, dtype=object) + "|" + p0[r].astype(str), Z, N)
        lab_n = m[:, C] * n
        shares = np.where(lab_n[:, None] > 0, m[:, :C] * n[:, None] / np.maximum(lab_n, 1)[:, None], 0.0)
        res[k] = (shares.astype(np.float32), lab_n.astype(np.float32))
    return res


PARTNER_NOTE = {
    "true": "Partners' labels: TRUE labels of other training field-years of the same year.",
    "pred": "Partners' labels as at test: a field of fold j reads the PREDICTED class (out-of-fold AlphaEarth) of "
            "partners in its own fold j, and the TRUE label of partners in the other folds. Folds are split units "
            "(e.g. HUC8s), so this is the situation of a test field (test neighbours: predictions; training "
            "neighbours: labels).",
    "prob": "Partners give NO label: every partner gives its PREDICTED PROBABILITIES (out-of-fold AlphaEarth); a "
            "label block = mean predicted probabilities of the partners + log(1 + number of partners) + no-partner flag. "
            "True labels are used only as the target (decision model) and in the reward (agent).",
}


def prob_shares(ctx: Context, P: np.ndarray) -> dict:
    """for every label block: mean predicted probabilities of all partners (no labels), and the partner count.
    A partner in another fold was predicted by a model whose training data included this field's fold; its
    prediction is of a different field, so the effect is taken as negligible."""
    N, C = P.shape
    Z = np.c_[P, np.ones(N)]
    res = {}
    for k, (kind, v) in partners(ctx).items():
        m, n = pair_mean(*v, Z, N) if kind == "pairs" else group_mean(*v, Z, N)
        res[k] = (m[:, :C].astype(np.float32), n.astype(np.float32))
    return res


def make_shares(partners_mode, ctx, y, P, fold, C):
    """the label blocks for --partners true / pred / prob."""
    if partners_mode == "true":
        return label_shares(ctx, y, C)
    if partners_mode == "pred":
        return fold_shares(ctx, y, P.argmax(1), fold, C)
    return prob_shares(ctx, P)


def fold_shares(ctx: Context, y: np.ndarray, p0: np.ndarray, fold: np.ndarray, C: int) -> dict:
    """label_shares as at test: rows of fold j read p0 (predicted class) for partners in fold j and the true label y
    for partners in other folds. Rows with fold < 0 (not training) are unlabelled partners and get zeros."""
    res = None
    for j in np.unique(fold[fold >= 0]):
        yv = np.where(fold == j, p0, np.where(fold >= 0, y, -1))
        sh = label_shares(ctx, yv, C)
        rows = fold == j
        if res is None:
            res = {k: (np.zeros_like(a), np.zeros_like(n)) for k, (a, n) in sh.items()}
        for k, (a, n) in sh.items():
            res[k][0][rows], res[k][1][rows] = a[rows], n[rows]
    return res


def block_matrix(name, shares: dict, facts: dict) -> np.ndarray:
    if name in shares:
        s, n = shares[name]
        return np.c_[s, np.log1p(n), n == 0].astype(np.float32)
    return facts[name]
