"""Step 2a: network statistics for each training field-year (the information an agent can collect).

Labels: the agent may read the TRUE labels of OTHER TRAINING field-years of the SAME YEAR only.
  never: the field's own label; any label of another year; any validation / test label.

Blocks (one row per training field-year):
  adjacent      label shares of the fields sharing a boundary          + number of labelled partners
  place_of_use  label shares of the other fields under the same place-of-use polygon(s)   + number
  delivery      label shares of the other fields in the same canal delivery area(s)       + number
  huc12         label shares of the other fields in the same HUC12 (the local mix)         + number
  water_right   the field's own water facts (place of use, rights, earliest priority, surface / well, delivery)
  catchment     the field's catchment (rain, temperature, elevation, slope, stream order, this year's rain / mean)
Label shares are plain shares (count of class c / labelled partners). A block with no labelled partner gives
zeros and the count 0, so a model can tell "no evidence" from "evidence for nothing".
"""
from __future__ import annotations

import numpy as np

from .context import Context, group_mean, pair_mean

LABEL_BLOCKS = ["adjacent", "place_of_use", "delivery", "huc12"]
FACT_BLOCKS = ["water_right", "catchment"]
BLOCKS = LABEL_BLOCKS + FACT_BLOCKS


def label_shares(ctx: Context, y_visible: np.ndarray, C: int) -> dict:
    """y_visible: class index for field-years whose label may be read (other training fields), else -1."""
    N = ctx.N
    Z = np.zeros((N, C + 1))
    ok = y_visible >= 0
    Z[ok, y_visible[ok]] = 1
    Z[:, C] = ok                                  # last column counts the labelled partners
    out = {}
    m, n = pair_mean(*ctx.adj, Z, N)
    out["adjacent"] = (m, n)
    out["place_of_use"] = group_mean(*ctx._groups(ctx.pou), Z, N)
    out["delivery"] = group_mean(*ctx._groups(ctx.da), Z, N)
    hk = ctx.huc12
    has = np.array([isinstance(h, str) for h in hk])
    r = np.flatnonzero(has)
    out["huc12"] = group_mean(r, hk[has].astype(str) + "|" + ctx.years[has].astype(str), Z, N)
    res = {}
    for k, (m, n) in out.items():
        lab_n = m[:, C] * n                       # labelled partners
        shares = np.where(lab_n[:, None] > 0, m[:, :C] * n[:, None] / np.maximum(lab_n, 1)[:, None], 0.0)
        res[k] = (shares.astype(np.float32), lab_n.astype(np.float32))
    return res


def block_matrix(name, shares: dict, facts: dict) -> np.ndarray:
    if name in shares:
        s, n = shares[name]
        return np.c_[s, np.log1p(n), n == 0].astype(np.float32)
    return facts[name]
