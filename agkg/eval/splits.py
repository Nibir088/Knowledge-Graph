"""Splits: years x HUC8 regions.

  train       2021-2023, training HUC8s            -> base, update and policy models
  val         2024, training + validation HUC8s    -> calibration, lambda, model selection
  test_time   2025, training HUC8s                 -> new year
  test_space  all years, held-out HUC8s            -> new basins
Rows in validation HUC8s outside 2024 are not used. Labels of the same year are never read for neighbours of an
evaluated field (inductive setting) unless the run is --transductive (network with missing labels: labels
observed on the training mask may be read by neighbour checks).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..config import HUC8_SPLIT, TEST_YEARS, TRAIN_YEARS, VAL_YEARS


def huc8_roles(huc8s, test_huc8=None, val_huc8=None) -> dict[str, str]:
    """Stable HUC8 -> 'train' | 'val' | 'test' (a hash of the code), unless given explicitly."""
    u = sorted(set(huc8s))
    if test_huc8 or val_huc8:
        return {h: "test" if h in (test_huc8 or []) else "val" if h in (val_huc8 or []) else "train" for h in u}
    r = {h: int(hashlib.md5(h.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for h in u}
    order = sorted(u, key=lambda h: r[h])
    n = len(order)
    n_test = max(1, round(HUC8_SPLIT[2] * n)) if n >= 3 else 0
    n_val = max(1, round(HUC8_SPLIT[1] * n)) if n >= 3 else 0
    roles = {h: "train" for h in u}
    for h in order[:n_test]:
        roles[h] = "test"
    for h in order[n_test:n_test + n_val]:
        roles[h] = "val"
    return roles


def assign(fields: pd.DataFrame, roles: dict[str, str]) -> pd.Series:
    role = fields["huc8"].map(roles).fillna("train")
    y = fields["year"]
    s = np.full(len(fields), "", dtype=object)
    s[(role == "train") & y.isin(TRAIN_YEARS)] = "train"
    s[role.isin(["train", "val"]) & y.isin(VAL_YEARS)] = "val"
    s[(role == "train") & y.isin(TEST_YEARS)] = "test_time"
    s[role == "test"] = "test_space"
    return pd.Series(s, index=fields.index, name="split")
