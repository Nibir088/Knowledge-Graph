"""Shared parts: load one region, train on the picked fields, score on the rest.

Region
  one HUC8 and one year. HUC8 of a field: Field <-contains- Catchment <-contains- HUC12, first 8 digits.
Fields
  Landuse Agricultural, IRR_Method not empty, with AlphaEarth features.
AlphaEarth features
  mean of A00..A63 over each field's pixels, read from <graph>/features/aef/year=<year>/*.parquet,
  saved once to <out>/aef_<year>.parquet and reused on later runs.
Inputs of the classifier (known without labels)
  AlphaEarth A00..A63 (standardised with the region's own mean / std),
  same-year CropGroup (one-hot). LU_Group is not used: it gives away Dry Crop and Sub-irrigated.
Label
  IRR_Method (Flood, Sprinkler, Drip, Dry Crop, Sub-irrigated, Pivot, Wheel).
Classifier
  softmax regression, trained only on the picked fields: full batch, Adam lr 0.05, 300 steps,
  weight decay 1e-3. Fixed settings: with k labels there is nothing left to tune on.
  If the picked fields hold one class only, every field gets that class.
Score
  on the fields not picked: macro-F1 over the classes present among them, F1 of each class,
  minority F1 (mean F1 over the minority classes: under --minor-share percent of the HUC8's fields),
  accuracy, and how many of the region's classes the pick contained.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

AE = [f"A{i:02d}" for i in range(64)]


def edges(graph: Path, rel: str, src_type: str, dst_type: str) -> pd.DataFrame:
    """src, dst of one edge file, only rows with the given node types."""
    return pq.read_table(graph / "edges" / f"{rel}.parquet", columns=["src", "dst"],
                         filters=[("src_type", "==", src_type), ("dst_type", "==", dst_type)]).to_pandas()


def aef_means(graph: Path, year: int, cache: Path) -> pd.DataFrame:
    """id, A00..A63: mean over each field's pixels for one year (computed once, then read from `cache`)."""
    if cache.exists():
        return pd.read_parquet(cache)
    parts = sorted((graph / "features" / "aef" / f"year={year}").glob("*.parquet"))
    if not parts:
        raise SystemExit(f"no AlphaEarth pixels under {graph}/features/aef/year={year}")
    sums = []
    for i, part in enumerate(parts):
        t = pq.read_table(part, columns=["field", *AE]).to_pandas()
        g = t.groupby("field")
        sums.append(g[AE].sum().assign(n=g.size()))
        if (i + 1) % 100 == 0:
            print(f"[aef] {i + 1} / {len(parts)} files")
    s = pd.concat(sums).groupby(level=0).sum()         # a field can span several files
    out = s[AE].div(s["n"], axis=0).astype("float32").rename_axis("id").reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    print(f"[aef] {len(out)} fields -> {cache}")
    return out


def load_fields(graph: Path, year: int, cache: Path) -> pd.DataFrame:
    """One row per labelled farm field of `year`: id, huc8, label, CropGroup, A00..A63."""
    f = pq.read_table(graph / "nodes" / "field.parquet",
                      columns=["id", "year", "Landuse", "IRR_Method", "CropGroup"]).to_pandas()
    f = f[(f.year == year) & (f.Landuse == "Agricultural")]
    f = f[f.IRR_Method.notna() & (f.IRR_Method.astype(str).str.strip() != "")]
    cf = edges(graph, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
    hc = edges(graph, "contains", "huc12", "catchment").drop_duplicates("dst").set_index("dst")["src"]
    h12 = f.id.map(cf).map(hc)
    f = f.assign(huc8=h12.str[6:14]).dropna(subset=["huc8"])
    ae = aef_means(graph, year, cache)
    f = f.merge(ae, on="id", how="inner")
    return f.rename(columns={"IRR_Method": "label"}).reset_index(drop=True)


def region_inputs(r: pd.DataFrame) -> np.ndarray:
    """Input matrix of one region: standardised AlphaEarth + one-hot CropGroup."""
    x = r[AE].to_numpy(np.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    oh = pd.get_dummies(r["CropGroup"].fillna("none")).to_numpy(np.float32)
    return np.hstack([x, oh])


def train_proba(X: np.ndarray, y: np.ndarray, pick: np.ndarray, seed: int):
    """Train on rows `pick` (labels y[pick]); return (classes seen in the pick, probabilities for every row)."""
    classes = np.unique(y[pick])
    if len(classes) == 1:
        return classes, np.ones((len(y), 1), dtype=np.float32)
    torch.manual_seed(seed)
    xt = torch.tensor(X[pick])
    yt = torch.tensor(np.searchsorted(classes, y[pick]))
    m = torch.nn.Linear(X.shape[1], len(classes))
    opt = torch.optim.Adam(m.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        return classes, torch.softmax(m(torch.tensor(X)), 1).numpy()


def train_predict(X: np.ndarray, y: np.ndarray, pick: np.ndarray, seed: int) -> np.ndarray:
    """Train on rows `pick` (labels y[pick]); return a predicted class for every row."""
    classes, P = train_proba(X, y, pick, seed)
    return classes[P.argmax(1)]


MIN_CLASS = 20   # a class with fewer fields in the HUC8 is left out of macro-F1 and minority F1


def scored(y_full: np.ndarray) -> set:
    """Classes of the HUC8 that count in macro-F1 and minority F1: at least MIN_CLASS fields in the HUC8.
    A tiny class (e.g. 3 Drip fields) would otherwise swing a HUC8's macro-F1 by one field, or drop out of the
    average when all its fields are picked; it is left out for every method, and its F1 is still reported."""
    v, n = np.unique(y_full, return_counts=True)
    return set(v[n >= MIN_CLASS])


def macro(f1: dict, keep: set) -> float:
    """Mean F1 over the classes in keep (that still have fields to score)."""
    v = [x for c, x in f1.items() if c in keep]
    return float(np.mean(v)) if v else np.nan


def class_f1(y: np.ndarray, p: np.ndarray) -> dict:
    """F1 of each class present in y (a class never predicted correctly gets F1 0)."""
    out = {}
    for c in np.unique(y):
        tp = np.sum((y == c) & (p == c))
        prec = tp / max(np.sum(p == c), 1)
        rec = tp / np.sum(y == c)
        out[c] = 0.0 if tp == 0 else float(2 * prec * rec / (prec + rec))
    return out


def score(y: np.ndarray, p: np.ndarray, pick: np.ndarray, minor: set) -> dict:
    """Scores on the fields not picked. minor = the region's minority classes."""
    rest = np.ones(len(y), bool)
    rest[pick] = False
    f1 = class_f1(y[rest], p[rest])
    keep = scored(y)
    return {"macro_f1": macro(f1, keep),
            "minor_f1": macro(f1, minor & keep),
            "accuracy": float(np.mean(y[rest] == p[rest])),
            "classes_picked": len(np.unique(y[pick])),
            **{f"f1_{c}": v for c, v in f1.items()}}
