"""Step 1: out-of-fold AlphaEarth predictions for the TRAINING field-years.

The training units of the split (HUC8s, basins, physical fields, ... = the `unit` column of split.parquet)
are put into K folds (balanced by field-years, --seed). Each fold is predicted by the same AlphaEarth model
(kgclassify settings: model kind, epochs, batch) trained on the other K-1 folds, with early stopping and the
temperature on the validation split. So every training prediction comes from a model that never saw that
field or its region (when the unit is a region), like a prediction on new data.

writes <work>/oof_<task>.parquet: id, year, unit, fold, label, p_<class> (training field-years only)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from kgclassify.classify import TASKS, features, fit, logits, softmax, temperature


def folds_of(unit: pd.Series, K: int, seed: int) -> pd.Series:
    """Units shuffled with seed; each goes to the fold with the fewest field-years so far."""
    size = unit.value_counts()
    order = size.index.to_numpy()
    np.random.default_rng(seed).shuffle(order)
    have, fold = np.zeros(K), {}
    for u in order:
        k = int(np.argmin(have))
        fold[u] = k
        have[k] += size[u]
    return unit.map(fold)


def run_oof(pred_dir, work, K=5, seed=0, emb_file=None, device=None, log=print):
    import torch
    pred_dir, work = Path(pred_dir), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((pred_dir / "settings.json").read_text())
    split_dir = Path(st["split"])
    graph = Path(st["split_settings"]["graph"])
    sp = pd.read_parquet(split_dir / "split.parquet")
    sp = sp[sp["split"].isin(["train", "val"])]
    feat_dir = pred_dir if (pred_dir / "features_aef.parquet").exists() else work
    emb = features(graph, sp, feat_dir, emb_file, log)
    a_cols = [c for c in emb.columns if c.startswith("A") and c[1:].isdigit()]
    tasks = [p.stem[5:] for p in sorted(pred_dir.glob("pred_*.parquet"))]
    lab = pq.read_table(graph / "nodes" / "field.parquet", columns=["id"] + [TASKS[t] for t in tasks]).to_pandas()
    d = sp.merge(lab, on="id", how="left").merge(emb, on="id", how="inner").reset_index(drop=True)
    X = d[a_cols].to_numpy(np.float32)
    tr = (d["split"] == "train").values
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = ((X - mu) / sd).astype(np.float32)
    d["fold"] = -1
    d.loc[tr, "fold"] = folds_of(d.loc[tr, "unit"].astype(str), K, seed).values
    fsize = d.loc[tr, "fold"].value_counts().sort_index()
    log(f"[oof] {tr.sum():,} training field-years in {K} folds by {st['split_settings']['by']}: "
        + ", ".join(f"{k}: {v:,}" for k, v in fsize.items()))
    settings = {"pred": str(pred_dir), "split": str(split_dir), "graph": str(graph), "K": K, "seed": seed,
                "by": st["split_settings"]["by"], "model": st["model"], "epochs": st["epochs"], "batch": st.get("batch", 4096)}
    (work / "settings.json").write_text(json.dumps(settings, indent=1))
    for t in tasks:
        col = TASKS[t]
        classes = [c[2:] for c in pd.read_parquet(pred_dir / f"pred_{t}.parquet").columns if c.startswith("p_")]
        idx = {c: i for i, c in enumerate(classes)}
        y = d[col].astype("string").map(idx).fillna(-1).astype(int).values
        C = len(classes)
        va = (d["split"].values == "val") & (y >= 0)
        P = np.full((len(d), C), np.nan, np.float32)
        for k in range(K):
            fit_rows = tr & (d["fold"].values != k) & (y >= 0)
            hold = tr & (d["fold"].values == k)
            m = fit(st["model"], X[fit_rows], y[fit_rows], X[va], y[va], C, st["epochs"], device=device,
                    batch=st.get("batch", 4096), log=log)
            lg = logits(m, X, device)
            T = temperature(lg[va], y[va])
            P[hold] = softmax(lg[hold] / T)[:,]
            log(f"[oof {t}] fold {k}: {hold.sum():,} field-years predicted (T = {T:.2f})")
        o = d.loc[tr, ["id", "year", "unit", "fold"]].copy()
        o["label"] = d.loc[tr, col].values
        for c, i in idx.items():
            o[f"p_{c}"] = P[tr, i]
        o.to_parquet(work / f"oof_{t}.parquet", index=False)
        yy, pp = y[tr], P[tr].argmax(1)
        ok = yy >= 0
        log(f"[oof {t}] out-of-fold training accuracy {(pp[ok] == yy[ok]).mean():.3f} -> {work / f'oof_{t}.parquet'}")
