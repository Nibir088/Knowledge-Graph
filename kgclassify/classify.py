"""AlphaEarth-only classification of field-years on a kgsplit split.

Input
  split folder from kgsplit (split.parquet: id, year, split; settings.json: graph path)
  AlphaEarth pixels  <graph>/features/aef/year=<y>/*.parquet  (field, A00..A63, one row per pixel)
Features
  per field-year: mean of A00..A63 over its pixels (64 numbers). Field-years without pixels are left out.
  Standardised with the train mean and standard deviation.
Labels (raw WRLU values, no merging of classes)
  crop -> CropGroup, irrigation -> IRR_Method, fallow -> LU_Group. Empty label = left out of that task.
  Classes = the values present in train; a val / test value not seen in train is left out (counted).
Model (one per task)
  linear: softmax regression; mlp: 64 -> 256 -> 256 -> classes (ReLU, dropout 0.2).
  Adam, lr 1e-3, batch --batch (4096), cross-entropy, on the GPU when there is one (--device), at most --epochs epochs, stop when the validation loss has not
  improved for 5 epochs; the weights with the best validation loss are kept.
Confidence
  probability of the predicted class after temperature scaling (one number T fitted on validation).
Outputs in --out
  features_aef.parquet (cached means), pred_<task>.parquet (id, year, split, label, pred, confidence, p_<class>),
  metrics.md, metrics.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn

TASKS = {"crop": "CropGroup", "irrigation": "IRR_Method", "fallow": "LU_Group"}
SPLITS = ("train", "val", "test")


# ------------------------------------------------------------------ features
def _file_sums(p: Path):
    """Per-field pixel sums and counts of one file, computed in Arrow (multi-threaded, no pandas copy)."""
    names = pq.read_schema(p).names
    cols = sorted(c for c in names if c.startswith("A") and c[1:].isdigit())
    t = pq.read_table(p, columns=["field"] + cols)
    if t.num_rows == 0:
        return None
    t = t.set_column(0, "field", t.column("field").cast("string"))
    for c in cols:
        t = t.set_column(t.schema.get_field_index(c), c, t.column(c).cast("float64"))
    g = t.group_by("field").aggregate([(c, "sum") for c in cols] + [(cols[0], "count")])
    return g.to_pandas().set_index("field")


def aef_means(graph: Path, ids: set, threads=16, log=print) -> pd.DataFrame:
    """Mean of A00..A63 over each field-year's pixels. Files are read in parallel threads; only the field and
    A00..A63 columns are read; sums and counts are added across files (a field can span several files)."""
    from concurrent.futures import ThreadPoolExecutor
    parts = sorted((graph / "features" / "aef").glob("year=*/*.parquet"))
    if not parts:
        raise SystemExit(f"no AlphaEarth pixels under {graph}/features/aef")
    acc, total = [], None
    with ThreadPoolExecutor(threads) as ex:
        for i, s in enumerate(ex.map(_file_sums, parts)):
            if s is not None:
                acc.append(s)
            if len(acc) >= 500:                    # fold in batches so memory stays small
                total = pd.concat(([total] if total is not None else []) + acc).groupby(level=0).sum()
                acc = []
            if (i + 1) % 1000 == 0:
                log(f"[features] {i + 1:,} / {len(parts):,} files")
    total = pd.concat(([total] if total is not None else []) + acc).groupby(level=0).sum()
    total = total[total.index.isin(ids)]
    n = total.pop(total.columns[-1])               # the pixel count column
    cols = [c[:-4] for c in total.columns]         # "A00_sum" -> "A00"
    out = pd.DataFrame((total.values / n.values[:, None]).astype("float32"), columns=cols, index=total.index)
    out["n_pixels"] = n.astype("int64").values
    return out.rename_axis("id").reset_index()


def features(graph: Path, split: pd.DataFrame, out: Path, emb_file=None, log=print) -> pd.DataFrame:
    cache = out / "features_aef.parquet"
    if emb_file:                                   # reuse a table that already has the means (e.g. agkg embeddings)
        e = pd.read_parquet(emb_file)
        a = [c for c in e.columns if c.startswith("aef_")]
        if not a:
            raise SystemExit(f"{emb_file} has no aef_ columns")
        e = e[["id"] + a + (["n_aef"] if "n_aef" in e else [])].dropna(subset=a)
        e.columns = ["id"] + [f"A{c[4:]}" for c in a] + (["n_pixels"] if "n_aef" in e else [])
        log(f"[features] {len(e):,} field-years from {emb_file}")
        return e
    if cache.exists():
        log(f"[features] cached {cache}")
        return pd.read_parquet(cache)
    e = aef_means(graph, set(split["id"]), log=log)
    e.to_parquet(cache, index=False)
    log(f"[features] {len(e):,} field-years with pixels -> {cache}")
    return e


# ------------------------------------------------------------------ model
def make_model(kind: str, d: int, C: int) -> nn.Module:
    if kind == "linear":
        return nn.Linear(d, C)
    return nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(256, C))


def fit(kind, Xtr, ytr, Xva, yva, C, epochs=100, patience=5, seed=0, weight=None, device="cpu", batch=4096, log=print):
    """Data and model live on `device` for the whole run (no copies per batch)."""
    torch.manual_seed(seed)
    m = make_model(kind, Xtr.shape[1], C).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss(weight=None if weight is None else weight.to(device))
    Xtr, ytr, Xva, yva = (torch.as_tensor(a).to(device) for a in (Xtr, ytr, Xva, yva))
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator(device=device).manual_seed(seed)
    for ep in range(epochs):
        m.train()
        for idx in torch.randperm(len(Xtr), generator=g, device=device).split(batch):
            opt.zero_grad()
            lossf(m(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = float(nn.functional.cross_entropy(m(Xva), yva)) if len(Xva) else 0.0
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.detach().clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    log(f"    stopped after {ep + 1} epochs, best validation loss {best:.4f}")
    return m


def logits(m, X, device="cpu"):
    with torch.no_grad():
        return np.concatenate([m(torch.as_tensor(X[i:i + 65536]).to(device)).cpu().numpy()
                               for i in range(0, len(X), 65536)])


def temperature(lg, y):
    """One T > 0 minimising the validation log-loss of softmax(logits / T)."""
    lg, y = torch.as_tensor(lg), torch.as_tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lg / logT.exp(), y)
        loss.backward()
        return loss
    opt.step(step)
    return float(logT.detach().exp())


# ------------------------------------------------------------------ metrics
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def per_class(y, p, C):
    rows = []
    for c in range(C):
        tp = ((p == c) & (y == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / max((y == c).sum(), 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append(((y == c).sum(), prec, rec, f1))
    return rows


def ece(y, P, bins=10):
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def summary(y, P, C, majority):
    p = P.argmax(1)
    pc = per_class(y, p, C)
    present = [r for r in pc if r[0] > 0]
    return {"n": len(y), "majority_class_acc": float((y == majority).mean()), "accuracy": float((p == y).mean()),
            "macro_f1": float(np.mean([r[3] for r in present])), "balanced_acc": float(np.mean([r[2] for r in present])),
            "log_loss": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()), "ece": float(ece(y, P))}


# ------------------------------------------------------------------ run
def run(split_dir, out, tasks=("crop", "irrigation", "fallow"), model="mlp", emb_file=None, epochs=100,
        class_weight="none", seed=0, device=None, batch=4096, log=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[classify] device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    split_dir = Path(split_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((split_dir / "settings.json").read_text())
    graph = Path(settings["graph"])
    sp = pd.read_parquet(split_dir / "split.parquet")
    sp = sp[sp["split"].isin(SPLITS)]
    lab = pq.read_table(graph / "nodes" / "field.parquet", columns=["id"] + [TASKS[t] for t in tasks]).to_pandas()
    emb = features(graph, sp, out, emb_file, log)
    a_cols = [c for c in emb.columns if c.startswith("A") and c[1:].isdigit()]
    d = sp.merge(lab, on="id", how="left").merge(emb, on="id", how="left")
    no_px = d[a_cols[0]].isna()
    log(f"[classify] {len(d):,} field-years in the split; without AlphaEarth pixels (left out): {no_px.sum():,}")
    d = d[~no_px].reset_index(drop=True)
    X = d[a_cols].to_numpy(np.float32)
    tr = (d["split"] == "train").values
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = ((X - mu) / sd).astype(np.float32)
    run_settings = {"split": str(split_dir), "split_settings": settings, "model": model, "epochs": epochs,
                    "class_weight": class_weight, "seed": seed, "batch": batch, "device": device,
                    "features": "AlphaEarth mean A00..A63"}
    (out / "settings.json").write_text(json.dumps(run_settings, indent=1))
    L = ["# AlphaEarth-only classification", "", f"settings: `{json.dumps(run_settings)}`", "",
         f"field-years in the split: {len(d) + int(no_px.sum()):,}; without AlphaEarth pixels (left out): {int(no_px.sum()):,}", ""]
    rows = []
    for t in tasks:
        col = TASKS[t]
        raw = d[col].astype("string")
        classes = sorted(raw[tr & raw.notna().values].unique().tolist())
        idx = {c: i for i, c in enumerate(classes)}
        y = raw.map(idx).fillna(-1).astype(int).values
        C = len(classes)
        unseen = (raw.notna().values & (y < 0) & ~tr).sum()
        use = {s: (d["split"].values == s) & (y >= 0) for s in SPLITS}
        log(f"[{t}] {col}: {C} classes; field-years train {use['train'].sum():,}, val {use['val'].sum():,}, "
            f"test {use['test'].sum():,}")
        w = None
        if class_weight == "balanced":
            cnt = np.bincount(y[use["train"]], minlength=C).astype(np.float32)
            w = torch.as_tensor(cnt.sum() / (C * np.maximum(cnt, 1)))
        m = fit(model, X[use["train"]], y[use["train"]], X[use["val"]], y[use["val"]], C, epochs, seed=seed,
                weight=w, device=device, batch=batch, log=log)
        lg = logits(m, X, device)
        T = temperature(lg[use["val"]], y[use["val"]]) if use["val"].any() else 1.0
        P = softmax(lg / T)
        majority = int(np.bincount(y[use["train"]], minlength=C).argmax())
        keep = y >= 0
        pr = pd.DataFrame({"id": d["id"], "year": d["year"], "split": d["split"], "label": raw,
                           "pred": np.array(classes, dtype=object)[P.argmax(1)], "confidence": P.max(1)})
        for c, i in idx.items():
            pr[f"p_{c}"] = P[:, i].astype(np.float32)
        pr[keep].to_parquet(out / f"pred_{t}.parquet", index=False)
        torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "kind": model, "classes": classes, "mu": mu, "sd": sd, "T": T},
                   out / f"model_{t}.pt")
        L += [f"## {t} ({col}), {C} classes, temperature T = {T:.2f}", "",
              "| split | n | majority class | accuracy | macro-F1 | balanced acc | log-loss | ECE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s in SPLITS:
            if not use[s].any():
                continue
            r = summary(y[use[s]], P[use[s]], C, majority)
            rows.append({"task": t, "split": s, **r})
            L.append(f"| {s} | {r['n']:,} | {r['majority_class_acc']:.3f} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
                     f"{r['balanced_acc']:.3f} | {r['log_loss']:.3f} | {r['ece']:.3f} |")
        if unseen:
            L += ["", f"{unseen:,} val / test field-years have a {col} value not in train (left out)."]
        ev = "test" if use["test"].any() else "val"
        yt, Pt = y[use[ev]], P[use[ev]]
        pt = Pt.argmax(1)
        L += ["", f"per class ({ev}):", "", "| class | n | precision | recall | F1 |", "|---|---:|---:|---:|---:|"]
        for c, (n, pre, rec, f1) in zip(classes, per_class(yt, pt, C)):
            L.append(f"| {c} | {n:,} | {pre:.3f} | {rec:.3f} | {f1:.3f} |")
        L += ["", f"confusion matrix ({ev}; rows = true, columns = predicted):", "",
              "| true \\ pred | " + " | ".join(classes) + " |", "|---|" + "---:|" * C]
        cm = np.zeros((C, C), int)
        np.add.at(cm, (yt, pt), 1)
        for c, r in zip(classes, cm):
            L.append(f"| {c} | " + " | ".join(f"{v:,}" for v in r) + " |")
        conf = Pt.max(1)
        L += ["", f"confidence ({ev}): accuracy of the predictions in each confidence band", "",
              "| confidence | share of field-years | accuracy |", "|---|---:|---:|"]
        for a, b in ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)):
            mm = (conf >= a) & (conf < b)
            if mm.any():
                L.append(f"| {a:.1f}–{min(b, 1):.1f} | {mm.mean():.1%} | {(pt[mm] == yt[mm]).mean():.3f} |")
        L.append("")
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    (out / "metrics.md").write_text("\n".join(L) + "\n")
    log(f"[classify] {out / 'metrics.md'}")
