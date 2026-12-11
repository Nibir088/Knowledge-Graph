"""Can spatial / network context improve the AlphaEarth predictions?

Input   a kgclassify folder: pred_<task>.parquet (id, year, split, label, p_<class>) and settings.json
Model   multinomial logistic regression ("corrector") on
          log p_AlphaEarth (the field's own prediction)  + one block of context (see context.py)
        trained on the VALIDATION split (the AlphaEarth predictions there are out-of-sample, like on test),
        evaluated on the TEST split. Labels are read only for validation (fit) and test (score).
Control `aef_only` = the same corrector with no context: any gain over it comes from the context block,
        not from refitting.
Blocks  adjacent, huc12, place_of_use, delivery, water_right, catchment, and all of them together.
Output  <out>/correct.md, correct.csv, corrected_<task>.parquet (all-blocks corrector, test rows)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .context import Context

BLOCKS = ["adjacent", "huc12", "place_of_use", "delivery", "water_right", "catchment"]


def macro_f1(y, p, C):
    f = []
    for c in range(C):
        if (y == c).sum() == 0:
            continue
        tp = ((p == c) & (y == c)).sum()
        pr, rc = tp / max((p == c).sum(), 1), tp / (y == c).sum()
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def class_f1(y, p, c):
    tp = ((p == c) & (y == c)).sum()
    pr, rc = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def fit_lr(X, y, C, l2=1e-4, device="cpu"):
    """Full-batch multinomial logistic regression (L-BFGS) on standardised X."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, device=device)
    lin = nn.Linear(X.shape[1], C).to(device)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lin(Xt), yt) + l2 * (lin.weight ** 2).sum()
        loss.backward()
        return loss
    opt.step(step)

    def predict(Z):
        with torch.no_grad():
            Zt = torch.as_tensor((Z - mu) / sd, dtype=torch.float32, device=device)
            return torch.softmax(lin(Zt), -1).cpu().numpy()
    return predict


def block_matrix(ctx: Context, sp: dict, name: str, cache: dict) -> np.ndarray:
    if name in sp:
        m, n = sp[name]
        return np.c_[m, np.log1p(n), n == 0].astype(np.float32)
    if name not in cache:
        cache[name] = ctx.water_right() if name == "water_right" else ctx.catchment_facts()
    return cache[name]


def run(pred_dir, out=None, tasks=None, device=None, log=print):
    pred_dir = Path(pred_dir)
    out = Path(out) if out else pred_dir / "correct"
    out.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((pred_dir / "settings.json").read_text())
    graph = Path(st["split_settings"]["graph"])
    tasks = tasks or [p.stem[5:] for p in sorted(pred_dir.glob("pred_*.parquet"))]
    L = ["# Spatial / network correction of the AlphaEarth predictions", "",
         f"predictions: `{pred_dir}`; split: `{json.dumps(st['split_settings'])}`", "",
         "Corrector = logistic regression on log p_AlphaEarth + one context block; fit on validation, scored on test. "
         "`aef_only` = the same corrector without context (control). flips = test predictions changed vs AlphaEarth; "
         "right = now correct, wrong = was correct before.", ""]
    rows = []
    ctx, cache = None, {}
    for t in tasks:
        d = pd.read_parquet(pred_dir / f"pred_{t}.parquet")
        pcols = [c for c in d.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        if ctx is None:
            ids = d[["id", "year"]]
            ctx = Context(graph, ids["id"].reset_index(drop=True), ids["year"].values, log)
            ctx_ids = ids["id"].values
        d = d.set_index("id").reindex(ctx_ids)               # same row order for every task
        P = d[pcols].fillna(1.0 / C).to_numpy(np.float32)
        y = d["label"].map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int).values
        split = d["split"].values
        va, te = (split == "val") & (y >= 0), (split == "test") & (y >= 0)
        sp = ctx.spatial(P)
        base_X = np.log(np.clip(P, 1e-6, 1))
        p0 = P.argmax(1)
        L += [f"## {t} ({C} classes; fit on {va.sum():,} validation, scored on {te.sum():,} test field-years)", "",
              "| context block | test accuracy | test macro-F1 | change in macro-F1 vs aef_only | flips (right / wrong) | fields with this context (test) |",
              "|---|---:|---:|---:|---:|---:|"]
        a0 = macro_f1(y[te], p0[te], C)
        L.append(f"| AlphaEarth as trained (no corrector) | {(p0[te] == y[te]).mean():.3f} | {a0:.3f} | | | |")
        res = {}
        for name in ["aef_only"] + BLOCKS + ["all"]:
            if name == "aef_only":
                X, cover = base_X, np.ones(ctx.N, bool)
            elif name == "all":
                X = np.hstack([base_X] + [block_matrix(ctx, sp, b, cache) for b in BLOCKS])
                cover = np.ones(ctx.N, bool)
            else:
                B = block_matrix(ctx, sp, name, cache)
                X = np.hstack([base_X, B])
                cover = sp[name][1] > 0 if name in sp else (B[:, -1] == 0 if name == "catchment" else B[:, 0] > 0)
            predict = fit_lr(X[va], y[va], C, device=device)
            Q = predict(X)
            q = Q.argmax(1)
            res[name] = Q
            mf = macro_f1(y[te], q[te], C)
            fl = te & (q != p0)
            rows.append({"task": t, "block": name, "accuracy": float((q[te] == y[te]).mean()), "macro_f1": mf,
                         "flips": int(fl.sum()), "right": int((fl & (q == y)).sum()), "wrong": int((fl & (p0 == y)).sum()),
                         "coverage": float(cover[te].mean())})
            r = rows[-1]
            if name == "aef_only":
                ref_mf = mf
            delta = "" if name == "aef_only" else f"{mf - ref_mf:+.3f}"
            L.append(f"| {name} | {r['accuracy']:.3f} | {mf:.3f} | {delta} | {r['flips']:,} ({r['right']:,} / {r['wrong']:,}) | "
                     f"{r['coverage']:.1%} |")
        L += ["", f"F1 per class on test: AlphaEarth as trained -> aef_only -> all blocks", "",
              "| class | n (test) | AlphaEarth | aef_only | all |", "|---|---:|---:|---:|---:|"]
        qa, qall = res["aef_only"].argmax(1), res["all"].argmax(1)
        for c, name in enumerate(classes):
            L.append(f"| {name} | {(y[te] == c).sum():,} | {class_f1(y[te], p0[te], c):.3f} | "
                     f"{class_f1(y[te], qa[te], c):.3f} | {class_f1(y[te], qall[te], c):.3f} |")
        L.append("")
        o = pd.DataFrame({"id": ctx_ids, "year": d["year"].values, "split": split, "label": d["label"].values,
                          "pred_aef": np.array(classes, dtype=object)[p0],
                          "pred_corrected": np.array(classes, dtype=object)[qall], "confidence": res["all"].max(1)})
        o[split == "test"].to_parquet(out / f"corrected_{t}.parquet", index=False)
        log(f"[correct {t}] done")
    pd.DataFrame(rows).to_csv(out / "correct.csv", index=False)
    (out / "correct.md").write_text("\n".join(L) + "\n")
    log(f"[correct] {out / 'correct.md'}")
