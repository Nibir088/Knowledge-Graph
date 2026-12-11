"""Step 2b: how much can the network statistics improve the out-of-fold AlphaEarth predictions, inside TRAINING?

Every number is on training field-years, scored out of fold:
  aef               out-of-fold AlphaEarth prediction (step 1)
  vote_adjacent     majority TRUE label of the adjacent training fields (same year); AlphaEarth where none
  stats:<block>     logistic regression on log p_AlphaEarth + one block of statistics (evidence.py),
                    fit on K-1 folds, predicting the held-out fold (same folds as step 1)
  stats:none        the same regression with no block (control: refitting alone)
  stats:all         all blocks together
The regression weights the classes by 1 / train count (balanced), because the main score is macro-F1;
the control uses the same weighting, so a block's gain = its macro-F1 minus stats:none.
writes <work>/baselines.md, baselines.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .context import Context
from .evidence import BLOCKS, block_matrix, label_shares


def f1s(y, p, C):
    out = []
    for c in range(C):
        tp = ((p == c) & (y == c)).sum()
        pr, rc = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return np.array(out)


def macro_f1(y, p, C):
    present = np.bincount(y, minlength=C) > 0
    return float(f1s(y, p, C)[present].mean())


def fit_lr(X, y, C, l2=1e-4, balanced=True, device="cpu"):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, device=device)
    w = None
    if balanced:
        cnt = np.bincount(y, minlength=C).astype(np.float32)
        w = torch.as_tensor(cnt.sum() / (C * np.maximum(cnt, 1)), device=device)
    lin = nn.Linear(X.shape[1], C).to(device)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lin(Xt), yt, weight=w) + l2 * (lin.weight ** 2).sum()
        loss.backward()
        return loss
    opt.step(step)

    def predict(Z):
        with torch.no_grad():
            return torch.softmax(lin(torch.as_tensor((Z - mu) / sd, dtype=torch.float32, device=device)), -1).cpu().numpy()
    return predict


def run_baselines(work, device=None, log=print):
    work = Path(work)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((work / "settings.json").read_text())
    tasks = [p.stem[4:] for p in sorted(work.glob("oof_*.parquet"))]
    L = ["# Inside training: can network statistics improve the out-of-fold AlphaEarth predictions?", "",
         f"settings: `{json.dumps(st)}`", "",
         "All numbers are on TRAINING field-years, out of fold. Labels read: true labels of OTHER training "
         "field-years of the SAME year only. stats:<block> = balanced logistic regression on log p_AlphaEarth + block; "
         "gain = macro-F1 minus stats:none. flips = predictions changed vs AlphaEarth (right = now correct, "
         "wrong = was correct before). coverage = share with at least one labelled partner / with the facts.", ""]
    rows, ctx, facts = [], None, {}
    for t in tasks:
        d = pd.read_parquet(work / f"oof_{t}.parquet")
        if ctx is None:
            ids = d["id"].reset_index(drop=True)
            ctx = Context(Path(st["graph"]), ids, d["year"].values, log)
            facts = {"water_right": ctx.water_right(), "catchment": ctx.catchment_facts()}
            order = d["id"].values
        d = d.set_index("id").loc[order]
        pcols = [c for c in d.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        y = d["label"].map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int).values
        P = d[pcols].to_numpy(np.float32)
        fold = d["fold"].values
        ok = y >= 0
        shares = label_shares(ctx, y, C)          # each field sees the other training fields' labels, never its own
        p0 = P.argmax(1)
        base = np.log(np.clip(P, 1e-6, 1))
        res = {}

        def score(name, q, cover):
            fl = ok & (q != p0)
            r = {"task": t, "method": name, "n": int(ok.sum()), "accuracy": float((q[ok] == y[ok]).mean()),
                 "macro_f1": macro_f1(y[ok], q[ok], C), "flips": int(fl.sum()), "right": int((fl & (q == y)).sum()),
                 "wrong": int((fl & (p0 == y)).sum()), "coverage": float(cover[ok].mean())}
            rows.append(r)
            res[name] = q
            return r

        score("aef", p0, np.ones(len(y), bool))
        s, n = shares["adjacent"]
        score("vote_adjacent", np.where(n > 0, s.argmax(1), p0), n > 0)
        for name in ["none"] + BLOCKS + ["all"]:
            if name == "none":
                X, cover = base, np.ones(len(y), bool)
            elif name == "all":
                X, cover = np.hstack([base] + [block_matrix(b, shares, facts) for b in BLOCKS]), np.ones(len(y), bool)
            else:
                B = block_matrix(name, shares, facts)
                X = np.hstack([base, B])
                cover = shares[name][1] > 0 if name in shares else (B[:, 0] > 0 if name == "water_right" else B[:, -1] == 0)
            Q = np.zeros_like(P)
            for k in np.unique(fold):
                fit_rows, hold = ok & (fold != k), fold == k
                Q[hold] = fit_lr(X[fit_rows], y[fit_rows], C, device=device)(X[hold])
            score(f"stats:{name}", Q.argmax(1), cover)
        R = pd.DataFrame([r for r in rows if r["task"] == t]).set_index("method")
        ref = R.loc["stats:none", "macro_f1"]
        L += [f"## {t} ({C} classes, {int(ok.sum()):,} training field-years)", "",
              "| method | accuracy | macro-F1 | gain vs stats:none | flips (right / wrong) | coverage |",
              "|---|---:|---:|---:|---:|---:|"]
        for m, r in R.iterrows():
            g = f"{r['macro_f1'] - ref:+.3f}" if m.startswith("stats:") and m != "stats:none" else ""
            L.append(f"| {m} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {g} | {r['flips']:,} ({r['right']:,} / "
                     f"{r['wrong']:,}) | {r['coverage']:.1%} |")
        L += ["", "F1 per class:", "", "| class | n | aef | vote_adjacent | stats:none | stats:all |", "|---|---:|---:|---:|---:|---:|"]
        F = {m: f1s(y[ok], res[m][ok], C) for m in ("aef", "vote_adjacent", "stats:none", "stats:all")}
        for c, name in enumerate(classes):
            L.append(f"| {name} | {int((y[ok] == c).sum()):,} | " + " | ".join(f"{F[m][c]:.3f}" for m in F) + " |")
        L.append("")
        log(f"[baselines {t}] aef macro-F1 {R.loc['aef', 'macro_f1']:.3f}, stats:all {R.loc['stats:all', 'macro_f1']:.3f}")
    pd.DataFrame(rows).to_csv(work / "baselines.csv", index=False)
    (work / "baselines.md").write_text("\n".join(L) + "\n")
    log(f"[baselines] {work / 'baselines.md'}")
