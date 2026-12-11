"""How much does the network know? Network features (netfeat.py, no labels) with and without AlphaEarth.

Models (no class weighting; --model mlp: features -> 64 -> 64 -> classes, early stop on a random 10%; lr: logistic)
  aef              the AlphaEarth prediction (training: out of fold; test: kgclassify)
  net only         all network groups, no AlphaEarth
  net:<group>      one group alone, no AlphaEarth
  aef + net        log p_AlphaEarth + all network groups
  aef + <group>    log p_AlphaEarth + one group
  aef refit        log p_AlphaEarth alone, the same model (control: what refitting alone does)
Scores
  training  out of fold: learned on 4 folds of the training units, scored on the 5th (same folds as step oof)
  test      learned on all training field-years, scored on the test split (test units, never used to learn)
Gain of a group = (aef + group) - (aef refit). A group that helps on training but not on test does not transfer.
writes <work>/network.md, network.csv (the features are built once into <work>/netfeat.parquet)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import f1s, fit_lr, fit_mlp, macro_f1
from .netfeat import build_netfeat


def run_network(work, model="mlp", device=None, log=print):
    work = Path(work)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((work / "settings.json").read_text())
    if not (work / "netfeat.parquet").exists():
        build_netfeat(st["graph"], work, log)
    NF = pd.read_parquet(work / "netfeat.parquet").set_index("id")
    groups = json.loads((work / "netfeat_groups.json").read_text())
    fit = fit_mlp if model == "mlp" else (lambda X, y, C, device: fit_lr(X, y, C, device=device))
    tasks = [p.stem[4:] for p in sorted(work.glob("oof_*.parquet"))]
    L = ["# How much does the network know? (network features, no labels)", "",
         f"settings: `{json.dumps(st)}`; model: {model} (no class weighting)", "",
         "net only = network features alone (no AlphaEarth). aef + X = log p_AlphaEarth + X. "
         "aef refit = log p_AlphaEarth alone in the same model (control). gain = (aef + X) - (aef refit). "
         "training = out of fold (4 folds learn, 1 scores); test = learned on all training, scored on the test split.", "",
         "groups: " + "; ".join(f"{g} ({len(c)})" for g, c in groups.items()), ""]
    # feature check: constant or mostly missing features carry no information
    V = NF.drop(columns=["year"])
    na = {c: float(V[f"{c}_na"].mean()) if f"{c}_na" in V else 0.0 for c in V.columns if not c.endswith("_na")}
    sd = V.std()
    bad = [c for c in na if sd[c] < 1e-6 or na[c] > 0.9]
    L += ["feature check (all agricultural field-years): " + (
        "constant or > 90% missing: " + ", ".join(f"{c} (sd {sd[c]:.3g}, missing {na[c]:.0%})" for c in bad)
        if bad else "every feature varies and is < 90% missing"), "",
          "| group | feature | missing | mean | sd |", "|---|---|---:|---:|---:|"]
    for g, cols in groups.items():
        for c in cols:
            if not c.endswith("_na"):
                L.append(f"| {g} | {c} | {na[c]:.0%} | {V[c].mean():.3g} | {sd[c]:.3g} |")
    L.append("")
    rows = []
    for t in tasks:
        tr = pd.read_parquet(work / f"oof_{t}.parquet")
        pcols = [c for c in tr.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        cmap = {c: i for i, c in enumerate(classes)}
        te = pd.read_parquet(Path(st["pred"]) / f"pred_{t}.parquet")
        te = te[te["split"] == "test"]
        tr = tr[tr["id"].isin(NF.index)]
        te = te[te["id"].isin(NF.index)]
        ytr, yte = tr["label"].map(cmap).values, te["label"].map(cmap).values
        oktr, okte = ~pd.isna(ytr), ~pd.isna(yte)
        tr, te = tr[oktr], te[okte]
        ytr, yte = ytr[oktr].astype(int), yte[okte].astype(int)
        Ptr, Pte = tr[pcols].to_numpy(np.float32), te[pcols].to_numpy(np.float32)
        Btr, Bte = np.log(np.clip(Ptr, 1e-6, 1)), np.log(np.clip(Pte, 1e-6, 1))
        Ftr, Fte = NF.loc[tr["id"]], NF.loc[te["id"]]
        fold = tr["fold"].values
        sets = {"aef refit": (True, []), "net only": (False, sum(groups.values(), [])),
                **{f"net:{g}": (False, c) for g, c in groups.items()},
                "aef + net": (True, sum(groups.values(), [])), **{f"aef + {g}": (True, c) for g, c in groups.items()}}
        res = {"aef": (Ptr.argmax(1), Pte.argmax(1))}
        for name, (use_aef, cols) in sets.items():
            Xtr = np.hstack(([Btr] if use_aef else []) + ([Ftr[cols].to_numpy(np.float32)] if cols else []))
            Xte = np.hstack(([Bte] if use_aef else []) + ([Fte[cols].to_numpy(np.float32)] if cols else []))
            q = np.zeros(len(ytr), int)
            for k in np.unique(fold):
                a, h = fold != k, fold == k
                q[h] = fit(Xtr[a], ytr[a], C, device=device)(Xtr[h]).argmax(1)
            res[name] = (q, fit(Xtr, ytr, C, device=device)(Xte).argmax(1))
            log(f"[network {t}] {name}: train {macro_f1(ytr, q, C):.3f}, test {macro_f1(yte, res[name][1], C):.3f}")
        for name, (q, qt) in res.items():
            rows.append({"task": t, "method": name, "train_acc": float((q == ytr).mean()),
                         "train_macro_f1": macro_f1(ytr, q, C), "test_acc": float((qt == yte).mean()),
                         "test_macro_f1": macro_f1(yte, qt, C)})
        R = pd.DataFrame([r for r in rows if r["task"] == t]).set_index("method")
        ref = R.loc["aef refit"]
        L += [f"## {t} ({C} classes; training {len(ytr):,}, test {len(yte):,} field-years)", "",
              "| method | train accuracy | train macro-F1 | gain | test accuracy | test macro-F1 | gain |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for m, r in R.iterrows():
            g1 = f"{r['train_macro_f1'] - ref['train_macro_f1']:+.3f}" if m.startswith("aef + ") else ""
            g2 = f"{r['test_macro_f1'] - ref['test_macro_f1']:+.3f}" if m.startswith("aef + ") else ""
            L.append(f"| {m} | {r['train_acc']:.3f} | {r['train_macro_f1']:.3f} | {g1} | {r['test_acc']:.3f} | "
                     f"{r['test_macro_f1']:.3f} | {g2} |")
        show = ["aef", "net only", "aef + net"]
        F = {m: (f1s(ytr, res[m][0], C), f1s(yte, res[m][1], C)) for m in show}
        L += ["", "F1 per class (training / test):", "", "| class | n train | n test | " + " | ".join(show) + " |",
              "|---|---:|---:|" + "---:|" * len(show)]
        for c, name in enumerate(classes):
            L.append(f"| {name} | {int((ytr == c).sum()):,} | {int((yte == c).sum()):,} | " +
                     " | ".join(f"{F[m][0][c]:.2f} / {F[m][1][c]:.2f}" for m in show) + " |")
        L.append("")
    pd.DataFrame(rows).to_csv(work / "network.csv", index=False)
    (work / "network.md").write_text("\n".join(L) + "\n")
    log(f"[network] {work / 'network.md'}")
