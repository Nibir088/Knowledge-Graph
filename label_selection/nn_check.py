"""python label_selection/nn_check.py --graph GRAPH --out FOLDER [--picks random kmedoids] [--seeds 3]

Nearest-neighbour label check: how far can AlphaEarth similarity go?
A diagnostic, not a method: it uses the labels of every field to measure what similarity alone could reach.
Two input spaces: "AE + crop" (model F's inputs: standardised AlphaEarth + one-hot CropGroup) and "AE only".

1. Similarity ceiling, all labels known (every HUC8 with >= --train-min-fields fields; test zones and the rest)
   For each field, its nearest other field of the same HUC8 (Euclidean distance on the inputs).
   mismatch  = share of fields whose nearest neighbour has a different label
   1-NN      = predict the nearest neighbour's label: macro-F1, minority F1, accuracy
   10-NN     = majority label of the 10 nearest (ties to the nearer one): macro-F1, minority F1, accuracy
   Also per class: share of the class's fields whose nearest neighbour has another label, and the confusion
   (true class -> nearest neighbour's class), pooled over the test zones.
2. Term (3) of the bound, at our budgets (test zones; picks as before; --seeds seeds)
   rho(S)    = share of the fields not picked whose nearest pick has a different label
   distance  = mean distance from a field not picked to its nearest pick (term 2, what kmedoids lowers)
   nearest-pick label as the prediction: macro-F1, minority F1; and model F's macro-F1 on the same pick.
Scoring as everywhere else: classes with fewer than --min-class-fields fields in the HUC8 are left out of
macro-F1 and minority F1; minority = under --minor-share % of the HUC8's fields.
Outputs in --out: nn_check.md, nn_check_ceiling.csv (one row per HUC8 and space),
nn_check_budget.csv (one row per HUC8, pick, budget, seed).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common
from common import AE, class_f1, load_fields, macro, region_inputs, train_predict
from vote_test import get_pick

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 2048
KNN = 10


def knn_self(X, k):
    """For each row: indices of its k nearest other rows (nearest first)."""
    Xt = torch.tensor(X, device=DEV)
    out = []
    for s in range(0, len(Xt), CHUNK):
        d = torch.cdist(Xt[s:s + CHUNK], Xt)
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
        out.append(d.topk(min(k, len(Xt) - 1), largest=False).indices.cpu())
    return torch.cat(out).numpy()


def nearest_of(X, rows, cols):
    """For each of X[rows]: the position in cols of its nearest row of X[cols], and the distance."""
    A, B = torch.tensor(X[rows], device=DEV), torch.tensor(X[cols], device=DEV)
    idx, dist = [], []
    for s in range(0, len(A), CHUNK):
        d = torch.cdist(A[s:s + CHUNK], B)
        m = d.min(1)
        idx.append(m.indices.cpu()), dist.append(m.values.cpu())
    return torch.cat(idx).numpy(), torch.cat(dist).numpy()


def vote(yi, nb, C):
    """Majority label of the neighbours (each row nearest first); ties go to the nearer label."""
    w = 1 + 1e-3 * np.arange(nb.shape[1], 0, -1)
    S = np.zeros((len(nb), C))
    np.add.at(S, (np.repeat(np.arange(len(nb)), nb.shape[1]), yi[nb].ravel()), np.tile(w, len(nb)))
    return S.argmax(1)


def scores(y, p, keep, minor):
    f = class_f1(y, p)
    return macro(f, keep), macro(f, minor), float(np.mean(y == p))


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--picks", nargs="+", default=["random", "kmedoids"])
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000)
    a.add_argument("--train-min-fields", type=int, default=300)
    a.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--minor-share", type=float, default=10)
    a.add_argument("--min-class-fields", type=int, default=20)
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    other = sorted(size[(size < a.min_fields) & (size >= a.train_min_fields)].index)
    print(f"{len(test)} test zones; {len(other)} other HUC8s with >= {a.train_min_fields} fields")
    picks = {p: get_pick(p) for p in a.picks}
    labels = np.array(sorted(f.label.unique()))

    rows, brows = [], []
    conf = {sp: np.zeros((len(labels), len(labels))) for sp in ("AE + crop", "AE only")}
    t0 = time.time()
    for h8 in test + other:
        r = f[f.huc8 == h8]
        yi = np.searchsorted(labels, r.label.to_numpy())
        C = len(labels)
        cnt = np.bincount(yi, minlength=C)
        keep = set(np.flatnonzero(cnt >= a.min_class_fields))
        minor = set(np.flatnonzero(cnt / len(yi) * 100 < a.minor_share)) & keep
        Xf = region_inputs(r)
        spaces = {"AE + crop": Xf, "AE only": Xf[:, :len(AE)]}
        zone = "test" if h8 in test else "other"

        # ---- 1. similarity ceiling (all labels known)
        for sp, X in spaces.items():
            nb = knn_self(X, KNN)
            p1, pk = yi[nb[:, 0]], vote(yi, nb, C)
            row = {"huc8": h8, "zone": zone, "fields": len(r), "space": sp, "mismatch": float(np.mean(p1 != yi))}
            for name, p in [("1nn", p1), ("10nn", pk)]:
                row[f"f1_{name}"], row[f"minor_{name}"], row[f"acc_{name}"] = scores(yi, p, keep, minor)
            for c in range(C):
                if cnt[c] >= a.min_class_fields:
                    row[f"mis|{labels[c]}"] = float(np.mean(p1[yi == c] != c))
            rows.append(row)
            if zone == "test":
                np.add.at(conf[sp], (yi, p1), 1)

        # ---- 2. term (3) at our budgets (test zones only)
        if zone == "test":
            ctx = {"X": Xf, "fields": r.drop(columns="label").reset_index(drop=True), "extra": None,
                   "graph": a.graph}
            y = r.label.to_numpy(object)
            for pname, pick in picks.items():
                for b in a.budgets:
                    k = max(1, round(b / 100 * len(r)))
                    for s in range(a.seeds):
                        sel = np.asarray(pick(ctx, k, s))
                        rest = np.setdiff1d(np.arange(len(r)), sel)
                        j, dist = nearest_of(Xf, rest, sel)
                        pn = yi[sel][j]
                        pf = np.searchsorted(labels, train_predict(Xf, y, sel, s))[rest]
                        br = {"huc8": h8, "pick": pname, "budget": b, "k": k, "seed": s,
                              "rho": float(np.mean(pn != yi[rest])), "distance": float(dist.mean())}
                        br["f1_near"], br["minor_near"], br["acc_near"] = scores(yi[rest], pn, keep, minor)
                        br["f1_F"], br["minor_F"], br["acc_F"] = scores(yi[rest], pf, keep, minor)
                        brows.append(br)
        print(f"huc8 {h8} ({zone}, {len(r)} fields) done, {time.time() - t0:.0f} s")

    d, bd = pd.DataFrame(rows), pd.DataFrame(brows)
    d.to_csv(a.out / "nn_check_ceiling.csv", index=False)
    bd.to_csv(a.out / "nn_check_budget.csv", index=False)

    L = [f"# Nearest-neighbour label check, irrigation, {a.year}", "",
         "Diagnostic: uses every field's label to measure how far AlphaEarth similarity alone can go.",
         f"Test zones: {len(test)} HUC8s with >= {a.min_fields} fields. Other: {len(other)} HUC8s with "
         f">= {a.train_min_fields} fields. Values are means over the HUC8s of the group.",
         f"Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out of macro-F1 and minority F1.",
         "", "## 1. Similarity ceiling: every other field of the HUC8 labelled", "",
         "mismatch = share of fields whose nearest neighbour has a different label.", "",
         "| HUC8s | space | mismatch | 1-NN macro-F1 | 1-NN minority F1 | 1-NN acc | 10-NN macro-F1 "
         "| 10-NN minority F1 | 10-NN acc |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (z, sp), x in d.groupby(["zone", "space"]).mean(numeric_only=True).sort_index(ascending=[False, True]).iterrows():
        L.append(f"| {z} | {sp} | {x.mismatch:.3f} | {x.f1_1nn:.3f} | {x.minor_1nn:.3f} | {x.acc_1nn:.3f} "
                 f"| {x.f1_10nn:.3f} | {x.minor_10nn:.3f} | {x.acc_10nn:.3f} |")

    mis = [c for c in d.columns if c.startswith("mis|")]
    L += ["", "### Per class: share of the class's fields whose nearest neighbour has another label", "",
          "Mean over the HUC8s where the class has enough fields (in brackets: how many HUC8s).", "",
          "| HUC8s | space | " + " | ".join(c[4:] for c in mis) + " |", "|---|---|" + "---:|" * len(mis)]
    for (z, sp), g in d.groupby(["zone", "space"], sort=False):
        L.append(f"| {z} | {sp} | " + " | ".join(
            f"{g[c].mean():.3f} ({g[c].notna().sum()})" if g[c].notna().any() else "-" for c in mis) + " |")

    for sp, M in conf.items():
        keepc = M.sum(1) > 0
        lab = labels[keepc]
        M = M[np.ix_(keepc, keepc)]
        R = M / M.sum(1, keepdims=True)
        L += ["", f"### Confusion, test zones pooled, {sp}: row = true class, column = nearest neighbour's class",
              "", "| true \\ neighbour | fields | " + " | ".join(lab) + " |", "|---|---:|" + "---:|" * len(lab)]
        for i, c in enumerate(lab):
            L.append(f"| {c} | {int(M[i].sum())} | " + " | ".join(f"{v:.3f}" for v in R[i]) + " |")

    if len(bd):
        hm = bd.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True).groupby(["pick", "budget"]).mean()
        L += ["", "## 2. Term (3) at our budgets (test zones, AE + crop)", "",
              "rho = share of the fields not picked whose nearest pick has a different label (term 3 of the bound).",
              "distance = mean distance to the nearest pick (term 2). Nearest pick = predict the nearest pick's label.",
              "", "| pick | budget | rho | distance | nearest pick macro-F1 | nearest pick minority F1 "
              "| nearest pick acc | F macro-F1 | F minority F1 | F acc |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for (p, b), x in hm.iterrows():
            L.append(f"| {p} | {b:g}% | {x.rho:.3f} | {x.distance:.2f} | {x.f1_near:.3f} | {x.minor_near:.3f} "
                     f"| {x.acc_near:.3f} | {x.f1_F:.3f} | {x.minor_F:.3f} | {x.acc_F:.3f} |")

    L += ["", "## Per HUC8 (AE + crop)", "", "| HUC8 | group | fields | mismatch | 1-NN macro-F1 | 10-NN macro-F1 |",
          "|---|---|---:|---:|---:|---:|"]
    for _, x in d[d.space == "AE + crop"].iterrows():
        L.append(f"| {x.huc8} | {x.zone} | {x.fields} | {x.mismatch:.3f} | {x.f1_1nn:.3f} | {x.f1_10nn:.3f} |")
    (a.out / "nn_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
