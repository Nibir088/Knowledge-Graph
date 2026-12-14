"""python label_selection/spatial_check.py --graph GRAPH --out FOLDER [--picks random kmedoids] [--seeds 3]

Spatial check: can the labels of nearby fields (on the map) predict a field? Is space a stronger signal than
AlphaEarth? A diagnostic: part 1 uses every field's label.
Map position = field centroid (lon, lat of the field node), in km (local flat projection).
Neighbours are always fields of the same HUC8.

1. All labels known (every HUC8 with >= --train-min-fields fields; test zones and the rest)
   mismatch    = share of fields whose nearest field on the map has a different label
                 (shown next to the same number in AlphaEarth + crop, as nn_check.py)
   map 1-NN    = predict the label of the nearest field on the map: macro-F1, minority F1, accuracy
   map 10-NN   = majority label of the 10 nearest fields on the map (ties to the nearer one)
   touching    = majority label of the touching fields: reach (share of fields with a touching field)
                 and accuracy on the reached fields (next to AlphaEarth 1-NN accuracy on the same fields)
   Per class: share of the class's fields whose nearest field on the map has another label.
   Test zones only, 5-fold (each field predicted by a model that did not see its label):
   F 5-fold         model F (AlphaEarth + crop) alone
   F + map 5-fold   model F with the map-neighbour inputs added: class shares among the --m nearest labelled
                    fields on the map (labelled = the other 4 folds) and log(1 + mean distance to them, km)
2. At our budgets (test zones; --picks; --seeds seeds). Scored on the fields not picked.
   rho map     = share of the fields not picked whose nearest pick on the map has a different label
   rho AE      = the same with the nearest pick in AlphaEarth + crop (nn_check.py)
   map nearest = predict the label of the nearest pick on the map (reaches every field)
   F           = model F alone; F + map = model F with the map-neighbour inputs from the picks (a picked
                 field's inputs come from the other picks, so training and prediction see the same thing)
Scoring as everywhere else: classes with fewer than --min-class-fields fields in the HUC8 are left out of
macro-F1 and minority F1; minority = under --minor-share % of the HUC8's fields.
Outputs in --out: spatial_check.md, spatial_check_ceiling.csv, spatial_check_budget.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import common
from common import class_f1, load_fields, macro, region_inputs, train_predict
from kg import touching
from vote_test import get_pick

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 4096
KNN = 10


def knn(Q, R, k, self_pos=None):
    """For each row of Q: positions in R of its k nearest rows and the distances (nearest first).
    self_pos[i] = position of query i in R (left out), or -1."""
    Qt, Rt = torch.tensor(Q, device=DEV), torch.tensor(R, device=DEV)
    k = min(k, len(R) - (0 if self_pos is None else 1))
    I, D = [], []
    for s in range(0, len(Qt), CHUNK):
        d = torch.cdist(Qt[s:s + CHUNK], Rt)
        if self_pos is not None:
            sp = torch.tensor(self_pos[s:s + CHUNK], device=DEV)
            ok = sp >= 0
            d[torch.arange(len(d), device=DEV)[ok], sp[ok]] = float("inf")
        v = d.topk(k, largest=False)
        I.append(v.indices.cpu()), D.append(v.values.cpu())
    return torch.cat(I).numpy(), torch.cat(D).numpy()


def vote(lab, C):
    """Majority of each row of neighbour labels (nearest first); ties go to the nearer label."""
    w = 1 + 1e-3 * np.arange(lab.shape[1], 0, -1)
    S = np.zeros((len(lab), C))
    np.add.at(S, (np.repeat(np.arange(len(lab)), lab.shape[1]), lab.ravel()), np.tile(w, len(lab)))
    return S.argmax(1)


def map_inputs(P, yi, labelled, C, m):
    """Map-neighbour inputs of every field: class shares among its m nearest labelled fields (itself left
    out) and log(1 + mean distance to them, km)."""
    pos = np.full(len(P), -1)
    pos[labelled] = np.arange(len(labelled))
    I, D = knn(P, P[labelled], m, pos)
    sh = np.zeros((len(P), C), np.float32)
    np.add.at(sh, (np.repeat(np.arange(len(P)), I.shape[1]), yi[labelled][I].ravel()), 1 / I.shape[1])
    return np.hstack([sh, np.log1p(D.mean(1, keepdims=True)).astype(np.float32)])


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
    a.add_argument("--m", type=int, default=5, help="labelled map neighbours used as inputs of F + map")
    a.add_argument("--minor-share", type=float, default=10)
    a.add_argument("--min-class-fields", type=int, default=20)
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    lost = f.lon.isna() | f.lat.isna()
    if lost.any():
        print(f"{int(lost.sum())} fields without lon / lat left out")
        f = f[~lost].reset_index(drop=True)
    lat0 = np.deg2rad(f.lat.mean())
    f["mx"], f["my"] = f.lon * 111.32 * np.cos(lat0), f.lat * 110.57          # km
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    other = sorted(size[(size < a.min_fields) & (size >= a.train_min_fields)].index)
    print(f"{len(test)} test zones; {len(other)} other HUC8s with >= {a.train_min_fields} fields")
    ti, tj = touching(a.graph, f.id)
    picks = {p: get_pick(p) for p in a.picks}
    labels = np.array(sorted(f.label.unique()))
    C = len(labels)

    rows, brows = [], []
    t0 = time.time()
    for h8 in test + other:
        r = f[f.huc8 == h8]
        n = len(r)
        yi = np.searchsorted(labels, r.label.to_numpy())
        cnt = np.bincount(yi, minlength=C)
        keep = set(np.flatnonzero(cnt >= a.min_class_fields))
        minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
        X = region_inputs(r)
        P = r[["mx", "my"]].to_numpy(np.float64)
        P = P - P.mean(0)                    # centred, float64: distances in km stay exact
        allr = np.arange(n)
        zone = "test" if h8 in test else "other"

        # ---- 1. all labels known
        Im, Dm = knn(P, P, KNN, allr)
        Ia, _ = knn(X, X, 1, allr)
        p1, pk = yi[Im[:, 0]], vote(yi[Im], C)
        row = {"huc8": h8, "zone": zone, "fields": n, "mismatch_map": float(np.mean(p1 != yi)),
               "mismatch_ae": float(np.mean(yi[Ia[:, 0]] != yi)), "km_nearest": float(np.median(Dm[:, 0]))}
        for name, p in [("map1", p1), ("map10", pk)]:
            row[f"f1_{name}"], row[f"minor_{name}"], row[f"acc_{name}"] = scores(yi, p, keep, minor)
        local = np.full(len(f), -1)
        local[r.index.to_numpy()] = allr
        ok = (local[ti] >= 0) & (local[tj] >= 0)
        i, j = local[ti[ok]], local[tj[ok]]
        V = np.zeros((n, C))
        np.add.at(V, (i, yi[j]), 1)
        reach = V.sum(1) > 0
        pt = (V + 1e-3 * np.eye(C)[p1]).argmax(1)                              # ties go to the map 1-NN label
        row["touch_reach"] = float(reach.mean())
        row["touch_acc"] = float(np.mean(pt[reach] == yi[reach])) if reach.any() else np.nan
        row["ae1_acc_on_touch"] = float(np.mean(yi[Ia[reach, 0]] == yi[reach])) if reach.any() else np.nan
        for c in range(C):
            if cnt[c] >= a.min_class_fields:
                row[f"mis|{labels[c]}"] = float(np.mean(p1[yi == c] != c))
        if zone == "test":
            fold = np.random.default_rng(0).permutation(n) % 5
            pF, pM = np.zeros(n, int), np.zeros(n, int)
            for k in range(5):
                tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                pF[te] = train_predict(X, yi, tr, k)[te]
                XM = np.hstack([X, map_inputs(P, yi, tr, C, a.m)])
                pM[te] = train_predict(XM, yi, tr, k)[te]
            for name, p in [("F_cv", pF), ("Fmap_cv", pM)]:
                row[f"f1_{name}"], row[f"minor_{name}"], row[f"acc_{name}"] = scores(yi, p, keep, minor)
        rows.append(row)

        # ---- 2. at our budgets (test zones)
        if zone == "test":
            ctx = {"X": X, "fields": r.drop(columns=["label", "mx", "my", "lon", "lat"]).reset_index(drop=True),
                   "extra": None, "graph": a.graph}
            for pname, pick in picks.items():
                for b in a.budgets:
                    k = max(1, round(b / 100 * n))
                    for s in range(a.seeds):
                        sel = np.asarray(pick(ctx, k, s))
                        rest = np.setdiff1d(allr, sel)
                        jm, _ = knn(P[rest], P[sel], 1)
                        ja, _ = knn(X[rest], X[sel], 1)
                        pm = yi[sel][jm[:, 0]]
                        pf = train_predict(X, yi, sel, s)[rest]
                        pfm = train_predict(np.hstack([X, map_inputs(P, yi, sel, C, a.m)]), yi, sel, s)[rest]
                        br = {"huc8": h8, "pick": pname, "budget": b, "k": k, "seed": s,
                              "rho_map": float(np.mean(pm != yi[rest])),
                              "rho_ae": float(np.mean(yi[sel][ja[:, 0]] != yi[rest]))}
                        for name, p in [("near", pm), ("F", pf), ("Fmap", pfm)]:
                            br[f"f1_{name}"], br[f"minor_{name}"], br[f"acc_{name}"] = scores(yi[rest], p, keep, minor)
                        brows.append(br)
                print(f"huc8 {h8} {pname} done, {time.time() - t0:.0f} s")
        print(f"huc8 {h8} ({zone}, {n} fields) done, {time.time() - t0:.0f} s")

    d, bd = pd.DataFrame(rows), pd.DataFrame(brows)
    d.to_csv(a.out / "spatial_check_ceiling.csv", index=False)
    bd.to_csv(a.out / "spatial_check_budget.csv", index=False)

    g = d.groupby("zone").mean(numeric_only=True).sort_index(ascending=False)
    L = [f"# Spatial check, irrigation, {a.year}", "",
         "Can the labels of nearby fields on the map predict a field? Map position = field centroid (km).",
         f"Test zones: {len(test)} HUC8s with >= {a.min_fields} fields. Other: {len(other)} HUC8s with "
         f">= {a.train_min_fields} fields. Values are means over the HUC8s of the group.",
         f"Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out of macro-F1 and minority F1.",
         "", "## 1. All labels known", "",
         "mismatch = share of fields whose nearest neighbour has a different label (map, or AlphaEarth + crop).", "",
         "| HUC8s | nearest field, km (median) | mismatch map | mismatch AE | map 1-NN macro-F1 | map 1-NN minority F1 "
         "| map 1-NN acc | map 10-NN macro-F1 | map 10-NN minority F1 | map 10-NN acc |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for z, x in g.iterrows():
        L.append(f"| {z} | {x.km_nearest:.2f} | {x.mismatch_map:.3f} | {x.mismatch_ae:.3f} | {x.f1_map1:.3f} "
                 f"| {x.minor_map1:.3f} | {x.acc_map1:.3f} | {x.f1_map10:.3f} | {x.minor_map10:.3f} | {x.acc_map10:.3f} |")
    L += ["", "Touching fields (majority label of the touching fields):", "",
          "| HUC8s | reach | touching acc (reached fields) | AlphaEarth 1-NN acc (same fields) |", "|---|---:|---:|---:|"]
    for z, x in g.iterrows():
        L.append(f"| {z} | {x.touch_reach:.3f} | {x.touch_acc:.3f} | {x.ae1_acc_on_touch:.3f} |")
    if "f1_F_cv" in g:
        x = g.loc["test"]
        L += ["", "Test zones, 5-fold (each field predicted without its own label; 80% of the labels known):", "",
              "| model | macro-F1 | minority F1 | accuracy |", "|---|---:|---:|---:|",
              f"| F (AlphaEarth + crop) | {x.f1_F_cv:.3f} | {x.minor_F_cv:.3f} | {x.acc_F_cv:.3f} |",
              f"| F + map neighbours | {x.f1_Fmap_cv:.3f} | {x.minor_Fmap_cv:.3f} | {x.acc_Fmap_cv:.3f} |",
              f"| map 1-NN (all other labels) | {x.f1_map1:.3f} | {x.minor_map1:.3f} | {x.acc_map1:.3f} |"]
    mis = [c for c in d.columns if c.startswith("mis|")]
    L += ["", "### Per class: share of the class's fields whose nearest field on the map has another label", "",
          "In brackets: how many HUC8s have the class with enough fields.", "",
          "| HUC8s | " + " | ".join(c[4:] for c in mis) + " |", "|---|" + "---:|" * len(mis)]
    for z, gg in d.groupby("zone", sort=False):
        L.append(f"| {z} | " + " | ".join(
            f"{gg[c].mean():.3f} ({gg[c].notna().sum()})" if gg[c].notna().any() else "-" for c in mis) + " |")

    if len(bd):
        hm = bd.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True).groupby(["pick", "budget"]).mean()
        L += ["", "## 2. At our budgets (test zones, fields not picked)", "",
              "rho = share of the fields not picked whose nearest pick has a different label (map / AlphaEarth).",
              f"map nearest = label of the nearest pick on the map. F + map = F with the class shares of the {a.m} "
              "nearest picks on the map and the log mean distance to them.", "",
              "| pick | budget | rho map | rho AE | map nearest macro / minority / acc | F macro / minority / acc "
              "| F + map macro / minority / acc |", "|---|---:|---:|---:|---|---|---|"]
        for (p, b), x in hm.iterrows():
            L.append(f"| {p} | {b:g}% | {x.rho_map:.3f} | {x.rho_ae:.3f} "
                     f"| {x.f1_near:.3f} / {x.minor_near:.3f} / {x.acc_near:.3f} "
                     f"| {x.f1_F:.3f} / {x.minor_F:.3f} / {x.acc_F:.3f} "
                     f"| **{x.f1_Fmap:.3f}** / **{x.minor_Fmap:.3f}** / {x.acc_Fmap:.3f} |")

    L += ["", "## Per HUC8", "", "| HUC8 | group | fields | nearest km | mismatch map | mismatch AE | map 1-NN macro-F1 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for _, x in d.iterrows():
        L.append(f"| {x.huc8} | {x.zone} | {x.fields} | {x.km_nearest:.2f} | {x.mismatch_map:.3f} "
                 f"| {x.mismatch_ae:.3f} | {x.f1_map1:.3f} |")
    (a.out / "spatial_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
