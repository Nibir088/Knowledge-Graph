"""python label_selection/subset_room.py --graph GRAPH --out FOLDER [--budgets 1 2 5] [--random 50] [--kmedoids 10]

Step 0: how much room does picking have? Is there a subset of k fields on which F + G does much better than
on the kmedoids pick? A diagnostic: the subsets are SCORED with the labels (as an oracle would), and only the
non-test HUC8s are used, so the test zones stay untouched for any picking rule tuned later.

HUC8s     the non-test HUC8s (< --min-fields fields) with at least --room-min-fields fields
          (so that 1% is still >= 10 labels).
Subsets   for each HUC8 and budget: --random random subsets (seeds 1000..) and --kmedoids kmedoids subsets
          (seeds 0..). Model F and G always use seed 0, so the score changes only with the subset.
Model     F + G exactly as fg_network.py (gamma = 1); F alone is also scored.
Scores    on the fields not picked, as everywhere (macro-F1, minority F1, accuracy).
Report (mean over the HUC8s)
  random mean, kmedoids mean, best random, best of all subsets (a lower bound on what a perfect picker
  could reach in that HUC8), and the room = best - kmedoids. Same for F alone.
  What good subsets look like: Spearman correlation, across the subsets of one HUC8, between the F + G
  macro-F1 and properties of the subset (mean over HUC8s):
    no labels needed:  AE distance   mean distance from a field to its nearest pick (AlphaEarth + crop)
                       map distance  mean km from a field to its nearest pick
                       touching      share of fields not picked that touch a pick
                       place of use  share of fields not picked that share a place of use with a pick
                       AE density    mean local density of the picks (1 / mean distance to their 10 nearest
                                     fields): high = typical fields, low = outliers
    labels (only to understand): classes in pick, minority share of the pick
Outputs in --out: subset_room.md, subset_room.csv (one row per HUC8, budget, subset).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

import common
from common import class_f1, load_fields, macro, region_inputs, train_proba
from fg_network import GRAPHS, neighbour_means, train_g
from kg import groups, touching
from kmedoids_pick import pick as kmedoids
from spatial_check import knn
from vote_test import region_links

PROPS = ["ae_dist", "map_dist", "touch", "pou", "density", "classes", "minor_share"]
PROP_NAMES = {"ae_dist": "AE distance", "map_dist": "map distance", "touch": "touching", "pou": "place of use",
              "density": "AE density", "classes": "classes in pick (labels)",
              "minor_share": "minority share of pick (labels)"}


def scores(y, p, keep, minor):
    f = class_f1(y, p)
    return macro(f, keep), macro(f, minor), float(np.mean(y == p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000, help="test zones (left out here) have at least this many")
    ap.add_argument("--room-min-fields", type=int, default=1000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 5])
    ap.add_argument("--random", type=int, default=50)
    ap.add_argument("--kmedoids", type=int, default=10)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    h8s = sorted(size[(size < a.min_fields) & (size >= a.room_min_fields)].index)
    print(f"{len(h8s)} non-test HUC8s with >= {a.room_min_fields} fields")
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)

    rows = []
    t0 = time.time()
    for h8 in h8s:
        r = f[f.huc8 == h8]
        n = len(r)
        classes = np.unique(r.label)
        C = len(classes)
        yi = np.searchsorted(classes, r.label.to_numpy())
        cnt = np.bincount(yi, minlength=C)
        keep = set(np.flatnonzero(cnt >= a.min_class_fields))
        minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
        X = region_inputs(r)
        Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
        Pm = Pm - Pm.mean(0)
        Inb, _ = knn(Pm, Pm, a.map_k, np.arange(n))
        _, Dae = knn(X, X, 10, np.arange(n))
        dens = 1 / (Dae.mean(1) + 1e-6)
        links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
        ctx = {"X": X, "fields": r.drop(columns=["label", "lon", "lat"]).reset_index(drop=True), "extra": None,
               "graph": a.graph}
        for b in a.budgets:
            k = max(1, round(b / 100 * n))
            subsets = [("random", s, np.random.default_rng(1000 + s).choice(n, k, replace=False))
                       for s in range(a.random)]
            subsets += [("kmedoids", s, np.asarray(kmedoids(ctx, k, s))) for s in range(a.kmedoids)]
            for kind, s, sel in subsets:
                rest = np.ones(n, bool)
                rest[sel] = False
                seen, Pk = train_proba(X, yi, sel, 0)
                ys = np.searchsorted(seen, yi[sel])
                Pc = Pk.astype(np.float64).copy()
                Pc[sel] = np.eye(len(seen))[ys]
                M = np.stack([neighbour_means(links, Inb, Pc)[g] for g in GRAPHS], 1)
                G = train_g(M, sel, ys, 0)[0] if len(seen) > 1 else np.ones_like(Pk)
                pfg = (np.log(np.clip(Pk, 1e-8, 1)) + np.log(np.clip(G, 1e-8, 1))).argmax(1)
                row = {"huc8": h8, "fields": n, "budget": b, "k": k, "kind": kind, "seed": s}
                row["f1_F"], row["minor_F"], row["acc_F"] = scores(yi[rest], seen[Pk.argmax(1)][rest], keep, minor)
                row["f1_FG"], row["minor_FG"], row["acc_FG"] = scores(yi[rest], seen[pfg][rest], keep, minor)
                # properties of the subset
                rs = np.flatnonzero(rest)
                row["ae_dist"] = float(knn(X[rs], X[sel], 1)[1].mean())
                row["map_dist"] = float(knn(Pm[rs], Pm[sel], 1)[1].mean())
                lab = ~rest
                i, j = links["touching"]
                row["touch"] = float(np.isin(rs, i[lab[j]]).mean())
                pr, pg = links["place_of_use"]
                row["pou"] = float(np.isin(rs, pr[np.isin(pg, pg[lab[pr]])]).mean())
                row["density"] = float(dens[sel].mean())
                row["classes"] = len(seen)
                row["minor_share"] = float(np.isin(yi[sel], list(minor)).mean()) if minor else np.nan
                rows.append(row)
            print(f"huc8 {h8} ({n} fields) budget {b:g}% (k {k}): {len(subsets)} subsets, {time.time() - t0:.0f} s")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "subset_room.csv", index=False)

    # ---- room per HUC8 and budget, then mean over HUC8s
    def room(g, m):
        rnd, km = g[g.kind == "random"][m], g[g.kind == "kmedoids"][m]
        return pd.Series({"random": rnd.mean(), "kmedoids": km.mean(), "random_p90": rnd.quantile(0.9),
                          "best_random": rnd.max(), "best": g[m].max(), "room": g[m].max() - km.mean()})

    L = ["# Step 0: how much room does picking have? (F + G, non-test HUC8s)", "",
         f"{len(h8s)} non-test HUC8s with >= {a.room_min_fields} fields; per HUC8 and budget: {a.random} random and "
         f"{a.kmedoids} kmedoids subsets, scored with the labels on the fields not picked (F and G use seed 0).",
         "best = best of all subsets in that HUC8: a lower bound on what a perfect picker could reach.",
         "room = best - kmedoids mean. Mean over the HUC8s.", ""]
    for m, title in [("f1_FG", "F + G, macro-F1"), ("minor_FG", "F + G, minority F1"),
                     ("f1_F", "F alone, macro-F1"), ("minor_F", "F alone, minority F1")]:
        t = d.groupby(["budget", "huc8"]).apply(lambda g: room(g, m)).groupby("budget").mean()
        L += [f"## {title}", "", "| budget | random mean | kmedoids mean | random 90th pct | best random | best | room |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
        for b, x in t.iterrows():
            L.append(f"| {b:g}% | {x.random:.3f} | {x.kmedoids:.3f} | {x.random_p90:.3f} | {x.best_random:.3f} "
                     f"| {x.best:.3f} | **{x.room:+.3f}** |")
        L.append("")

    # ---- what good subsets look like
    def corr(g, m, p):
        if g[p].nunique() < 3:
            return np.nan
        return spearmanr(g[m], g[p]).correlation
    L += ["## What good subsets look like", "",
          "Spearman correlation across the subsets of one HUC8 between the score and a property of the subset "
          "(mean over HUC8s). Negative for a distance = closer picks are better.", "",
          "| budget | score | " + " | ".join(PROP_NAMES[p] for p in PROPS) + " |", "|---:|---|" + "---:|" * len(PROPS)]
    for b, gb in d.groupby("budget"):
        for m, mname in [("f1_FG", "F + G macro"), ("minor_FG", "F + G minority")]:
            c = [np.nanmean([corr(g, m, p) for _, g in gb.groupby("huc8")]) for p in PROPS]
            L.append(f"| {b:g}% | {mname} | " + " | ".join(f"{v:+.2f}" for v in c) + " |")

    L += ["", "## Per HUC8 (F + G macro-F1 / minority F1: kmedoids mean -> best)", "",
          "| HUC8 | fields | budget | k | kmedoids | best | room macro | room minority |",
          "|---|---:|---:|---:|---|---|---:|---:|"]
    for (h8, b), g in d.groupby(["huc8", "budget"]):
        km = g[g.kind == "kmedoids"]
        L.append(f"| {h8} | {g.fields.iloc[0]} | {b:g}% | {g.k.iloc[0]} | {km.f1_FG.mean():.3f} / {km.minor_FG.mean():.3f} "
                 f"| {g.f1_FG.max():.3f} / {g.minor_FG.max():.3f} | {g.f1_FG.max() - km.f1_FG.mean():+.3f} "
                 f"| {g.minor_FG.max() - km.minor_FG.mean():+.3f} |")
    (a.out / "subset_room.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
