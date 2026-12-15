"""python label_selection/proxy_check.py --graph GRAPH --out FOLDER [--budgets 1 2 5] [--random 40] [--kmedoids 10]

Proxy check: can a label-free score tell which of many candidate subsets will give the better F + G?
Step 0 (subset_room.py) found that F + G changes a lot with the subset; step 1 (rare_pick.py) could not build a
better subset from a fixed rule. Here: generate many subsets, score each WITHOUT labels, keep the best-scored one.

HUC8s       the non-test HUC8s with >= --room-min-fields fields (as step 0; the test zones are not touched).
Candidates  per HUC8 and budget: --random random subsets and --kmedoids kmedoids subsets (seeds 0..).
Pseudo-labels (no labels): k-means with c groups on [AlphaEarth + crop, field shape] (rare_pick.space with
            w_shape 1, seed 0), fixed per HUC8; small distinct groups play the part of rare classes.
Proxy scores of a subset (no labels)
  pseudo F + G (c)   F + G trained on the subset with the pseudo-labels of its fields, macro-F1 over the
                     pseudo-groups on the fields not picked (groups with >= --min-class-fields fields)
  pseudo cover (c)   share of the pseudo-groups (>= --min-class-fields fields) that hold at least one pick
  AE distance        minus the mean distance from a field to its nearest pick (coverage, as kmedoids)
True score  F + G with the real labels (fields not picked), macro-F1 and minority F1.
Report (mean over HUC8s)
  1. Spearman correlation between each proxy and the true score, across the subsets of one HUC8 and budget.
  2. Choosing by the proxy: true score of the subset with the best proxy, minus the kmedoids mean; in how many
     HUC8s it is better (macro / minority) and the worst drop. Two pools: all candidates, and the kmedoids
     subsets only (choosing the k-means seed by the proxy, the safer use).
     For reference: the best subset by the true score (needs labels) and a subset taken at random.
Outputs in --out: proxy_check.md, proxy_check.csv (one row per HUC8, budget, subset).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import spearmanr

import common
from geometry_check import pixel_spread, shape_features
from kg import groups, touching
from kmedoids_pick import pick as kmedoids
from rare_pick import DEV, evaluate, nearest, regions, space, wkmeans
from spatial_check import knn


def pseudo_labels(reg, c):
    Z = space(reg["X"], reg["S"], reg["M"], 1, 0)
    Zt = torch.tensor(Z, device=DEV)
    return nearest(Zt, wkmeans(Zt, torch.ones(len(Z), device=DEV), c, 0)).cpu().numpy()


def pseudo_reg(reg, lab, a):
    cnt = np.bincount(lab)
    keep = set(np.flatnonzero(cnt >= a.min_class_fields))
    return {**reg, "yi": lab, "keep": keep, "minor": set(np.flatnonzero(cnt / len(lab) * 100 < a.minor_share)) & keep}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--room-min-fields", type=int, default=1000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 5])
    ap.add_argument("--random", type=int, default=40)
    ap.add_argument("--kmedoids", type=int, default=10)
    ap.add_argument("--groups", type=int, nargs="+", default=[10, 30], help="numbers of pseudo-groups c")
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("loading fields ...", flush=True)
    f = common.load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    sp = pixel_spread(a.graph, a.year, a.out / f"aef_std_{a.year}.parquet")
    sp = pd.DataFrame({"id": sp.id, "spread_mean": sp[[c for c in sp.columns if c.startswith("S")]].mean(axis=1)})
    f = f.merge(shape_features(a.graph, a.year, f.id, a.out / f"shape_{a.year}.parquet"), on="id", how="left") \
         .merge(sp, on="id", how="left")
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    print(f"graph links ... {time.time() - t0:.0f} s", flush=True)
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    h8s = sorted(size[(size < a.min_fields) & (size >= a.room_min_fields)].index)
    print(f"{len(h8s)} non-test HUC8s; ready, {time.time() - t0:.0f} s", flush=True)
    proxies = [f"pseudo_FG_{c}" for c in a.groups] + [f"pseudo_cover_{c}" for c in a.groups] + ["ae_cover"]

    rows = []
    for h8, reg in regions(f, h8s, ti, tj, gr, lat0, a):
        n = reg["n"]
        plabs = {c: pseudo_labels(reg, c) for c in a.groups}
        pregs = {c: pseudo_reg(reg, plabs[c], a) for c in a.groups}
        for b in a.budgets:
            k = max(1, round(b / 100 * n))
            subsets = [("random", s, np.random.default_rng(1000 + s).choice(n, k, replace=False))
                       for s in range(a.random)]
            subsets += [("kmedoids", s, np.asarray(kmedoids(reg["ctx"], k, s))) for s in range(a.kmedoids)]
            for i, (kind, s, sel) in enumerate(subsets):
                print(f"  huc8 {h8} budget {b:g}% subset {i + 1}/{len(subsets)}", end="\r", flush=True)
                true = evaluate(reg, sel, 0)
                row = {"huc8": h8, "budget": b, "kind": kind, "seed": s,
                       "true_macro": true["f1_FG"], "true_minor": true["minor_FG"]}
                rest = np.setdiff1d(np.arange(n), sel)
                for c in a.groups:
                    row[f"pseudo_FG_{c}"] = evaluate(pregs[c], sel, 0)["f1_FG"]
                    big = pregs[c]["keep"]
                    row[f"pseudo_cover_{c}"] = len(big & set(plabs[c][sel])) / max(len(big), 1)
                row["ae_cover"] = -float(knn(reg["X"][rest], reg["X"][sel], 1)[1].mean())
                rows.append(row)
            print(f"huc8 {h8} ({n} fields) budget {b:g}% (k {k}) done, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "proxy_check.csv", index=False)

    # ---- 1. correlation
    def corr(g, p, m):
        return spearmanr(g[p], g[m]).correlation if g[p].nunique() > 2 else np.nan
    L = ["# Proxy check: choosing among candidate subsets without labels (F + G, non-test HUC8s)", "",
         f"{len(h8s)} non-test HUC8s with >= {a.room_min_fields} fields; per HUC8 and budget {a.random} random + "
         f"{a.kmedoids} kmedoids subsets. Proxies use no labels; the true score uses the labels (fields not picked).",
         "", "## 1. Spearman correlation between proxy and true F + G score (across subsets; mean over HUC8s)", "",
         "| budget | score | " + " | ".join(proxies) + " |", "|---:|---|" + "---:|" * len(proxies)]
    for b, gb in d.groupby("budget"):
        for m, mn in [("true_macro", "macro"), ("true_minor", "minority")]:
            L.append(f"| {b:g}% | {mn} | " + " | ".join(
                f"{np.nanmean([corr(g, p, m) for _, g in gb.groupby('huc8')]):+.2f}" for p in proxies) + " |")

    # ---- 2. choosing by the proxy
    L += ["", "## 2. Choosing the subset with the best proxy: true F + G score minus the kmedoids mean", "",
          "Pool 'all' = random + kmedoids subsets; pool 'kmedoids' = the kmedoids subsets only (choose the seed).",
          "Cells: gain macro / minority (mean over HUC8s); HUC8s better macro / minority; worst drop macro / minority.", "",
          "| budget | pool | chosen by | gain | HUC8s better | worst drop |", "|---:|---|---|---|---|---|"]
    for b, gb in d.groupby("budget"):
        for pool in ["all", "kmedoids"]:
            for p in proxies + ["true (labels)", "at random"]:
                gm, gn = [], []
                for h8, g in gb.groupby("huc8"):
                    km = g[g.kind == "kmedoids"]
                    cand = g if pool == "all" else km
                    if p == "true (labels)":
                        x = cand.loc[(cand.true_macro + cand.true_minor).idxmax()]
                        gm.append(x.true_macro - km.true_macro.mean()), gn.append(x.true_minor - km.true_minor.mean())
                    elif p == "at random":
                        gm.append(cand.true_macro.mean() - km.true_macro.mean())
                        gn.append(cand.true_minor.mean() - km.true_minor.mean())
                    else:
                        x = cand.loc[cand[p].idxmax()]
                        gm.append(x.true_macro - km.true_macro.mean()), gn.append(x.true_minor - km.true_minor.mean())
                gm, gn = np.array(gm), np.array(gn)
                L.append(f"| {b:g}% | {pool} | {p} | {gm.mean():+.3f} / {gn.mean():+.3f} "
                         f"| {(gm > 0).sum()} / {(gn > 0).sum()} of {len(gm)} | {gm.min():+.3f} / {gn.min():+.3f} |")
    (a.out / "proxy_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
