"""python label_selection/proxy_pick.py --graph GRAPH --out FOLDER [--candidates 10]

Seed-choosing pick, tested once on the test zones. The rule was fixed from proxy_check.py (non-test HUC8s)
before this run:
  run kmedoids with --candidates seeds (0 .. candidates-1); keep the subset with the best mean rank of two
  label-free scores:
    AlphaEarth cover  minus the mean distance from a field not picked to its nearest pick (AlphaEarth + crop)
    pseudo cover      share of the 10 pseudo-groups (k-means on AlphaEarth + crop + field shape, seed 0;
                      groups with >= --min-class-fields fields) that hold at least one pick
  (ties: the lower seed). Every candidate is a kmedoids pick; no label is used to choose.
Compared with kmedoids as reported everywhere (the mean over the same seeds 0 .. candidates-1). F and G use the
pick's seed, as in fg_network.py, so the kmedoids numbers match the earlier tables.
Report per budget: kmedoids mean, chosen subset, gain, in how many test zones the chosen subset is better, the
worst drop in any zone, and for reference the best subset of the pool by the true score (needs labels).
Outputs in --out: proxy_pick.md, proxy_pick.csv (one row per HUC8, budget, candidate seed).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

import common
from geometry_check import pixel_spread, shape_features
from kg import groups, touching
from kmedoids_pick import pick as kmedoids
from proxy_check import pseudo_labels
from rare_pick import evaluate, regions
from spatial_check import knn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--candidates", type=int, default=10)
    ap.add_argument("--groups", type=int, default=10)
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
    test = sorted(size[size >= a.min_fields].index)
    print(f"{len(test)} test zones; ready, {time.time() - t0:.0f} s", flush=True)

    rows = []
    for h8, reg in regions(f, test, ti, tj, gr, lat0, a):
        n = reg["n"]
        plab = pseudo_labels(reg, a.groups)
        cnt = np.bincount(plab)
        big = set(np.flatnonzero(cnt >= a.min_class_fields))
        for b in a.budgets:
            k = max(1, round(b / 100 * n))
            pool = []
            for s in range(a.candidates):
                print(f"  huc8 {h8} budget {b:g}% candidate {s + 1}/{a.candidates}", end="\r", flush=True)
                sel = np.asarray(kmedoids(reg["ctx"], k, s))
                rest = np.setdiff1d(np.arange(n), sel)
                pool.append({"huc8": h8, "budget": b, "k": k, "seed": s,
                             "ae_cover": -float(knn(reg["X"][rest], reg["X"][sel], 1)[1].mean()),
                             "pseudo_cover": len(big & set(plab[sel])) / max(len(big), 1),
                             **evaluate(reg, sel, s)})
            p = pd.DataFrame(pool)
            p["rank"] = (rankdata(p.ae_cover) + rankdata(p.pseudo_cover)) / 2
            p["chosen"] = False
            p.loc[p["rank"].idxmax(), "chosen"] = True                     # idxmax: the first (lower seed) on ties
            rows.append(p)
            print(f"huc8 {h8} ({n} fields) budget {b:g}% done, {time.time() - t0:.0f} s", flush=True)
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(a.out / "proxy_pick.csv", index=False)

    per = []
    for (h8, b), g in d.groupby(["huc8", "budget"]):
        c = g[g.chosen].iloc[0]
        o = g.loc[(g.f1_FG + g.minor_FG).idxmax()]
        per.append({"huc8": h8, "budget": b, "km_macro": g.f1_FG.mean(), "km_minor": g.minor_FG.mean(),
                    "ch_macro": c.f1_FG, "ch_minor": c.minor_FG, "or_macro": o.f1_FG, "or_minor": o.minor_FG,
                    "km_F": g.f1_F.mean(), "km_Fmin": g.minor_F.mean(), "ch_F": c.f1_F, "ch_Fmin": c.minor_F,
                    "seed": int(c.seed)})
    q = pd.DataFrame(per)
    q["dm"], q["dn"] = q.ch_macro - q.km_macro, q.ch_minor - q.km_minor
    L = ["# Seed-choosing pick on the test zones (F + G)", "",
         f"{len(test)} test zones. kmedoids = mean over seeds 0..{a.candidates - 1} (as in the earlier tables). "
         f"Chosen = the kmedoids seed with the best mean rank of AlphaEarth cover and pseudo cover ({a.groups} groups); "
         "no labels used to choose. Rule fixed on the non-test HUC8s before this run.", "",
         "| budget | kmedoids + F + G macro / minority | **chosen + F + G** macro / minority | gain "
         "| test zones better (macro / minority) | worst zone drop (macro / minority) | best in pool (labels) |",
         "|---:|---|---|---|---|---|---|"]
    for b, g in q.groupby("budget"):
        L.append(f"| {b:g}% | {g.km_macro.mean():.3f} / {g.km_minor.mean():.3f} "
                 f"| **{g.ch_macro.mean():.3f} / {g.ch_minor.mean():.3f}** | {g.dm.mean():+.3f} / {g.dn.mean():+.3f} "
                 f"| {(g.dm > 0).sum()} / {(g.dn > 0).sum()} of {len(g)} | {g.dm.min():+.3f} / {g.dn.min():+.3f} "
                 f"| {g.or_macro.mean():.3f} / {g.or_minor.mean():.3f} |")
    L += ["", "Model F alone on the same picks (macro / minority):", "", "| budget | kmedoids + F | chosen + F |",
          "|---:|---|---|"]
    for b, g in q.groupby("budget"):
        L.append(f"| {b:g}% | {g.km_F.mean():.3f} / {g.km_Fmin.mean():.3f} | {g.ch_F.mean():.3f} / {g.ch_Fmin.mean():.3f} |")
    L += ["", "## Per test zone (F + G macro / minority: kmedoids mean -> chosen; seed chosen)", "",
          "| HUC8 | budget | kmedoids | chosen | gain | seed |", "|---|---:|---|---|---|---:|"]
    for _, x in q.iterrows():
        L.append(f"| {x.huc8} | {x.budget:g}% | {x.km_macro:.3f} / {x.km_minor:.3f} | {x.ch_macro:.3f} / {x.ch_minor:.3f} "
                 f"| {x.dm:+.3f} / {x.dn:+.3f} | {x.seed} |")
    (a.out / "proxy_pick.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
