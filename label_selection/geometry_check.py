"""python label_selection/geometry_check.py --graph GRAPH --out FOLDER [--budgets 1 5 25] [--seeds 3]

Geometry check: do the field's size and shape, and the spread of AlphaEarth pixels inside it, add to model F?
All of these are known without labels.

Shape (from the field polygon, projected to metres around the state's mean latitude)
  log area, log perimeter, compactness = 4 pi area / perimeter^2 (1 = circle), elongation = long / short side
  of the minimum rotated rectangle, convexity = area / convex hull area, log number of vertices.
Pixel spread
  standard deviation of each AlphaEarth dimension over the field's pixels (64 values) and log pixel count,
  from <graph>/features/aef/year=<year>/*.parquet (one pass, saved to <out>/aef_std_<year>.parquet).
Models (same model F, common.py; added inputs standardised within the HUC8)
  F                  AlphaEarth + crop (as everywhere)
  F + shape          + the 6 shape values
  F + spread         + the 65 pixel-spread values
  F + shape + spread
  shape only         the 6 shape values + crop (how much shape knows on its own)
1. Ceiling, test zones, 5-fold (each field predicted without its own label).
2. At our budgets (test zones, kmedoids picks, --seeds seeds), scored on the fields not picked:
   more inputs can hurt when there are few labels.
3. Shape and spread by class (test zones pooled): median of each value.
Scoring as everywhere else. Outputs in --out: geometry_check.md, geometry_check.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

import common
from common import AE, class_f1, load_fields, macro, region_inputs, train_predict
from vote_test import get_pick

SHAPE = ["log_area", "log_perimeter", "compactness", "elongation", "convexity", "log_vertices"]


def shape_features(graph: Path, year: int, ids: pd.Series, cache: Path | None = None) -> pd.DataFrame:
    """Shape values of the fields in ids (saved to `cache` once, then read from it)."""
    if cache is not None and cache.exists():
        out = pd.read_parquet(cache)
        if set(ids).issubset(set(out.id)):
            return out[out.id.isin(ids)]
    print("[shape] computing field shapes ...", flush=True)
    g = pq.read_table(graph / "nodes" / "field.parquet", columns=["id", "year", "geometry"]).to_pandas()
    g = g[(g.year == year) & g.id.isin(ids)].drop_duplicates("id")
    geom = shapely.from_wkb(g.geometry.to_numpy())
    lat0 = np.deg2rad(np.nanmean(shapely.get_y(shapely.centroid(geom))))
    geom = shapely.transform(geom, lambda c: c * np.array([111320 * np.cos(lat0), 110570]))   # metres
    area, per = shapely.area(geom), shapely.length(geom)
    rect = shapely.minimum_rotated_rectangle(geom)
    xy, idx = shapely.get_coordinates(shapely.boundary(rect), return_index=True)
    side1, side2 = np.full(len(geom), np.nan), np.full(len(geom), np.nan)
    first, start, cnt = np.unique(idx, return_index=True, return_counts=True)   # idx is sorted: one run per field
    ok = cnt >= 3
    s0 = start[ok]
    side1[first[ok]] = np.linalg.norm(xy[s0 + 1] - xy[s0], axis=1)
    side2[first[ok]] = np.linalg.norm(xy[s0 + 2] - xy[s0 + 1], axis=1)
    hull = shapely.area(shapely.convex_hull(geom))
    out = pd.DataFrame({
        "id": g.id.to_numpy(),
        "log_area": np.log1p(area), "log_perimeter": np.log1p(per),
        "compactness": 4 * np.pi * area / np.maximum(per, 1e-9) ** 2,
        "elongation": np.maximum(side1, side2) / np.maximum(np.minimum(side1, side2), 1e-6),
        "convexity": area / np.maximum(hull, 1e-9),
        "log_vertices": np.log(shapely.get_num_coordinates(geom).astype(float))})
    out["elongation"] = np.log(out.elongation.clip(1, 1e3))
    if cache is not None:
        out.to_parquet(cache, index=False)
        print(f"[shape] {len(out)} fields -> {cache}", flush=True)
    return out


def pixel_spread(graph: Path, year: int, cache: Path) -> pd.DataFrame:
    """id, S00..S63 (std of each AlphaEarth dimension over the field's pixels), log_pixels."""
    if cache.exists():
        return pd.read_parquet(cache)
    parts = sorted((graph / "features" / "aef" / f"year={year}").glob("*.parquet"))
    acc = []
    for i, part in enumerate(parts):
        t = pq.read_table(part, columns=["field", *AE]).to_pandas()
        g = t.groupby("field")
        sq = (t[AE] ** 2).groupby(t.field).sum()
        acc.append(pd.concat([g[AE].sum(), sq.add_suffix("_sq")], axis=1).assign(n=g.size()))
        if (i + 1) % 100 == 0:
            print(f"[spread] {i + 1} / {len(parts)} files")
    s = pd.concat(acc).groupby(level=0).sum()
    n = s["n"].to_numpy()[:, None]
    m = s[AE].to_numpy() / n
    v = np.maximum(s[[f"{c}_sq" for c in AE]].to_numpy() / n - m ** 2, 0)
    out = pd.DataFrame(np.sqrt(v).astype("float32"), columns=[f"S{c[1:]}" for c in AE], index=s.index)
    out["log_pixels"] = np.log(s["n"].to_numpy()).astype("float32")
    out = out.rename_axis("id").reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    print(f"[spread] {len(out)} fields -> {cache}")
    return out


def z(a):
    a = np.nan_to_num(a.astype(np.float32))
    return (a - a.mean(0)) / (a.std(0) + 1e-6)


def scores(y, p, keep, minor):
    f = class_f1(y, p)
    return macro(f, keep), macro(f, minor), float(np.mean(y == p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    sp = pixel_spread(a.graph, a.year, a.out / f"aef_std_{a.year}.parquet")
    SPREAD = [c for c in sp.columns if c != "id"]
    f = f.merge(shape_features(a.graph, a.year, f.id, a.out / f"shape_{a.year}.parquet"), on="id", how="left").merge(sp, on="id", how="left")
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    pick = get_pick("kmedoids")
    print(f"{len(test)} test zones")

    rows, brows = [], []
    t0 = time.time()
    for h8 in test:
        r = f[f.huc8 == h8]
        n = len(r)
        classes = np.unique(r.label)
        yi = np.searchsorted(classes, r.label.to_numpy())
        cnt = np.bincount(yi, minlength=len(classes))
        keep = set(np.flatnonzero(cnt >= a.min_class_fields))
        minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
        X = region_inputs(r)
        Sh, Sp = z(r[SHAPE].to_numpy()), z(r[SPREAD].to_numpy())
        crop = X[:, len(AE):]
        V = {"F": X, "F + shape": np.hstack([X, Sh]), "F + spread": np.hstack([X, Sp]),
             "F + shape + spread": np.hstack([X, Sh, Sp]), "shape only": np.hstack([Sh, crop])}
        # ---- 1. 5-fold
        fold = np.random.default_rng(0).permutation(n) % 5
        for name, XX in V.items():
            p = np.zeros(n, int)
            for k in range(5):
                tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                p[te] = train_predict(XX, yi, tr, k)[te]
            m, mi, ac = scores(yi, p, keep, minor)
            rows.append({"huc8": h8, "model": name, "f1": m, "minor": mi, "acc": ac})
        # ---- 2. at our budgets
        ctx = {"X": X, "fields": r.drop(columns="label").reset_index(drop=True), "extra": None, "graph": a.graph}
        for b in a.budgets:
            k = max(1, round(b / 100 * n))
            for s in range(a.seeds):
                sel = np.asarray(pick(ctx, k, s))
                rest = np.ones(n, bool)
                rest[sel] = False
                for name, XX in V.items():
                    m, mi, ac = scores(yi[rest], train_predict(XX, yi, sel, s)[rest], keep, minor)
                    brows.append({"huc8": h8, "budget": b, "seed": s, "model": name, "f1": m, "minor": mi, "acc": ac})
        print(f"huc8 {h8} ({n} fields) done, {time.time() - t0:.0f} s")
    d, bd = pd.DataFrame(rows), pd.DataFrame(brows)
    d.assign(budget="5-fold").to_csv(a.out / "geometry_check.csv", index=False)
    bd.to_csv(a.out / "geometry_check.csv", mode="a", header=False, index=False)

    order = list(V)
    L = [f"# Geometry check, irrigation, {a.year}", "",
         f"{len(test)} test zones; mean over the HUC8s. Shape = {', '.join(SHAPE)}. "
         "Spread = std of each AlphaEarth dimension over the field's pixels + log pixel count.", "",
         "## 1. Ceiling: 5-fold, all labels (each field predicted without its own label)", "",
         "| model | macro-F1 | minority F1 | accuracy |", "|---|---:|---:|---:|"]
    g = d.groupby("model").mean(numeric_only=True)
    for mname in order:
        x = g.loc[mname]
        L.append(f"| {mname} | {x.f1:.3f} | {x.minor:.3f} | {x.acc:.3f} |")
    hm = bd.groupby(["budget", "model", "huc8"]).mean(numeric_only=True).groupby(["budget", "model"]).mean()
    L += ["", f"## 2. At our budgets (kmedoids picks, {a.seeds} seeds, fields not picked): macro / minority / acc", "",
          "| budget | " + " | ".join(order) + " |", "|---:|" + "---|" * len(order)]
    for b in a.budgets:
        L.append(f"| {b:g}% | " + " | ".join(
            f"{hm.loc[(b, m)].f1:.3f} / {hm.loc[(b, m)].minor:.3f} / {hm.loc[(b, m)].acc:.3f}" for m in order) + " |")
    T = f[f.huc8.isin(test)]
    cols = SHAPE + ["log_pixels"]
    T = T.assign(spread_mean=T[[c for c in SPREAD if c != "log_pixels"]].mean(axis=1))
    cols.append("spread_mean")
    med = T.groupby("label")[cols].median()
    L += ["", "## 3. Median by class (test zones pooled)", "",
          "| class | fields | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    nn = T.label.value_counts()
    for c, x in med.iterrows():
        L.append(f"| {c} | {nn[c]} | " + " | ".join(f"{x[k]:.3f}" for k in cols) + " |")
    L += ["", "## Per HUC8, 5-fold macro-F1", "", "| HUC8 | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    for h8, gg in d.groupby("huc8"):
        gg = gg.set_index("model")
        L.append(f"| {h8} | " + " | ".join(f"{gg.loc[m].f1:.3f}" for m in order) + " |")
    (a.out / "geometry_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
