"""python label_selection/rare_pick.py --graph GRAPH --out FOLDER --mode tune|test [options]

Step 1: a label-free pick aimed at F + G and at the rare classes.
Step 0 (subset_room.py) found that good subsets mainly contain the rare classes, are close to every field in
AlphaEarth, hold typical fields, and (from 5%) are close on the map. Field shape marks two rare classes
(Sub-irrigated and Dry Crop are irregular; Drip is small).

Pick (no labels; theta = w_shape, w_map, beta)
  space    Z = [ X / sqrt(dX),  w_shape * S / sqrt(7),  w_map * M / sqrt(2) ]
           X = model F's inputs (standardised AlphaEarth + one-hot crop)
           S = field shape (geometry_check.py: log area, log perimeter, compactness, elongation, convexity,
               log vertices) + mean pixel spread, standardised in the HUC8
           M = map position (km), standardised in the HUC8
           Each block is divided by the root of its size, so w = 1 gives it the weight of the whole X block.
  rarity   field weight u_i = (r_i / median r)^beta, r_i = mean distance in Z to its 10 nearest fields:
           beta > 0 pulls centres toward distinct, thinly populated parts of Z (where small classes sit).
  pick     weighted k-means with k centres on Z (k-means++ start from the seed, weights u), then the field
           nearest each centre (a typical field of its group), as kmedoids_pick.py.
  theta = (0, 0, 0) is exactly kmedoids_pick.py (same picks, same results).
Model     F + G as fg_network.py (gamma = 1), and F alone.
Never worse than kmedoids (as far as can be checked without the test labels)
  --mode tune   the non-test HUC8s with >= --room-min-fields fields (labels used only to score the grid), every
                budget in --tune-budgets, --tune-seeds seeds, every theta in the grid.
                For EACH budget a theta is kept only if, against kmedoids on the same HUC8s and seeds,
                  mean F + G macro-F1 and mean F + G minority F1 are both higher, and
                  it is better in at least --min-win of the HUC8s for macro AND for minority;
                among those, the highest mean gain (macro + minority) / 2. If none passes, that budget keeps
                kmedoids (theta = 0, 0, 0: the same picks, so nothing changes).
                Writes rare_tune.md / .csv and rare_theta.json ({budget: theta}).
  --mode test   the test zones (>= --min-fields), all --budgets, --seeds seeds: kmedoids vs the pick with the
                theta of each budget (the nearest tuned budget). Reports the gain, in how many test zones it is
                better, and the worst drop in any zone. Run it once. Writes rare_test.md / .csv.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import common
from common import class_f1, load_fields, macro, region_inputs, train_proba
from fg_network import GRAPHS, neighbour_means, train_g
from geometry_check import SHAPE, pixel_spread, shape_features
from kg import groups, touching
from kmedoids_pick import pick as kmedoids
from spatial_check import knn
from vote_test import region_links

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 4096


# ---------------------------------------------------------------- the pick
def nearest(X, C):
    best_d = torch.full((len(X),), float("inf"), device=X.device)
    best_i = torch.zeros(len(X), dtype=torch.long, device=X.device)
    for s in range(0, len(C), CHUNK):
        d, i = torch.cdist(X, C[s:s + CHUNK]).min(1)
        better = d < best_d
        best_d[better], best_i[better] = d[better], i[better] + s
    return best_i


def wkmeans(X, w, k, seed, rounds=50):
    """Weighted k-means (k-means++ start with probability ~ weight x squared distance)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(X)
    j = torch.multinomial((w / w.sum()).cpu(), 1, generator=g).item()
    C = [X[j]]
    d2 = ((X - X[j]) ** 2).sum(1)
    for _ in range(1, k):
        p = w * d2
        j = torch.multinomial((p / p.sum()).cpu(), 1, generator=g).item() if p.sum() > 0 else \
            torch.randint(n, (1,), generator=g).item()
        C.append(X[j])
        d2 = torch.minimum(d2, ((X - X[j]) ** 2).sum(1))
    C = torch.stack(C)
    for _ in range(rounds):
        a = nearest(X, C)
        S = torch.zeros_like(C).index_add_(0, a, X * w[:, None])
        cw = torch.zeros(k, device=X.device).index_add_(0, a, w)
        new = torch.where(cw[:, None] > 0, S / cw.clamp(min=1e-12)[:, None], C)
        if torch.allclose(new, C):
            break
        C = new
    return C


def nearest_fields(X, C):
    """The field nearest each centre, each field taken once."""
    taken, out = torch.zeros(len(X), dtype=torch.bool, device=X.device), []
    for s in range(0, len(C), CHUNK):
        D = torch.cdist(C[s:s + CHUNK], X)
        order = D.argsort(1)[:, :50]
        for row in range(len(D)):
            free = order[row][~taken[order[row]]]
            j = free[0].item() if len(free) else int(torch.where(~taken, D[row], float("inf")).argmin())
            taken[j] = True
            out.append(j)
    return np.array(out)


def space(X, S, M, w_shape, w_map):
    parts = [X / np.sqrt(X.shape[1])]
    if w_shape > 0:
        parts.append(w_shape * S / np.sqrt(S.shape[1]))
    if w_map > 0:
        parts.append(w_map * M / np.sqrt(M.shape[1]))
    return np.hstack(parts).astype(np.float32)


def rare_pick(X, S, M, k, seed, w_shape, w_map, beta):
    Z = space(X, S, M, w_shape, w_map)
    Zt = torch.tensor(Z, device=DEV)
    if beta > 0:
        _, D = knn(Z, Z, 10, np.arange(len(Z)))
        r = D.mean(1)
        u = torch.tensor((r / np.median(r)) ** beta, device=DEV, dtype=torch.float32)
    else:
        u = torch.ones(len(Z), device=DEV)
    return nearest_fields(Zt, wkmeans(Zt, u, k, seed))


# ---------------------------------------------------------------- F + G
def scores(y, p, keep, minor):
    f = class_f1(y, p)
    return macro(f, keep), macro(f, minor), float(np.mean(y == p))


def evaluate(reg, sel, seed):
    """Scores of F and F + G (gamma 1) on the fields not picked."""
    X, yi, links, Inb, keep, minor = reg["X"], reg["yi"], reg["links"], reg["Inb"], reg["keep"], reg["minor"]
    rest = np.ones(len(yi), bool)
    rest[sel] = False
    seen, Pk = train_proba(X, yi, sel, seed)
    ys = np.searchsorted(seen, yi[sel])
    Pc = Pk.astype(np.float64).copy()
    Pc[sel] = np.eye(len(seen))[ys]
    M = np.stack([neighbour_means(links, Inb, Pc)[g] for g in GRAPHS], 1)
    G = train_g(M, sel, ys, seed)[0] if len(seen) > 1 else np.ones_like(Pk)
    pfg = (np.log(np.clip(Pk, 1e-8, 1)) + np.log(np.clip(G, 1e-8, 1))).argmax(1)
    out = {}
    out["f1_F"], out["minor_F"], out["acc_F"] = scores(yi[rest], seen[Pk.argmax(1)][rest], keep, minor)
    out["f1_FG"], out["minor_FG"], out["acc_FG"] = scores(yi[rest], seen[pfg][rest], keep, minor)
    out["classes_picked"] = len(seen)
    return out


def regions(f, h8s, ti, tj, gr, lat0, a):
    for h8 in h8s:
        r = f[f.huc8 == h8]
        n = len(r)
        classes = np.unique(r.label)
        yi = np.searchsorted(classes, r.label.to_numpy())
        cnt = np.bincount(yi, minlength=len(classes))
        Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
        Pm = Pm - Pm.mean(0)
        S = np.nan_to_num(r[SHAPE + ["spread_mean"]].to_numpy(np.float32))
        X = region_inputs(r)
        yield h8, {
            "n": n, "X": X, "yi": yi,
            "S": (S - S.mean(0)) / (S.std(0) + 1e-6), "M": (Pm - Pm.mean(0)) / (Pm.std(0) + 1e-6),
            "keep": set(np.flatnonzero(cnt >= a.min_class_fields)),
            "minor": set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & set(np.flatnonzero(cnt >= a.min_class_fields)),
            "links": region_links(r.index.to_numpy(), len(f), ti, tj, gr),
            "Inb": knn(Pm, Pm, a.map_k, np.arange(n))[0],
            "ctx": {"X": X, "fields": None, "extra": None, "graph": a.graph}}


# ---------------------------------------------------------------- main
def pick_theta(reg, k, seed, th):
    if th is None or (th["w_shape"] == 0 and th["w_map"] == 0 and th["beta"] == 0):
        return np.asarray(kmedoids(reg["ctx"], k, seed))
    return rare_pick(reg["X"], reg["S"], reg["M"], k, seed, th["w_shape"], th["w_map"], th["beta"])


def label(th):
    return "kmedoids" if th is None else f"{th['w_shape']:g},{th['w_map']:g},{th['beta']:g}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=["tune", "test"])
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--room-min-fields", type=int, default=1000)
    ap.add_argument("--tune-budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--tune-seeds", type=int, default=2)
    ap.add_argument("--w-shape", type=float, nargs="+", default=[0, 0.5, 1])
    ap.add_argument("--w-map", type=float, nargs="+", default=[0, 0.5, 1])
    ap.add_argument("--beta", type=float, nargs="+", default=[0, 0.5, 1])
    ap.add_argument("--min-win", type=float, default=0.6,
                    help="share of the tuning HUC8s where a theta must beat kmedoids (macro and minority)")
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("loading fields ...", flush=True)
    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    print(f"pixel spread and shapes ... {time.time() - t0:.0f} s", flush=True)
    sp = pixel_spread(a.graph, a.year, a.out / f"aef_std_{a.year}.parquet")
    sp = pd.DataFrame({"id": sp.id, "spread_mean": sp[[c for c in sp.columns if c.startswith("S")]].mean(axis=1)})
    f = f.merge(shape_features(a.graph, a.year, f.id, a.out / f"shape_{a.year}.parquet"), on="id", how="left").merge(sp, on="id", how="left")
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    print(f"graph links ... {time.time() - t0:.0f} s", flush=True)
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    print(f"ready, {time.time() - t0:.0f} s", flush=True)
    rows = []

    if a.mode == "tune":
        h8s = sorted(size[(size < a.min_fields) & (size >= a.room_min_fields)].index)
        grid = [dict(zip(["w_shape", "w_map", "beta"], g)) for g in itertools.product(a.w_shape, a.w_map, a.beta)
                if any(g)]                                              # (0, 0, 0) is kmedoids itself
        print(f"tune: {len(h8s)} non-test HUC8s, {len(grid)} settings + kmedoids, budgets {a.tune_budgets}, "
              f"{a.tune_seeds} seeds")
        for h8, reg in regions(f, h8s, ti, tj, gr, lat0, a):
            for b in a.tune_budgets:
                k = max(1, round(b / 100 * reg["n"]))
                for s in range(a.tune_seeds):
                    for th in [None] + grid:
                        print(f"  huc8 {h8} budget {b:g}% seed {s} setting {label(th)}", end="\r", flush=True)
                        rows.append({"huc8": h8, "budget": b, "seed": s, "pick": label(th),
                                     **evaluate(reg, pick_theta(reg, k, s, th), s)})
                print(f"huc8 {h8} ({reg['n']} fields) budget {b:g}% done, {time.time() - t0:.0f} s", flush=True)
        d = pd.DataFrame(rows)
        d.to_csv(a.out / "rare_tune.csv", index=False)
        sd = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True)
        chosen, L = {}, ["# Step 1, tuning on the non-test HUC8s (F + G)", "",
                         f"{len(h8s)} non-test HUC8s with >= {a.room_min_fields} fields; {a.tune_seeds} seeds. "
                         "setting = w_shape, w_map, beta. A setting is kept for a budget only if its mean macro-F1 "
                         "and minority F1 both beat kmedoids and it beats kmedoids in at least "
                         f"{a.min_win:.0%} of the HUC8s on both; otherwise the budget keeps kmedoids.", "",
                         "| budget | chosen | kmedoids macro / minority | chosen macro / minority | gain | "
                         "HUC8s better (macro / minority) | worst HUC8 drop (macro / minority) |",
                         "|---:|---|---|---|---|---|---|"]
        top = []
        for b in a.tune_budgets:
            kb = sd.loc[("kmedoids", b)]
            best, best_gain = None, -np.inf
            for th in grid:
                x = sd.loc[(label(th), b)]
                dm, dn = (x.f1_FG - kb.f1_FG), (x.minor_FG - kb.minor_FG)
                ok = dm.mean() > 0 and dn.mean() > 0 and (dm > 0).mean() >= a.min_win and (dn > 0).mean() >= a.min_win
                g = (dm.mean() + dn.mean()) / 2
                top.append({"budget": b, "setting": label(th), "gain macro": dm.mean(), "gain minority": dn.mean(),
                            "win macro": (dm > 0).mean(), "win minority": (dn > 0).mean(), "passes": ok})
                if ok and g > best_gain:
                    best, best_gain = th, g
            chosen[f"{b:g}"] = best
            x = sd.loc[(label(best), b)]
            dm, dn = x.f1_FG - kb.f1_FG, x.minor_FG - kb.minor_FG
            L.append(f"| {b:g}% | {label(best)} | {kb.f1_FG.mean():.3f} / {kb.minor_FG.mean():.3f} "
                     f"| {x.f1_FG.mean():.3f} / {x.minor_FG.mean():.3f} | {dm.mean():+.3f} / {dn.mean():+.3f} "
                     f"| {(dm > 0).sum()} / {(dn > 0).sum()} of {len(dm)} | {dm.min():+.3f} / {dn.min():+.3f} |")
        json.dump(chosen, open(a.out / "rare_theta.json", "w"), indent=1)
        tp = pd.DataFrame(top)
        L += ["", "## Every setting (gain over kmedoids, F + G; share of HUC8s better)", "",
              "| budget | setting | gain macro | gain minority | better macro | better minority | passes |",
              "|---:|---|---:|---:|---:|---:|---|"]
        for _, x in tp.sort_values(["budget", "gain minority"], ascending=[True, False]).iterrows():
            L.append(f"| {x.budget:g}% | {x.setting} | {x['gain macro']:+.3f} | {x['gain minority']:+.3f} "
                     f"| {x['win macro']:.0%} | {x['win minority']:.0%} | {'yes' if x.passes else ''} |")
        (a.out / "rare_tune.md").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return

    # ---- test
    chosen = json.load(open(a.out / "rare_theta.json"))
    tuned = np.array([float(b) for b in chosen])
    test = sorted(size[size >= a.min_fields].index)
    print(f"test: {len(test)} test zones, settings per budget {chosen}")
    for h8, reg in regions(f, test, ti, tj, gr, lat0, a):
        for b in a.budgets:
            th = chosen[f"{tuned[np.abs(tuned - b).argmin()]:g}"]
            k = max(1, round(b / 100 * reg["n"]))
            for s in range(a.seeds):
                print(f"  huc8 {h8} budget {b:g}% seed {s}", end="\r", flush=True)
                base = evaluate(reg, pick_theta(reg, k, s, None), s)
                rows.append({"huc8": h8, "budget": b, "seed": s, "pick": "kmedoids", **base})
                new = base if th is None else evaluate(reg, pick_theta(reg, k, s, th), s)
                rows.append({"huc8": h8, "budget": b, "seed": s, "pick": "step1", "setting": label(th), **new})
        print(f"huc8 {h8} ({reg['n']} fields) done, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "rare_test.csv", index=False)
    sd = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True)
    L = ["# Step 1 on the test zones: kmedoids vs the step 1 pick (F + G)", "",
         f"{len(test)} test zones, {a.seeds} seeds, scored on the fields not picked. Settings tuned on the non-test "
         "HUC8s; 'kmedoids' as setting = no setting passed the safety rule, so the picks are the same.", "",
         "| budget | setting | kmedoids + F + G macro / minority | step 1 + F + G macro / minority | gain "
         "| test zones better (macro / minority) | worst zone drop (macro / minority) |", "|---:|---|---|---|---|---|---|"]
    for b in a.budgets:
        th = chosen[f"{tuned[np.abs(tuned - b).argmin()]:g}"]
        kb, x = sd.loc[("kmedoids", b)], sd.loc[("step1", b)]
        dm, dn = x.f1_FG - kb.f1_FG, x.minor_FG - kb.minor_FG
        L.append(f"| {b:g}% | {label(th)} | {kb.f1_FG.mean():.3f} / {kb.minor_FG.mean():.3f} "
                 f"| **{x.f1_FG.mean():.3f} / {x.minor_FG.mean():.3f}** | {dm.mean():+.3f} / {dn.mean():+.3f} "
                 f"| {(dm > 0).sum()} / {(dn > 0).sum()} of {len(dm)} | {dm.min():+.3f} / {dn.min():+.3f} |")
    L += ["", "Model F alone on the same picks (macro / minority):", "", "| budget | kmedoids + F | step 1 + F |",
          "|---:|---|---|"]
    for b in a.budgets:
        kb, x = sd.loc[("kmedoids", b)], sd.loc[("step1", b)]
        L.append(f"| {b:g}% | {kb.f1_F.mean():.3f} / {kb.minor_F.mean():.3f} | {x.f1_F.mean():.3f} / {x.minor_F.mean():.3f} |")
    (a.out / "rare_test.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
