"""python label_selection/uncertainty.py --graph GRAPH --out FOLDER [--budgets 1 5 25] [--seeds 3]

Uncertainty: does the method make the results more reliable, and are its confidences trustworthy?

A. Reliability of the result (from fg_network.csv in --out: 11 test zones, 10 seeds, random and kmedoids picks)
   For each method (pick + F, pick + F + G, pick + agent) and budget, per test zone over the seeds:
   std = spread of the score across seeds, worst = the worst seed, range = best - worst; then mean over zones.
   A smaller spread and a better worst seed = less luck in the map you get.
B. Trust in each field's prediction (run here; test zones, kmedoids and random picks, --budgets, --seeds seeds)
   Probabilities of F (softmax) and of F + G (softmax of log P_F + log P_G, gamma 1), on the fields not picked:
   accuracy           share right
   mean entropy       average uncertainty of the predictions (lower = more certain)
   NLL                mean -log probability of the true class (lower = better probabilities)
   ECE                calibration error: |accuracy - confidence| over 10 confidence bins, weighted by size
   top / bottom 20%   accuracy of the 20% most / least confident fields
   errors in 10 / 20% share of all wrong predictions that are among the 10% / 20% least confident fields
                      (a field check on those fields finds this share of the errors; random would find 10 / 20%)
   minority in 20%    share of the minority-class fields (that F + G gets wrong) found in the 20% least confident
   Reliability table (pooled): confidence bins, fields, mean confidence, accuracy, for F and F + G.
Outputs in --out: uncertainty.md, uncertainty.csv (part B, one row per HUC8, pick, budget, seed, model).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common
from fg_network import GRAPHS, neighbour_means, train_g
from geometry_check import pixel_spread, shape_features
from kg import groups, touching
from kmedoids_pick import pick as kmedoids
from rare_pick import regions
from common import train_proba

BINS = np.linspace(0, 1, 11)


def probs(reg, sel, seed):
    """Classes seen, P_F and P_F+G for every field (columns = classes seen)."""
    X, yi, links, Inb = reg["X"], reg["yi"], reg["links"], reg["Inb"]
    seen, Pk = train_proba(X, yi, sel, seed)
    if len(seen) == 1:
        return seen, Pk, Pk
    ys = np.searchsorted(seen, yi[sel])
    Pc = Pk.astype(np.float64).copy()
    Pc[sel] = np.eye(len(seen))[ys]
    M = np.stack([neighbour_means(links, Inb, Pc)[g] for g in GRAPHS], 1)
    G = train_g(M, sel, ys, seed)[0]
    z = np.log(np.clip(Pk, 1e-8, 1)) + np.log(np.clip(G, 1e-8, 1))
    z = np.exp(z - z.max(1, keepdims=True))
    return seen, Pk, z / z.sum(1, keepdims=True)


def trust(P, y_idx, right, minor_mask):
    """Metrics of one set of predictions (P: fields x classes seen; y_idx: true class column or -1 if unseen)."""
    conf = P.max(1)
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
    py = np.where(y_idx >= 0, P[np.arange(len(P)), np.clip(y_idx, 0, None)], 1e-8)
    b = np.clip(np.digitize(conf, BINS) - 1, 0, 9)
    ece = sum(abs(right[b == i].mean() - conf[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())
    order = np.argsort(conf)                         # least confident first
    n = len(P)
    lo10, lo20, hi20 = order[:max(1, n // 10)], order[:max(1, n // 5)], order[-max(1, n // 5):]
    wrong = ~right
    out = {"accuracy": right.mean(), "entropy": ent.mean(), "nll": -np.log(np.clip(py, 1e-8, 1)).mean(), "ece": ece,
           "acc_top20": right[hi20].mean(), "acc_bottom20": right[lo20].mean(),
           "err_in10": wrong[lo10].sum() / max(wrong.sum(), 1), "err_in20": wrong[lo20].sum() / max(wrong.sum(), 1)}
    mw = minor_mask & wrong
    out["minor_err_in20"] = mw[lo20].sum() / mw.sum() if mw.sum() else np.nan
    return out, conf, right


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 5, 25])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)
    L = ["# Uncertainty, irrigation, test zones", ""]

    # ---------------- A. reliability across seeds (fg_network.csv)
    fg = a.out / "fg_network.csv"
    if fg.exists():
        d = pd.read_csv(fg)
        meths = [("F", "f1_F", "minor_F"), ("F + G", "f1_FG1", "minor_FG1")]
        if "f1_agent" in d:
            meths.append(("agent", "f1_agent", "minor_agent"))
        L += ["## A. How much the result depends on luck (spread across 10 seeds; from fg_network.csv)", "",
              f"{d.huc8.nunique()} test zones. Per zone over the seeds: std, worst seed, range (best - worst); "
              "then mean over the zones. Lower std / range and a higher worst seed = more reliable.", "",
              "| budget | method | macro: mean / std / worst / range | minority: mean / std / worst / range |",
              "|---:|---|---|---|"]
        for b in sorted(d.budget.unique()):
            for pk in ["random", "kmedoids"]:
                g = d[(d.budget == b) & (d.pick == pk)]
                for mn, cm, cn in meths:
                    s = g.groupby("huc8").agg(mm=(cm, "mean"), ms=(cm, "std"), mw=(cm, "min"), mx=(cm, "max"),
                                              nm=(cn, "mean"), ns=(cn, "std"), nw=(cn, "min"), nx=(cn, "max")).mean()
                    L.append(f"| {b:g}% | {pk} + {mn} | {s.mm:.3f} / {s.ms:.3f} / {s.mw:.3f} / {s.mx - s.mw:.3f} "
                             f"| {s.nm:.3f} / {s.ns:.3f} / {s.nw:.3f} / {s.nx - s.nw:.3f} |")
        L.append("")
    else:
        L += ["## A. skipped: no fg_network.csv in --out (run fg_network.py --top 11 first)", ""]

    # ---------------- B. trust in each prediction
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
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    test = sorted(size[size >= a.min_fields].index)
    print(f"{len(test)} test zones; ready, {time.time() - t0:.0f} s", flush=True)

    rows, pooled = [], {}
    for h8, reg in regions(f, test, ti, tj, gr, lat0, a):
        n, yi = reg["n"], reg["yi"]
        for pk in ["random", "kmedoids"]:
            for b in a.budgets:
                k = max(1, round(b / 100 * n))
                for s in range(a.seeds):
                    sel = np.random.default_rng(s).choice(n, k, replace=False) if pk == "random" \
                        else np.asarray(kmedoids(reg["ctx"], k, s))
                    rest = np.ones(n, bool)
                    rest[sel] = False
                    seen, PF, PFG = probs(reg, sel, s)
                    yr = yi[rest]
                    pos = np.searchsorted(seen, yr)
                    y_idx = np.where((pos < len(seen)) & (seen[np.clip(pos, 0, len(seen) - 1)] == yr), pos, -1)
                    minor_mask = np.isin(yr, list(reg["minor"]))
                    for mn, P in [("F", PF[rest]), ("F + G", PFG[rest])]:
                        right = seen[P.argmax(1)] == yr
                        m, conf, rt = trust(P, y_idx, right, minor_mask)
                        rows.append({"huc8": h8, "pick": pk, "budget": b, "seed": s, "model": mn, **m})
                        c = pooled.setdefault((pk, b, mn), [[], []])
                        c[0].append(conf), c[1].append(rt)
            print(f"huc8 {h8} {pk} done, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "uncertainty.csv", index=False)
    h = d.groupby(["pick", "budget", "model", "huc8"]).mean(numeric_only=True).groupby(["pick", "budget", "model"]).mean()
    L += ["## B. Trust in each field's prediction (fields not picked; mean over the test zones)", "",
          f"{len(test)} test zones, {a.seeds} seeds. errors in 10 / 20% = share of all wrong predictions found by checking "
          "the 10 / 20% least confident fields (random checking finds 10 / 20%). minority errors in 20% = the same for "
          "the wrong predictions on minority-class fields.", "",
          "| pick | budget | model | accuracy | mean entropy | NLL | ECE | acc. top 20% | acc. bottom 20% "
          "| errors in 10% | errors in 20% | minority errors in 20% |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (pk, b, mn), x in h.iterrows():
        L.append(f"| {pk} | {b:g}% | {mn} | {x.accuracy:.3f} | {x.entropy:.3f} | {x.nll:.3f} | {x.ece:.3f} "
                 f"| {x.acc_top20:.3f} | {x.acc_bottom20:.3f} | {x.err_in10:.3f} | {x.err_in20:.3f} | {x.minor_err_in20:.3f} |")
    for pk in ["kmedoids"]:
        for b in a.budgets:
            L += ["", f"### Reliability, {pk} picks, {b:g}% (test zones pooled): confidence bin -> fields, mean "
                  "confidence, accuracy", "", "| confidence | F: fields / conf / acc | F + G: fields / conf / acc |",
                  "|---|---|---|"]
            cells = {}
            for mn in ["F", "F + G"]:
                conf = np.concatenate(pooled[(pk, b, mn)][0])
                rt = np.concatenate(pooled[(pk, b, mn)][1])
                bb = np.clip(np.digitize(conf, BINS) - 1, 0, 9)
                cells[mn] = [(int((bb == i).sum()), conf[bb == i].mean() if (bb == i).any() else np.nan,
                              rt[bb == i].mean() if (bb == i).any() else np.nan) for i in range(10)]
            for i in range(10):
                if cells["F"][i][0] + cells["F + G"][i][0] == 0:
                    continue
                L.append(f"| {BINS[i]:.1f}-{BINS[i + 1]:.1f} | " + " | ".join(
                    f"{c[0]} / {c[1]:.3f} / {c[2]:.3f}" if c[0] else "0 / - / -"
                    for c in (cells["F"][i], cells["F + G"][i])) + " |")
    (a.out / "uncertainty.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
