"""python label_selection/pooled.py --graph GRAPH --out FOLDER [--picks random kmedoids featprop] [--seeds 5]
       [--budgets 1 2 2.5 5 10 15 20 25] [--all] [--resume] [--report-only]

Pooled test: no HUC8s. All fields of the test zones (the HUC8s with >= --min-fields fields; --all = every
labelled field of the state) form ONE region. k = budget % of all of them is picked from the whole pool
(random, kmedoids, FeatProp), every model is trained on those picks, and scored on all fields not picked.
Inputs standardised over the pool, map neighbours and links found over the pool (they may cross HUC8 lines),
classes with fewer than --min-class-fields fields in the pool left out of macro-F1, minority = classes under
--minor-share % of the pool.

Models (columns; settings as in baselines.py and sage_g.py, nothing tuned)
  F, LGBM (if installed), LP, C&S, GCN, SAGE              published baselines (baselines.py)
  F + G                                                  ours (fg_network.py)
  SAGE + G, SAGE + G(F), RSAGE, RSAGE + G, RSAGE + G(F)  sage_g.py
Scores: mean over --seeds seeds. Two ways: over the pool (one F1 per class over all fields), and per HUC8
(the same predictions scored in each HUC8 with the rules of the per-HUC8 tests, then mean over HUC8s; this is the
number to compare with fg_network.md / baselines.md). Significance: each model vs SAGE and vs F + G, paired by seed: seeds where the
model is better, and the two-sided Wilcoxon signed-rank p over the seeds (with 5 seeds p can't go below 0.06:
use --seeds 10 for a test).
Outputs in --out: pooled_<pick>.csv (one row per budget and seed; written after each budget; --resume skips
budgets already in it), pooled.md (from every pooled_*.csv in --out). Each pick can run as its own job.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common
from baselines import Graph, correct_smooth, featprop_pick, gnn, label_prop, lgbm, lightgbm, wilcoxon
from common import load_fields, region_inputs, train_proba
from fg_network import scores
from kg import groups, touching
from sage_g import g_on, lg, link_means, rsage, softmax
from spatial_check import knn
from vote_test import get_pick, region_links

warnings.filterwarnings("ignore", message="Sparse")

NAMES = ["F", "LGBM", "LP", "CS", "GCN", "SAGE", "FG", "SAGEG", "SAGEGF", "RSAGE", "RSAGEG", "RSAGEGF"]
LABEL = {"F": "F", "LGBM": "LGBM", "LP": "LP", "CS": "C&S", "GCN": "GCN", "SAGE": "SAGE", "FG": "F + G",
         "SAGEG": "SAGE + G", "SAGEGF": "SAGE + G(F)", "RSAGE": "RSAGE", "RSAGEG": "RSAGE + G",
         "RSAGEGF": "RSAGE + G(F)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids", "featprop"])
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--all", action="store_true", help="pool every labelled field, not only the test zones")
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild pooled.md from the csv files")
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report(a)

    t0 = time.time()
    print("loading fields ...", flush=True)
    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    zones = list(size.index) if a.all else list(size[size >= a.min_fields].index)
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)

    r = f[f.huc8.isin(zones)]
    n = len(r)
    classes = np.unique(r.label)
    yi = np.searchsorted(classes, r.label.to_numpy())
    cnt = np.bincount(yi, minlength=len(classes))
    keep = set(np.flatnonzero(cnt >= a.min_class_fields))
    minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
    hz = r.huc8.to_numpy()
    per_huc = []                                  # the per-HUC8 rules of the other tests, for each HUC8
    for h in zones:
        m = hz == h
        ch = np.bincount(yi[m], minlength=len(classes))
        kh = set(np.flatnonzero(ch >= a.min_class_fields))
        per_huc.append((m, kh, set(np.flatnonzero(ch / m.sum() * 100 < a.minor_share)) & kh))
    print(f"pool: {len(zones)} HUC8s, {n} fields; classes " + ", ".join(
        f"{c} {v / n * 100:.1f}%" for c, v in zip(classes, cnt)) + f"; minority: "
        + ", ".join(classes[i] for i in sorted(minor)), flush=True)
    X = region_inputs(r)
    Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
    Pm = Pm - Pm.mean(0)
    Inb, _ = knn(Pm, Pm, a.map_k, np.arange(n))
    links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
    g = Graph(links, Inb, n)
    ops = link_means(links, Inb, n)
    print(f"graph ready, {time.time() - t0:.0f} s", flush=True)

    for pname in a.picks:
        path = a.out / f"pooled_{pname}.csv"
        rows, done = [], set()
        if a.resume and path.exists():
            old = pd.read_csv(path)
            rows, done = old.to_dict("records"), set(old.budget)
        pick = featprop_pick(g, X) if pname == "featprop" else get_pick(pname)
        for b in a.budgets:
            if b in done:
                continue
            k = max(1, round(b / 100 * n))
            for s in range(a.seeds):
                sel = np.asarray(pick({"X": X}, k, s))
                rest = np.ones(n, bool)
                rest[sel] = False
                seen, Pk = train_proba(X, yi, sel, s)
                C = len(seen)
                ys = np.searchsorted(seen, yi[sel])
                Ysel = np.eye(C)[ys]
                Y0 = np.zeros((n, C))
                Y0[sel] = Ysel
                GF = g_on(Pk, links, Inb, sel, ys, s)
                PS = softmax(gnn(g, X, sel, ys, C, "sage", s))
                PR = softmax(rsage(ops, X, sel, ys, C, s))
                preds = {"F": Pk.argmax(1),
                         "LP": label_prop(g, Y0).argmax(1),
                         "CS": correct_smooth(g, Pk, sel, Ysel).argmax(1),
                         "GCN": gnn(g, X, sel, ys, C, "gcn", s).argmax(1),
                         "SAGE": PS.argmax(1),
                         "FG": (lg(Pk) + lg(GF)).argmax(1),
                         "SAGEG": (lg(PS) + lg(g_on(PS, links, Inb, sel, ys, s))).argmax(1),
                         "SAGEGF": (lg(PS) + lg(GF)).argmax(1),
                         "RSAGE": PR.argmax(1),
                         "RSAGEG": (lg(PR) + lg(g_on(PR, links, Inb, sel, ys, s))).argmax(1),
                         "RSAGEGF": (lg(PR) + lg(GF)).argmax(1)}
                if lightgbm is not None:
                    preds["LGBM"] = lgbm(X, sel, ys, s).argmax(1)
                row = {"pick": pname, "budget": b, "k": k, "seed": s, "n": n,
                       "classes_picked": C}
                for m, p in preds.items():
                    row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yi[rest], seen[p][rest], keep, minor)
                    hs = np.array([scores(yi[rest & mh], seen[p][rest & mh], kh, mn) for mh, kh, mn in per_huc])
                    row[f"hf1_{m}"], row[f"hminor_{m}"], row[f"hacc_{m}"] = np.nanmean(hs, 0)
                rows.append(row)
                print(f"  {pname} {b:g}% seed {s}: SAGE {row['f1_SAGE']:.3f}, F + G {row['f1_FG']:.3f}, "
                      f"{time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{pname} {b:g}% done, {time.time() - t0:.0f} s", flush=True)
    report(a)


def report(a):
    parts = sorted(a.out.glob("pooled_*.csv"))
    print("report from:", ", ".join(x.name for x in parts))
    d = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
    names = [m for m in NAMES if f"f1_{m}" in d]
    hm = d.groupby(["pick", "budget"]).mean(numeric_only=True)
    order = [p for p in ["random", "kmedoids", "featprop"] if p in hm.index.get_level_values(0)]
    L = [f"# Pooled test (no HUC8s): one region of {int(d.n.iloc[0])} fields, irrigation, {a.year}", "",
         f"k = budget % of the whole pool, picked from the whole pool. {d.seed.nunique()} seeds. All models trained "
         "only on the picks, fixed settings. Scored on all fields not picked; mean over seeds. Best in each row in "
         "bold.", ""]
    tables = [("f1", "Macro-F1"), ("minor", "Minority F1"), ("acc", "Accuracy")]
    if "hf1_F" in d:
        tables += [("hf1", "Macro-F1 scored per HUC8 (mean over HUC8s; comparable with the per-HUC8 tests)"),
                   ("hminor", "Minority F1 scored per HUC8 (comparable with the per-HUC8 tests)"),
                   ("hacc", "Accuracy scored per HUC8 (comparable with the per-HUC8 tests)")]
    for metric, title in tables:
        L += [f"## {title}", "", "| pick | budget | " + " | ".join(LABEL[m] for m in names) + " |",
              "|---|---:|" + "---:|" * len(names)]
        for p in order:
            for b, x in hm.loc[p].iterrows():
                v = [x[f"{metric}_{m}"] for m in names]
                best = np.nanmax(v)
                L.append(f"| {p} | {b:g}% | " + " | ".join((f"**{u:.3f}**" if u == best else f"{u:.3f}") for u in v)
                         + " |")
        L.append("")
    for ref in ["SAGE", "FG"]:
        others = [m for m in names if m != ref]
        L += [f"## Each model vs {LABEL[ref]}: seeds where the model is better / Wilcoxon p (macro-F1; minority F1)",
              "", "| pick | budget | " + " | ".join(LABEL[m] for m in others) + " |",
              "|---|---:|" + "---|" * len(others)]
        for p in order:
            for b in sorted(d[d.pick == p].budget.unique()):
                x = d[(d.pick == p) & (d.budget == b)].sort_values("seed")
                cells = []
                for m in others:
                    part = []
                    for metric in ["f1", "minor"]:
                        dd = (x[f"{metric}_{m}"] - x[f"{metric}_{ref}"]).dropna()
                        pv = f" p {wilcoxon(dd).pvalue:.3f}" if wilcoxon and len(dd) > 1 and (dd != 0).any() else ""
                        part.append(f"{(dd > 0).sum()}/{len(dd)}{pv}")
                    cells.append("; ".join(part))
                L.append(f"| {p} | {b:g}% | " + " | ".join(cells) + " |")
        L.append("")
    (a.out / "pooled.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
