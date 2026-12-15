"""python final/final_test.py --graph GRAPH --out FOLDER [--picks random kmedoids featprop stratified degree kgcover clustercover] [--seeds 5]
       [--budgets 1 2 3 4 5 7 10 15 20 25 30] [--resume] [--report-only]

Final test, no HUC8s. Every labelled field of the state (year 2023) is one pool. k = budget % of the pool is
picked from the whole pool, label-free (no label is used to pick), by one of these picks:
  random       k fields at random
  kmedoids     clustering: k-means on AlphaEarth + crop, the field nearest each centre
  featprop     FeatProp: kmedoids on graph-smoothed inputs S S X (baselines.py)
  stratified   crop-stratified random: each crop gets its share of k, random inside the crop
  degree       KG degree: the k fields with the most links to other fields (touching + group members of each group
               link: place of use, water right, source, delivery area; a field linked by two link types counts
               twice); ties at random by the seed
  kgcover      KG coverage: greedy on 0.5 x AlphaEarth coverage + 0.5 x network coverage (touching + place of
               use); the same pick for every seed (kgcover_pick.py, without the LP bound)
  clustercover cluster coverage: k-means into k/2 clusters, then clusters bid for the other picks
               (clustercover_pick.py)
Links of degree, kgcover and clustercover are over the whole pool (they may cross HUC8 lines). Every model is trained only on the k picked labels (settings as in label_selection/,
nothing tuned) and predicts every field.

Scores, two ways (mean over --seeds seeds):
  full     over ALL fields of the pool: a picked field counts with its own label (it has been labelled), every
           other field with the model's prediction. This is the score of the finished map.
  unpicked over the fields not picked only (the usual test score; as in label_selection/pooled.py).
Macro-F1 leaves out classes with fewer than --min-class-fields fields in the pool; minority F1 = classes under
--minor-share % of the pool. Significance: each model vs SAGE and vs F + G, paired by seed (Wilcoxon).

Models: F, LGBM (if installed), LP, C&S, GCN, SAGE, F + G (ours), SAGE + G, SAGE + G(F), RSAGE, RSAGE + G,
RSAGE + G(F).
Outputs in --out: final_<pick>.csv (one row per budget and seed, written after each budget; --resume skips
budgets already in it), final.md (from every final_*.csv in --out). Each pick can run as its own job.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "label_selection"))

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
PICKS = ["random", "kmedoids", "featprop", "stratified", "degree", "kgcover", "clustercover"]
PICKNAME = {"random": "random", "kmedoids": "clustering (kmedoids)", "featprop": "FeatProp",
            "stratified": "crop-stratified", "degree": "KG degree", "kgcover": "KG coverage",
            "clustercover": "cluster coverage"}


def link_degree(links, n):
    """Links of each field: distinct touching neighbours + (group size - 1) for each group it is in."""
    ti, tj = links["touching"]
    c = np.unique(np.r_[ti.astype(np.int64) * n + tj, tj.astype(np.int64) * n + ti])
    d = np.bincount(c // n, minlength=n).astype(np.int64)
    for name, (r, g) in links.items():
        if name != "touching" and len(g):
            size = np.bincount(g)
            d += np.bincount(r, weights=size[g] - 1, minlength=n).astype(np.int64)
    return d


def make_pick(name, g, X, links, n):
    if name == "featprop":
        return featprop_pick(g, X)
    if name == "stratified":
        from stratified_pick import pick
        return pick
    if name == "degree":
        d = link_degree(links, n)
        print(f"[degree] fields with no link: {np.mean(d == 0):.0%}; median {int(np.median(d))}, max {d.max()}",
              flush=True)
        return lambda ctx, k, s: np.lexsort((np.random.default_rng(s).random(n), -d))[:k]
    return get_pick(name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids"], choices=PICKS)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild final.md from the csv files")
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
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)

    r = f
    n = len(r)
    classes = np.unique(r.label)
    yi = np.searchsorted(classes, r.label.to_numpy())
    cnt = np.bincount(yi, minlength=len(classes))
    keep = set(np.flatnonzero(cnt >= a.min_class_fields))
    minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
    print(f"pool: {r.huc8.nunique()} HUC8s, {n} fields; classes " + ", ".join(
        f"{c} {v / n * 100:.1f}%" for c, v in zip(classes, cnt)) + "; minority: "
        + ", ".join(classes[i] for i in sorted(minor)), flush=True)
    X = region_inputs(r)
    Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
    Pm = Pm - Pm.mean(0)
    Inb, _ = knn(Pm, Pm, a.map_k, np.arange(n))
    links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
    g = Graph(links, Inb, n)
    ops = link_means(links, Inb, n)
    print(f"graph ready, {time.time() - t0:.0f} s", flush=True)
    ctx = {"X": X, "fields": r.drop(columns="label").reset_index(drop=True), "graph": a.graph}

    for pname in a.picks:
        path = a.out / f"final_{pname}.csv"
        rows, done = [], set()
        if a.resume and path.exists():
            old = pd.read_csv(path)
            rows, done = old.to_dict("records"), set(old.budget)
        pick = make_pick(pname, g, X, links, n)
        for b in a.budgets:
            if b in done:
                continue
            k = max(1, round(b / 100 * n))
            for s in range(a.seeds):
                sel = np.asarray(pick(ctx, k, s))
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
                row = {"pick": pname, "budget": b, "k": k, "seed": s, "n": n, "classes_picked": C}
                for m, p in preds.items():
                    full = seen[p]
                    full[sel] = yi[sel]                       # picked fields carry their own label
                    row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yi, full, keep, minor)
                    row[f"uf1_{m}"], row[f"uminor_{m}"], row[f"uacc_{m}"] = scores(yi[rest], full[rest], keep, minor)
                rows.append(row)
                print(f"  {pname} {b:g}% seed {s}: full macro SAGE {row['f1_SAGE']:.3f}, F + G {row['f1_FG']:.3f}, "
                      f"{time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{pname} {b:g}% done, {time.time() - t0:.0f} s", flush=True)
    report(a)


def report(a):
    parts = sorted(a.out.glob("final_*.csv"))
    print("report from:", ", ".join(x.name for x in parts))
    d = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
    names = [m for m in NAMES if f"f1_{m}" in d]
    hm = d.groupby(["pick", "budget"]).mean(numeric_only=True)
    order = [p for p in PICKS if p in hm.index.get_level_values(0)]
    L = [f"# Final test: whole state as one pool, {int(d.n.iloc[0])} labelled fields, irrigation method, {a.year}",
         "", f"k = budget % of all fields, picked from the whole pool without labels ("
         + ", ".join(PICKNAME[p] for p in order) + "). "
         f"{d.seed.nunique()} seeds. Every model trained only on the k picked labels, fixed settings. Mean over "
         "seeds; best in each row in bold.", "",
         "**Full** = scored on every field: a picked field counts with its own label, every other field with the "
         "prediction (the finished map). **Unpicked** = scored on the fields not picked only.", ""]
    tables = [("f1", "Full: macro-F1"), ("minor", "Full: minority F1"), ("acc", "Full: accuracy"),
              ("uf1", "Unpicked: macro-F1"), ("uminor", "Unpicked: minority F1"), ("uacc", "Unpicked: accuracy")]
    for metric, title in tables:
        L += [f"## {title}", "", "| pick | budget | " + " | ".join(LABEL[m] for m in names) + " |",
              "|---|---:|" + "---:|" * len(names)]
        for p in order:
            for b, x in hm.loc[p].iterrows():
                v = [x[f"{metric}_{m}"] for m in names]
                best = np.nanmax(v)
                L.append(f"| {PICKNAME[p]} | {b:g}% | " + " | ".join(
                    (f"**{u:.3f}**" if u == best else f"{u:.3f}") for u in v) + " |")
        L.append("")
    for p in [p for p in order if p != "random"] if "random" in order else []:
        L += [f"## {PICKNAME[p]} minus random, same model (full macro-F1 / full minority F1)", "",
              "| budget | " + " | ".join(LABEL[m] for m in names) + " |", "|---:|" + "---:|" * len(names)]
        for b in sorted(set(hm.loc["random"].index) & set(hm.loc[p].index)):
            xr, xk = hm.loc[("random", b)], hm.loc[(p, b)]
            L.append(f"| {b:g}% | " + " | ".join(
                f"{xk[f'f1_{m}'] - xr[f'f1_{m}']:+.3f} / {xk[f'minor_{m}'] - xr[f'minor_{m}']:+.3f}" for m in names)
                + " |")
        L.append("")
    for ref in ["SAGE", "FG"]:
        others = [m for m in names if m != ref]
        L += [f"## Each model vs {LABEL[ref]}: seeds where the model is better / Wilcoxon p "
              "(full macro-F1; full minority F1)", "",
              "| pick | budget | " + " | ".join(LABEL[m] for m in others) + " |", "|---|---:|" + "---|" * len(others)]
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
                L.append(f"| {PICKNAME[p]} | {b:g}% | " + " | ".join(cells) + " |")
        L.append("")
    (a.out / "final.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
