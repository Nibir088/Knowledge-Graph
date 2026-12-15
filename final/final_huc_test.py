"""python final/final_huc_test.py --graph GRAPH --out FOLDER --picks PICK [PICK ...] [--seeds 5]
       [--budgets 1 2 3 4 5 7 10 15 20 25 30] [--report-only]

Final test, per HUC8, one overall score. Every labelled field of the state (year 2023), every HUC8 (no size limit).
Each HUC8 is done on its own: k = budget % of the HUC8's fields (at least 1) is picked inside the HUC8 without
labels, every model is trained only on those picks, with inputs standardised in the HUC8 and links and map
neighbours inside the HUC8, and predicts the HUC8's fields. Then the predictions of all HUC8s are put together
and scored ONCE over all fields of the state (not a mean of per-HUC8 scores):
  full     over ALL fields: a picked field counts with its own label, every other field with the prediction
  unpicked over the fields not picked only
Macro-F1 leaves out classes with fewer than --min-class-fields fields in the state; minority F1 = classes under
--minor-share % of the state. Significance: each model vs SAGE and vs F + G, paired by seed (Wilcoxon).
k total = the sum of k over the HUC8s (a small HUC8 still gets 1 pick, so it can be a bit above budget %).

Picks (all label-free when picking; --picks, one job each):
  random, kmedoids (clustering), featprop, stratified, degree, kgcover, clustercover   as final_test.py
  vopt, vopt_rff, vopt_choose_rff   uncertainty (V-optimal) pick: linear, kernel (1000 random Fourier
                                    features), kernel + choosing among cluster starts (vopt_pick.py)
  rare      rare-class pick (rare_pick.py) with the settings in --rare-theta (from rare_pick.py --mode tune;
            the nearest tuned budget for each budget). Caution: those settings were tuned with the labels of the
            HUC8s with 1000-4999 fields, which are scored here too.
  proxy     seed choosing (proxy_pick.py): 10 kmedoids candidates (seeds 0-9), the one with the best mean rank of
            AlphaEarth cover and pseudo-group cover; the same pick for every seed. Caution: the rule was fixed
            with the labels of the HUC8s under 5000 fields (proxy_check.py), which are scored here too.
  kgcover and proxy give the same pick for every seed (seeds then change the models only).
Models: F, LGBM (if installed), LP, C&S, GCN, SAGE, F + G (ours), SAGE + G, SAGE + G(F), RSAGE, RSAGE + G,
RSAGE + G(F), F + vote (F, replaced by the vote of the strongest link that reaches the field; vote_test.py),
F + map (F with the class shares of the 5 nearest picked fields on the map as inputs; spatial_check.py).
Not here: the agent (agent.py) and the class agent (combine.py): they are trained on other HUC8s' labels, and
here every HUC8 is scored, so they would be scored on their own training labels.

Outputs in --out: preds_<pick>/<huc8>.npz (predictions of one HUC8; a HUC8 already done is skipped, so a job
that stopped can just be run again), final_huc_<pick>.csv (one row per budget and seed, once every HUC8 is done),
final_huc.md (from every final_huc_*.csv in --out).
"""
from __future__ import annotations

import argparse
import json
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
from final_test import link_degree
from kg import groups, touching
from sage_g import g_on, lg, link_means, rsage, softmax
from spatial_check import knn, map_inputs
from vote_test import LINKS, get_pick, region_links, votes

warnings.filterwarnings("ignore", message="Sparse")

NAMES = ["F", "LGBM", "LP", "CS", "GCN", "SAGE", "FG", "SAGEG", "SAGEGF", "RSAGE", "RSAGEG", "RSAGEGF", "FV", "FM"]
LABEL = {"F": "F", "LGBM": "LGBM", "LP": "LP", "CS": "C&S", "GCN": "GCN", "SAGE": "SAGE", "FG": "F + G",
         "SAGEG": "SAGE + G", "SAGEGF": "SAGE + G(F)", "RSAGE": "RSAGE", "RSAGEG": "RSAGE + G",
         "RSAGEGF": "RSAGE + G(F)", "FV": "F + vote", "FM": "F + map"}
PICKS = ["random", "kmedoids", "featprop", "stratified", "degree", "kgcover", "clustercover", "vopt", "vopt_rff",
         "vopt_choose_rff", "rare", "proxy"]
PICKNAME = {"random": "random", "kmedoids": "clustering (kmedoids)", "featprop": "FeatProp",
            "stratified": "crop-stratified", "degree": "KG degree", "kgcover": "KG coverage",
            "clustercover": "cluster coverage", "vopt": "uncertainty (linear)", "vopt_rff": "uncertainty (kernel)",
            "vopt_choose_rff": "uncertainty (kernel, choose)", "rare": "rare-class", "proxy": "seed choosing"}
NEED_SHAPE = {"rare", "proxy"}


def predict_all(X, yi, sel, s, g, links, Inb, ops, Pm, ncls, map_m):
    """Every model trained on the rows sel (labels yi[sel]); predicted class (index into all classes) of every row."""
    n = len(X)
    seen, Pk = train_proba(X, yi, sel, s)
    C = len(seen)
    if C == 1:                                        # one class among the picks: every model predicts it
        return {m: np.full(n, seen[0]) for m in NAMES if m != "LGBM" or lightgbm is not None}
    ys = np.searchsorted(seen, yi[sel])
    Ysel = np.eye(C)[ys]
    Y0 = np.zeros((n, C))
    Y0[sel] = Ysel
    GF = g_on(Pk, links, Inb, sel, ys, s)
    PS = softmax(gnn(g, X, sel, ys, C, "sage", s))
    PR = softmax(rsage(ops, X, sel, ys, C, s))
    p = {"F": Pk.argmax(1),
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
        p["LGBM"] = lgbm(X, sel, ys, s).argmax(1)
    # F + vote (vote_test.py): the strongest link that reaches the field replaces F; a tie goes to F
    lab = np.zeros(n, bool)
    lab[sel] = True
    yl = np.zeros(n, int)
    yl[sel] = ys
    tie = np.zeros((n, C))
    tie[np.arange(n), p["F"]] = 1e-3
    V = votes(links, lab, yl, C)
    best = np.full(n, -1)
    for name in reversed(LINKS):                      # strongest link written last
        reach = V[name].sum(1) > 0
        best[reach] = (V[name] + tie).argmax(1)[reach]
    p["FV"] = np.where(best >= 0, best, p["F"])
    out = {m: seen[v] for m, v in p.items()}
    # F + map (spatial_check.py): F with map-neighbour inputs from the picks
    seenM, PM = train_proba(np.hstack([X, map_inputs(Pm, yi, sel, ncls, map_m)]), yi, sel, s)
    out["FM"] = seenM[PM.argmax(1)]
    return out


def make_pick(name, reg, a):
    """pick(k, seed) for one HUC8."""
    ctx, n = reg["ctx"], reg["n"]
    if name == "featprop":
        f = featprop_pick(reg["g"], reg["X"])
        return lambda k, s: f(ctx, k, s)
    if name == "stratified":
        from stratified_pick import pick
        return lambda k, s: pick(ctx, k, s)
    if name == "degree":
        d = link_degree(reg["links"], n)
        return lambda k, s: np.lexsort((np.random.default_rng(s).random(n), -d))[:k]
    if name == "rare":
        from rare_pick import pick_theta
        chosen = json.load(open(a.rare_theta))
        tuned = np.array([float(b) for b in chosen])
        return lambda k, s, b: pick_theta(reg, k, s, chosen[f"{tuned[np.abs(tuned - b).argmin()]:g}"])
    if name == "proxy":
        from kmedoids_pick import pick as kmedoids
        from proxy_check import pseudo_labels
        from scipy.stats import rankdata
        plab = pseudo_labels(reg, a.groups) if n >= a.groups else np.zeros(n, int)
        big = set(np.flatnonzero(np.bincount(plab) >= a.min_class_fields))
        cache = {}

        def proxy(k, s):
            if k not in cache:
                cand = [np.asarray(kmedoids(ctx, k, c)) for c in range(a.candidates)]
                ae, pc = [], []
                for sel in cand:
                    rest = np.setdiff1d(np.arange(n), sel)
                    ae.append(-float(knn(reg["X"][rest], reg["X"][sel], 1)[1].mean()) if len(rest) else 0.0)
                    pc.append(len(big & set(plab[sel])) / max(len(big), 1))
                rank = (rankdata(ae) + rankdata(pc)) / 2
                cache[k] = cand[int(np.argmax(rank))]            # ties: the lower seed
            return cache[k]
        return proxy
    f = get_pick(name)
    if name.startswith("vopt"):                       # its caches hold the last HUC8 / the other vopt version
        import vopt_pick
        vopt_pick._PURE.clear()
        vopt_pick._FEAT.clear()
    return lambda k, s: f(ctx, k, s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids"], choices=PICKS)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--map-m", type=int, default=5, help="picked map neighbours used as inputs of F + map")
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--rare-theta", type=Path, default=None,
                    help="rare_theta.json of rare_pick.py --mode tune (default: GRAPH/label_selection/rare_theta.json)")
    ap.add_argument("--candidates", type=int, default=10, help="proxy: kmedoids candidates")
    ap.add_argument("--groups", type=int, default=10, help="proxy: pseudo-groups")
    ap.add_argument("--report-only", action="store_true", help="rebuild final_huc.md from the csv files")
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)
    if a.rare_theta is None:
        a.rare_theta = a.graph / "label_selection" / "rare_theta.json"
    if a.report_only:
        return report(a)
    if "rare" in a.picks and not a.rare_theta.exists():
        raise SystemExit(f"rare pick: {a.rare_theta} not found (run label_selection/rare_pick.py --mode tune)")

    t0 = time.time()
    print("loading fields ...", flush=True)
    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    if NEED_SHAPE & set(a.picks):
        from geometry_check import SHAPE, pixel_spread, shape_features
        print(f"pixel spread and shapes ... {time.time() - t0:.0f} s", flush=True)
        sp = pixel_spread(a.graph, a.year, a.out / f"aef_std_{a.year}.parquet")
        sp = pd.DataFrame({"id": sp.id, "spread_mean": sp[[c for c in sp.columns if c.startswith("S")]].mean(axis=1)})
        f = f.merge(shape_features(a.graph, a.year, f.id, a.out / f"shape_{a.year}.parquet"), on="id", how="left") \
             .merge(sp, on="id", how="left")
    lat0 = np.deg2rad(f.lat.mean())
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)

    N = len(f)
    classes = np.unique(f.label)
    yall = np.searchsorted(classes, f.label.to_numpy())
    cnt = np.bincount(yall, minlength=len(classes))
    keep = set(np.flatnonzero(cnt >= a.min_class_fields))
    minor = set(np.flatnonzero(cnt / N * 100 < a.minor_share)) & keep
    size = f.huc8.value_counts()
    hucs = sorted(size.index)
    print(f"state: {len(hucs)} HUC8s ({(size >= 5000).sum()} with >= 5000 fields, {(size < 300).sum()} under 300), "
          f"{N} fields; classes " + ", ".join(f"{c} {v / N * 100:.1f}%" for c, v in zip(classes, cnt))
          + "; minority: " + ", ".join(classes[i] for i in sorted(minor)) + f"; ready {time.time() - t0:.0f} s",
          flush=True)

    for pname in a.picks:
        folder = a.out / f"preds_{pname}"
        folder.mkdir(exist_ok=True)
        for hi, h in enumerate(hucs):
            path = folder / f"{h}.npz"
            if path.exists():
                z = np.load(path)
                if list(z["budgets"]) == list(a.budgets) and int(z["seeds"]) == a.seeds:
                    continue
            th = time.time()
            r = f[f.huc8 == h]
            n = len(r)
            yi = yall[r.index.to_numpy()]
            X = region_inputs(r)
            Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
            Pm = Pm - Pm.mean(0)
            reg = {"n": n, "X": X, "ctx": {"X": X, "fields": r.drop(columns="label").reset_index(drop=True),
                                           "extra": None, "graph": a.graph}}
            if n > 1:
                Inb, _ = knn(Pm, Pm, a.map_k, np.arange(n))
                links = region_links(r.index.to_numpy(), N, ti, tj, gr)
                g = Graph(links, Inb, n)
                ops = link_means(links, Inb, n)
                reg.update(links=links, g=g)
            if pname in NEED_SHAPE:
                S = np.nan_to_num(r[SHAPE + ["spread_mean"]].to_numpy(np.float32))
                reg.update(S=(S - S.mean(0)) / (S.std(0) + 1e-6), M=(Pm - Pm.mean(0)) / (Pm.std(0) + 1e-6))
            pick = make_pick(pname, reg, a) if n > 1 else None
            B, S_ = len(a.budgets), a.seeds
            pred = np.zeros((B, S_, len(NAMES), n), np.int16)
            picked = np.zeros((B, S_, n), bool)
            ks = np.zeros(B, int)
            for bi, b in enumerate(a.budgets):
                k = min(n, max(1, round(b / 100 * n)))
                ks[bi] = k
                for s in range(S_):
                    if k >= n:                        # every field picked: each keeps its own label
                        sel = np.arange(n)
                        P = {m: yi for m in NAMES}
                    else:
                        sel = np.asarray(pick(k, s, b) if pname == "rare" else pick(k, s))
                        P = predict_all(X, yi, sel, s, g, links, Inb, ops, Pm, len(classes), a.map_m)
                    picked[bi, s, sel] = True
                    for mi, m in enumerate(NAMES):
                        pred[bi, s, mi] = P[m] if m in P else -1
            np.savez_compressed(path, budgets=np.array(a.budgets), seeds=a.seeds, k=ks, pred=pred, picked=picked,
                                ids=r.id.to_numpy().astype(str))
            print(f"{pname}: HUC8 {h} ({hi + 1}/{len(hucs)}, {n} fields) done in {time.time() - th:.0f} s, "
                  f"total {time.time() - t0:.0f} s", flush=True)

        # put the HUC8s together and score once over the whole state
        pred = np.zeros((len(a.budgets), a.seeds, len(NAMES), N), np.int16)
        picked = np.zeros((len(a.budgets), a.seeds, N), bool)
        ktot = np.zeros(len(a.budgets), int)
        for h in hucs:
            z = np.load(folder / f"{h}.npz")
            rows = f.index[f.huc8 == h].to_numpy()
            assert (f.id.to_numpy()[rows].astype(str) == z["ids"]).all(), f"HUC8 {h}: field order changed, delete {folder}"
            pred[..., rows], picked[..., rows] = z["pred"], z["picked"]
            ktot += z["k"]
        out = []
        for bi, b in enumerate(a.budgets):
            for s in range(a.seeds):
                sel = picked[bi, s]
                row = {"pick": pname, "budget": b, "k": ktot[bi], "k_share": ktot[bi] / N * 100, "seed": s,
                       "n": N, "hucs": len(hucs)}
                for mi, m in enumerate(NAMES):
                    p = pred[bi, s, mi].astype(int)
                    if (p < 0).any():
                        continue
                    full = np.where(sel, yall, p)
                    row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yall, full, keep, minor)
                    row[f"uf1_{m}"], row[f"uminor_{m}"], row[f"uacc_{m}"] = scores(yall[~sel], full[~sel], keep, minor)
                out.append(row)
        pd.DataFrame(out).to_csv(a.out / f"final_huc_{pname}.csv", index=False)
        print(f"{pname} done, {time.time() - t0:.0f} s", flush=True)
    report(a)


def report(a):
    parts = sorted(a.out.glob("final_huc_*.csv"))
    print("report from:", ", ".join(x.name for x in parts))
    d = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
    names = [m for m in NAMES if f"f1_{m}" in d]
    hm = d.groupby(["pick", "budget"]).mean(numeric_only=True)
    order = [p for p in PICKS if p in hm.index.get_level_values(0)]
    L = [f"# Final test per HUC8, one overall score: {int(d.n.iloc[0])} labelled fields in {int(d.hucs.iloc[0])} "
         f"HUC8s, irrigation method, {a.year}", "",
         "Each HUC8 on its own: k = budget % of the HUC8 (at least 1) picked inside it without labels ("
         + ", ".join(PICKNAME[p] for p in order) + "), every model trained only on those picks and predicting "
         "that HUC8. The predictions of all HUC8s are then scored once over all fields of the state (not a mean "
         f"over HUC8s). {d.seed.nunique()} seeds, mean over seeds; best in each row in bold.", "",
         "**Full** = scored on every field: a picked field counts with its own label, every other field with the "
         "prediction (the finished map). **Unpicked** = scored on the fields not picked only. "
         "k total = picks over all HUC8s (share of all fields).", ""]
    tables = [("f1", "Full: macro-F1"), ("minor", "Full: minority F1"), ("acc", "Full: accuracy"),
              ("uf1", "Unpicked: macro-F1"), ("uminor", "Unpicked: minority F1"), ("uacc", "Unpicked: accuracy")]
    for metric, title in tables:
        L += [f"## {title}", "", "| pick | budget | k total | " + " | ".join(LABEL[m] for m in names) + " |",
              "|---|---:|---:|" + "---:|" * len(names)]
        for p in order:
            for b, x in hm.loc[p].iterrows():
                v = [x[f"{metric}_{m}"] for m in names]
                best = np.nanmax(v)
                L.append(f"| {PICKNAME[p]} | {b:g}% | {int(x.k)} ({x.k_share:.1f}%) | " + " | ".join(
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
    (a.out / "final_huc.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
