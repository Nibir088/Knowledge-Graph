"""python final/kg_attr_test.py --graph GRAPH --out FOLDER --picks random [--seeds 5] [--budgets 1 2 3 4 5 7 10 15 20 25 30]
       [--report-only]

Does the model gain from knowing WHAT the fields share, not only THAT they share something?
Same setting as final_test.py: every labelled field of the state (2023) is one pool, k = budget % picked from the
pool without labels (the pick uses the usual inputs only, so every variant gets the same picks), every model
trained only on the picked labels, scored over all fields (picked fields keep their label) and over the fields
not picked.

Two additions from the knowledge graph (no field label, no column derived from the label is used; IRR_Eff,
LABEL and Label_Class of the field table give the irrigation method away and are never read):
  A  attributes (new inputs of every model): for each field, from its water chain
     field <- place of use <- water right <- diversion point (active points only, as kg.py):
       has a place of use, in a delivery area, number of rights and of points (log), share of points by type
       (underground well, surface, spring, other), share of rights by type (company shares, decree / adjudication,
       underground water claim, application), share of points with stock / domestic / municipal use, earliest
       and mean priority year, total flow (cfs, log) and volume (acre-feet, log), place-of-use acres (log);
       from its catchment: slope, max / min elevation, yearly precipitation and temperature, stream order;
       field acres (log). Missing values are 0 after standardising (the has-flags tell them apart).
  S  split links (G and RSAGE learn one weight per link type): "same source" is split by the kind of source
     (well, surface, spring, other), and a new link "same owner" joins fields whose water rights have a
     diversion point with the same owner (owner name upper-cased, punctuation removed).
Variants: base (usual inputs and links), +A, +S, +A+S. Models: F, F + G, RSAGE, RSAGE + G (each variant), and
SAGE (base and +A; its graph has no link types, so S does not change it).
Outputs in --out: kgattr_<pick>.csv (one row per budget and seed, written after each budget, a stopped job
resumes from the budgets done), kgattr.md (from every kgattr_*.csv in --out).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "label_selection"))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common
from baselines import Graph, gnn, wilcoxon
from common import edges, load_fields, region_inputs, train_proba
from fg_network import scores, train_g
from kg import INACTIVE, groups, touching
from sage_g import LinkMean, lg, rsage, softmax
from spatial_check import knn
from vote_test import LINKS, get_pick, region_links

warnings.filterwarnings("ignore", message="Sparse")

BASE = LINKS                                                    # touching, place_of_use, same_right, same_source, delivery
SPLIT = ["touching", "place_of_use", "same_right", "src_well", "src_surface", "src_spring", "src_other", "delivery",
         "same_owner"]
VARIANTS = ["base", "A", "S", "AS"]
VNAME = {"base": "", "A": " +A", "S": " +S", "AS": " +A+S"}
MODELS = ["F", "FG", "RSAGE", "RSAGEG"]
MNAME = {"F": "F", "FG": "F + G", "RSAGE": "RSAGE", "RSAGEG": "RSAGE + G", "SAGE": "SAGE"}


# ---------------------------------------------------------------- knowledge-graph attributes and links
def water_chain(graph, ids):
    """(row, point) of each field and each active diversion point of the rights on its places of use, with the
    point's table; (row, pou) and the place-of-use table."""
    row = pd.Series(np.arange(len(ids)), index=ids.values)
    cov = edges(graph, "covers", "place_of_use", "field")
    cov = cov[cov.dst.isin(row.index)]
    fp = pd.DataFrame({"row": row.loc[cov.dst].to_numpy(), "pou": cov.src.to_numpy()})
    uo = edges(graph, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
    ur = edges(graph, "under_right", "diversion_point", "water_right").rename(columns={"src": "point", "dst": "right"})
    dp = pq.read_table(graph / "nodes" / "diversion_point.parquet",
                       columns=["id", "STATUS", "TYPE", "TYPE_OF_RIGHT", "USES", "PRIORITY", "CFS", "ACFT",
                                "OWNER"]).to_pandas()
    dp = dp[~dp.STATUS.fillna("").isin(INACTIVE) & (dp.TYPE != "Abandonded Well")]
    fr = fp.merge(uo, on="pou")[["row", "right"]].drop_duplicates()
    rp = fr.merge(ur, on="right").merge(dp.rename(columns={"id": "point"}), on="point")
    pou = pq.read_table(graph / "nodes" / "place_of_use.parquet", columns=["id", "ACRES"]).to_pandas()
    return fp.merge(pou.rename(columns={"id": "pou"}), on="pou"), fr, rp


def kind(t):
    return {"Underground": "well", "Surface": "surface", "Spring": "spring"}.get(t, "other")


def attributes(graph, f):
    """n x a matrix of knowledge-graph attributes for the fields f (rows in order), standardised; and names."""
    n = len(f)
    fp, fr, rp = water_chain(graph, f.id)
    A = pd.DataFrame(index=np.arange(n))
    A["has_pou"] = np.isin(A.index, fp.row).astype(float)
    dl = edges(graph, "covers", "delivery_area", "field")
    A["in_delivery"] = f.id.isin(dl.dst).to_numpy().astype(float)
    A["log_rights"] = np.log1p(fr.groupby("row").size()).reindex(A.index).fillna(0)
    pts = rp.drop_duplicates(["row", "point"])
    A["log_points"] = np.log1p(pts.groupby("row").size()).reindex(A.index).fillna(0)
    pts = pts.assign(kind=pts.TYPE.map(kind))
    for k in ["well", "surface", "spring", "other"]:
        A[f"pt_{k}"] = pts.assign(v=pts.kind == k).groupby("row").v.mean().reindex(A.index).fillna(0)
    tor = pts.TYPE_OF_RIGHT.fillna("")
    rtype = {"shares": tor.eq("Water Company Shares"),
             "decree": tor.str.contains("Decree|Adjudication|Diligence"),
             "uwc": tor.eq("Underground Water Claim"),
             "appl": tor.str.contains("Application")}
    for k, v in rtype.items():
        A[f"right_{k}"] = pts.assign(v=v.to_numpy()).groupby("row").v.mean().reindex(A.index).fillna(0)
    uses = pts.USES.fillna("")
    for k, c in [("stock", "S"), ("domestic", "D"), ("municipal", "M")]:
        A[f"use_{k}"] = pts.assign(v=uses.str.contains(c).to_numpy()).groupby("row").v.mean().reindex(A.index).fillna(0)
    yr = pd.to_numeric(pts.PRIORITY.astype(str).str[:4], errors="coerce")
    yr = yr.where((yr >= 1800) & (yr <= 2030))
    g = pts.assign(yr=yr.to_numpy()).groupby("row").yr
    A["prio_min"], A["prio_mean"] = g.min().reindex(A.index), g.mean().reindex(A.index)
    for c in ["CFS", "ACFT"]:
        v = pd.to_numeric(pts[c], errors="coerce").clip(lower=0)
        A[f"log_{c.lower()}"] = np.log1p(pts.assign(v=v.to_numpy()).groupby("row").v.sum(min_count=1)).reindex(A.index)
    ac = pd.to_numeric(fp.ACRES, errors="coerce").clip(lower=0)
    A["log_pou_acres"] = np.log1p(fp.assign(v=ac.to_numpy()).groupby("row").v.max()).reindex(A.index)
    cc = ["Slope", "MaxElevSmo", "MinElevSmo", "precip_mm_yr", "temp_c_yr", "StreamOrde"]
    cat = pq.read_table(graph / "nodes" / "catchment.parquet", columns=["id"] + cc).to_pandas()
    ct = edges(graph, "contains", "catchment", "field").rename(columns={"src": "id", "dst": "field"})
    ct = ct.drop_duplicates("field").merge(cat, on="id").set_index("field")
    for c in cc:
        A[f"catch_{c}"] = pd.to_numeric(ct[c], errors="coerce").reindex(f.id).to_numpy()
    acres = pq.read_table(graph / "nodes" / "field.parquet", columns=["id", "year", "Acres"]).to_pandas()
    acres = acres.drop_duplicates("id").set_index("id").Acres
    A["log_acres"] = np.log1p(pd.to_numeric(acres.reindex(f.id), errors="coerce").clip(lower=0)).to_numpy()
    M = A.to_numpy(np.float64)
    mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
    M = np.nan_to_num((M - mu) / (sd + 1e-6)).astype(np.float32)
    cover = {"place of use": A.has_pou.mean(), "diversion point": (A.log_points > 0).mean(),
             "catchment": np.isfinite(A.catch_Slope).mean()}
    return M, list(A.columns), cover


def owner_key(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    return re.sub(r"\s+", " ", s).strip()


def split_groups(graph, ids):
    """kg.groups plus: same_source split by the kind of source, and same_owner."""
    gr = groups(graph, ids)
    _, _, rp = water_chain(graph, ids)
    src = gr["same_source"].merge(rp[["point", "TYPE"]].drop_duplicates("point"), left_on="group", right_on="point")
    for k in ["well", "surface", "spring", "other"]:
        gr[f"src_{k}"] = src[src.TYPE.map(kind) == k][["row", "group"]]
    own = rp.assign(group=rp.OWNER.map(owner_key))
    gr["same_owner"] = own[own.group != ""][["row", "group"]].drop_duplicates()
    return gr


def nmeans(links, names, Inb, Pc):
    """fg_network.neighbour_means over the link types `names` (+ map)."""
    n, C = Pc.shape
    out = []
    for name in names:
        S, c = np.zeros((n, C)), np.zeros(n)
        if name == "touching":
            i, j = links["touching"]
            np.add.at(S, i, Pc[j]), np.add.at(c, i, 1)
        else:
            r, g = links[name]
            if len(g):
                gs, gc = np.zeros((g.max() + 1, C)), np.bincount(g).astype(float)
                np.add.at(gs, g, Pc[r])
                np.add.at(S, r, gs[g] - Pc[r]), np.add.at(c, r, gc[g] - 1)
        out.append(S / np.maximum(c, 1)[:, None])
    out.append(Pc[Inb].mean(1))
    return np.stack(out, 1)


def g_model(P, links, names, Inb, sel, ys, seed):
    Pc = P.astype(np.float64).copy()
    Pc[sel] = np.eye(P.shape[1])[ys]
    return train_g(nmeans(links, names, Inb, Pc), sel, ys, seed)[0]


def ops_for(links, names, Inb, n):
    ops = [LinkMean("pairs", n, *links["touching"])]
    for name in names[1:]:
        r, g = links[name]
        if len(g):
            ops.append(LinkMean("group", n, r, g))
    ops.append(LinkMean("pairs", n, np.repeat(np.arange(n), Inb.shape[1]), Inb.ravel()))
    return ops


def link_report(links, names, yi, n):
    """Diagnostic only (uses the labels, not part of any model): fields reached and same-label share per link."""
    out = []
    for name in names:
        if name == "touching":
            i, j = links["touching"]
        else:
            r, g = links[name]
            if not len(g):
                out.append((name, 0.0, np.nan, 0))
                continue
            order = np.argsort(g, kind="stable")
            r, g = r[order], g[order]
            size = np.bincount(g)
            small = size[g] <= 200                               # pairs of very large groups: sampled below
            rr, gg = r[small], g[small]
            starts = np.r_[0, np.cumsum(np.bincount(gg, minlength=len(size)))]
            pi, pj = [], []
            for k in np.flatnonzero(np.diff(starts) > 1):
                m = rr[starts[k]:starts[k + 1]]
                a, b = np.meshgrid(m, m)
                keep = a != b
                pi.append(a[keep]), pj.append(b[keep])
            rng = np.random.default_rng(0)
            for k in np.flatnonzero(size > 200):
                m = r[g == k]
                a, b = rng.choice(m, 20000), rng.choice(m, 20000)
                pi.append(a[a != b]), pj.append(b[a != b])
            i = np.concatenate(pi) if pi else np.array([], int)
            j = np.concatenate(pj) if pj else np.array([], int)
        reach = len(np.unique(i)) / n
        out.append((name, reach, float(np.mean(yi[i] == yi[j])) if len(i) else np.nan,
                    int(len(np.unique(links[name][1]))) if name != "touching" else 0))
    return out


# ---------------------------------------------------------------- run
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids"], choices=["random", "kmedoids"])
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--report-only", action="store_true", help="rebuild kgattr.md from the csv files")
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
    n = len(f)
    lat0 = np.deg2rad(f.lat.mean())
    classes = np.unique(f.label)
    yi = np.searchsorted(classes, f.label.to_numpy())
    cnt = np.bincount(yi, minlength=len(classes))
    keep = set(np.flatnonzero(cnt >= a.min_class_fields))
    minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep

    print(f"pool: {n} fields; knowledge-graph attributes and links ... {time.time() - t0:.0f} s", flush=True)
    X = region_inputs(f)
    Aattr, anames, cover = attributes(a.graph, f)
    XA = np.hstack([X, Aattr])
    ti, tj = touching(a.graph, f.id)
    gr = split_groups(a.graph, f.id)
    rows = np.arange(n)
    links = region_links(rows, n, ti, tj, gr)
    Pm = np.c_[f.lon * 111.32 * np.cos(lat0), f.lat * 110.57]
    Inb, _ = knn(Pm - Pm.mean(0), Pm - Pm.mean(0), a.map_k, np.arange(n))
    g = Graph(links, Inb, n)
    ops = {"base": ops_for(links, BASE, Inb, n), "S": ops_for(links, SPLIT, Inb, n)}
    print(f"{len(anames)} attributes; covered: " + ", ".join(f"{k} {v:.0%}" for k, v in cover.items())
          + f"; graph ready, {time.time() - t0:.0f} s", flush=True)
    lr = link_report(links, SPLIT, yi, n)
    L = ["| link | fields reached | linked fields with the same label | groups |", "|---|---:|---:|---:|"]
    L += [f"| {nm} | {r:.1%} | {s:.1%} | {k} |" for nm, r, s, k in lr]
    (a.out / "kgattr_links.md").write_text("# Links (diagnostic, uses the labels)\n\n" + "\n".join(L) + "\n\n"
                                          + "Attributes: " + ", ".join(anames) + "\n")
    print("\n".join(L), flush=True)

    for pname in a.picks:
        path = a.out / f"kgattr_{pname}.csv"
        out, done = [], set()
        if path.exists():
            old = pd.read_csv(path)
            out, done = old.to_dict("records"), set(old.budget)
        pick = get_pick(pname)
        for b in a.budgets:
            if b in done:
                continue
            k = max(1, round(b / 100 * n))
            for s in range(a.seeds):
                sel = np.asarray(pick({"X": X}, k, s))                      # same picks for every variant
                rest = np.ones(n, bool)
                rest[sel] = False
                row = {"pick": pname, "budget": b, "k": k, "seed": s, "n": n}
                preds = {}
                for v in VARIANTS:
                    Xv = XA if "A" in v else X
                    names = SPLIT if "S" in v else BASE
                    seen, P = train_proba(Xv, yi, sel, s)
                    ys = np.searchsorted(seen, yi[sel])
                    C = len(seen)
                    PR = softmax(rsage(ops["S" if "S" in v else "base"], Xv, sel, ys, C, s))
                    preds[f"F{v}"] = seen[P.argmax(1)]
                    preds[f"FG{v}"] = seen[(lg(P) + lg(g_model(P, links, names, Inb, sel, ys, s))).argmax(1)]
                    preds[f"RSAGE{v}"] = seen[PR.argmax(1)]
                    preds[f"RSAGEG{v}"] = seen[(lg(PR) + lg(g_model(PR, links, names, Inb, sel, ys, s))).argmax(1)]
                    if v in ("base", "A"):
                        preds[f"SAGE{v}"] = seen[gnn(g, Xv, sel, ys, C, "sage", s).argmax(1)]
                for m, p in preds.items():
                    full = p.copy()
                    full[sel] = yi[sel]
                    row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yi, full, keep, minor)
                    row[f"uf1_{m}"], row[f"uminor_{m}"], row[f"uacc_{m}"] = scores(yi[rest], full[rest], keep, minor)
                out.append(row)
                print(f"  {pname} {b:g}% seed {s}: F + G {row['f1_FGbase']:.3f} -> +A+S {row['f1_FGAS']:.3f}; "
                      f"RSAGE + G {row['f1_RSAGEGbase']:.3f} -> +A+S {row['f1_RSAGEGAS']:.3f}; "
                      f"{time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(out).to_csv(path, index=False)
            print(f"{pname} {b:g}% done, {time.time() - t0:.0f} s", flush=True)
    report(a)


def report(a):
    parts = sorted(a.out.glob("kgattr_*.csv"))
    d = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
    hm = d.groupby(["pick", "budget"]).mean(numeric_only=True)
    cols = [f"{m}{v}" for m in MODELS for v in VARIANTS] + ["SAGEbase", "SAGEA"]
    lab = {f"{m}{v}": MNAME[m] + VNAME[v] for m in MODELS + ["SAGE"] for v in VARIANTS}
    L = [f"# Knowledge-graph attributes (A) and split links (S): {int(d.n.iloc[0])} fields as one pool, {a.year}", "",
         f"Same picks for every variant; {d.seed.nunique()} seeds, mean. Full = scored over all fields (picked fields "
         "keep their label). +A = water-chain and catchment attributes as inputs; +S = same source split by kind "
         "of source, and a same-owner link. Bold: best in the row.", ""]
    for metric, title in [("f1", "Full macro-F1"), ("minor", "Full minority F1"), ("acc", "Full accuracy")]:
        L += [f"## {title}", "", "| pick | budget | " + " | ".join(lab[c] for c in cols) + " |",
              "|---|---:|" + "---:|" * len(cols)]
        for (p, b), x in hm.iterrows():
            v = [x.get(f"{metric}_{c}", np.nan) for c in cols]
            best = np.nanmax(v)
            L.append(f"| {p} | {b:g}% | " + " | ".join(f"**{u:.3f}**" if u == best else f"{u:.3f}" for u in v) + " |")
        L.append("")
    L += ["## Gain over the same model without A and S (full macro-F1 / full minority F1); seeds better, Wilcoxon p",
          "", "| pick | budget | " + " | ".join(f"{MNAME[m]}{VNAME[v]}" for m in MODELS for v in VARIANTS[1:]) + " |",
          "|---|---:|" + "---|" * (len(MODELS) * 3)]
    for (p, b), x in d.groupby(["pick", "budget"]):
        x = x.sort_values("seed")
        cells = []
        for m in MODELS:
            for v in VARIANTS[1:]:
                dd = x[f"f1_{m}{v}"] - x[f"f1_{m}base"]
                dn = x[f"minor_{m}{v}"] - x[f"minor_{m}base"]
                pv = f", p {wilcoxon(dd).pvalue:.3f}" if wilcoxon and len(dd) > 1 and (dd != 0).any() else ""
                cells.append(f"{dd.mean():+.3f} / {dn.mean():+.3f} ({(dd > 0).sum()}/{len(dd)}{pv})")
        L.append(f"| {p} | {b:g}% | " + " | ".join(cells) + " |")
    L.append("")
    lk = a.out / "kgattr_links.md"
    if lk.exists():
        L += [lk.read_text()]
    (a.out / "kgattr.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
