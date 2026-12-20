"""python lastyear/lastyear_test.py --graph GRAPH --out FOLDER [--year 2023] [--tasks irrigation crop fallow]
       [--picks random kmedoids change] [--seeds 5] [--budgets 1 2 3 4 5 7 10 15 20 25 30] [--report-only]

Predict this year's survey from last year's survey, this year's satellite picture and the knowledge graph.
No survey column of this year is used as an input (not CropGroup, Class_Name, LU_Group, Landuse, IRR_Eff, LABEL,
Label_Class); this year's survey gives only the labels of the k picked fields and the scores.

Pool
  farm fields of --year (Landuse Agricultural) with an irrigation method and a crop, AlphaEarth and coordinates.
  One pool for the whole graph, the same pool and picks for every task.
Tasks (labels from this year's survey)
  irrigation  IRR_Method (Flood, Sprinkler, Drip, Dry Crop, Sub-irrigated, None ...)
  crop        Description (Alfalfa, Pasture, Grass Hay, Corn, Fallow/Idle ...)
  fallow      Fallow/Idle or not (Description)
Last year
  the same field in --year - 1: the previous_year link with the largest overlap. Its survey: irrigation method,
  crop, crop group, land-use group, land use (one-hot), plus "has last year" and the overlap. Fields with no
  link get zeros.
Inputs
  now   this year's AlphaEarth A00..A63 (standardised)
  last  now + last year's survey + how much the field's AlphaEarth changed since last year (distance between the
        two standardised pictures; 0 and "has last year" = 0 when there is no last year)
Picks (no labels; the same for every task)
  random, kmedoids (on the "last" inputs), change: half the budget = the fields whose picture changed most
  (fields with no last year first), half = kmedoids on the rest.
Models (each trained only on the picked labels)
  Copy        last year's label (fields with no last year: F + G last)
  Copy + F + G  last year's label as a prior, combined with F + G +last: log P(F + G +last) + log prior, where the
              prior gives last year's class 1 - e and the other classes e / (C - 1); e = share of picked fields whose
              label changed since last year (at least 1 / (k + 1)). It keeps last year's label unless the model
              is sure of a change. Classes no picked field has get a neutral model value (the row's mean), so
              last year's label decides for them.
  F, F + G, RSAGE + G   with inputs "now" and with inputs "last" (G and RSAGE use the usual links: touching,
                        place of use, same right, same source, delivery, and the 10 nearest fields on the map)
Scores
  Full = over all fields (picked fields keep their label): macro-F1 (classes with at least --min-class-fields
  fields), minority F1 (classes under --minor-share % of the pool), accuracy.
  Changed = over the fields not picked whose label differs from last year's: accuracy (Copy gets 0 there by
  definition). This is the honest test: most fields keep last year's label.
Outputs in --out: lastyear_<task>_<pick>.csv (one row per budget and seed, written after each budget, a stopped job
resumes from the budgets done), lastyear.md.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "label_selection"))
sys.path.insert(0, str(HERE.parent / "final"))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common
from common import AE, aef_means, edges
from fg_network import scores
from kg import groups, touching
from kg_attr_test import g_model, ops_for
from sage_g import lg, rsage, softmax
from spatial_check import knn
from vote_test import LINKS, get_pick, region_links

warnings.filterwarnings("ignore", message="Sparse")

TASKS = ["irrigation", "crop", "fallow"]
MODELS = ["COPY", "CFG", "F_now", "FG_now", "RG_now", "F_last", "FG_last", "RG_last"]
MNAME = {"COPY": "Copy last year", "CFG": "Copy + F + G", "F_now": "F", "FG_now": "F + G", "RG_now": "RSAGE + G",
         "F_last": "F +last", "FG_last": "F + G +last", "RG_last": "RSAGE + G +last"}
LAST_COLS = ["IRR_Method", "Description", "CropGroup", "LU_Group", "Landuse"]


def task_label(df: pd.DataFrame, task: str) -> pd.Series:
    if task == "irrigation":
        return df.IRR_Method.astype(str).str.strip()
    if task == "crop":
        return df.Description.astype(str).str.strip()
    return np.where(df.Description.astype(str).str.strip() == "Fallow/Idle", "Fallow", "Not fallow")


def load_pool(graph: Path, year: int, out: Path) -> pd.DataFrame:
    cols = ["id", "year", "Landuse", "IRR_Method", "Description", "lon", "lat"]
    f = pq.read_table(graph / "nodes" / "field.parquet", columns=cols).to_pandas()
    f = f[(f.year == year) & (f.Landuse == "Agricultural")].drop(columns=["Landuse"])
    f = f[f.IRR_Method.notna() & (f.IRR_Method.astype(str).str.strip() != "")
          & f.Description.notna() & (f.Description.astype(str).str.strip() != "")]
    f = f[f.lon.notna() & f.lat.notna()].drop_duplicates("id")
    ae = aef_means(graph, year, out / f"aef_{year}.parquet")
    return f.merge(ae, on="id", how="inner").reset_index(drop=True)


def last_year(graph: Path, f: pd.DataFrame, year: int, out: Path):
    """Per pool row: last year's field id (or NaN), overlap, last year's survey columns, AlphaEarth change."""
    py = pq.read_table(graph / "edges" / "previous_year.parquet").to_pandas()
    py = py[(py.src_type == "field") & (py.dst_type == "field") & (py.year_old == year - 1)]
    py = py[py.src.isin(f.id)].sort_values("iou", ascending=False).drop_duplicates("src")
    old = pq.read_table(graph / "nodes" / "field.parquet", columns=["id", "year"] + LAST_COLS).to_pandas()
    old = old[old.year == year - 1].drop(columns="year").drop_duplicates("id")
    L = f[["id"]].merge(py[["src", "dst", "iou"]].rename(columns={"src": "id", "dst": "old"}), on="id", how="left")
    L = L.merge(old.rename(columns={"id": "old"}), on="old", how="left")
    L["has_last"] = L.old.notna() & L.IRR_Method.notna()
    ae_old = aef_means(graph, year - 1, out / f"aef_{year - 1}.parquet").set_index("id")
    A_now = f[AE].to_numpy(np.float64)
    A_old = ae_old.reindex(L.old)[AE].to_numpy(np.float64)
    mu, sd = A_now.mean(0), A_now.std(0) + 1e-6
    change = np.linalg.norm((A_now - mu) / sd - (A_old - mu) / sd, axis=1)
    L["ae_change"] = np.where(np.isfinite(change), change, np.nan)
    L.loc[~L.has_last, LAST_COLS] = np.nan
    return L


def inputs(f: pd.DataFrame, L: pd.DataFrame):
    x = f[AE].to_numpy(np.float32)
    now = (x - x.mean(0)) / (x.std(0) + 1e-6)
    parts = [now]
    for c in LAST_COLS:
        parts.append(pd.get_dummies(L[c].astype("string").fillna("none"), prefix=c).to_numpy(np.float32))
    ch = L.ae_change.fillna(0).to_numpy(np.float32)
    ch = (ch - ch[L.has_last].mean()) / (ch[L.has_last].std() + 1e-6) * L.has_last.to_numpy()
    parts += [L.has_last.to_numpy(np.float32)[:, None], L.iou.fillna(0).to_numpy(np.float32)[:, None],
              ch.astype(np.float32)[:, None]]
    return now, np.hstack(parts)


def change_pick(km_pick, X, ae_change, has_last, k, seed):
    """Half the budget: biggest AlphaEarth change (no last year first); half: kmedoids on the rest."""
    k1 = k // 2
    score = np.where(has_last, np.nan_to_num(ae_change, nan=0.0), np.inf)
    top = np.argsort(-score, kind="stable")[:k1]
    rest = np.setdiff1d(np.arange(len(X)), top)
    if k - k1 <= 0:
        return top
    sub = np.asarray(km_pick({"X": X[rest]}, k - k1, seed))
    return np.concatenate([top, rest[sub]])


def prepare(graph: Path, year: int, out: Path, tasks, map_k=10, min_class=20, minor_share=10, log=print):
    """Pool, last year, inputs, links and per-task labels: everything a run needs (no picks yet)."""
    t0 = time.time()
    f = load_pool(graph, year, out)
    n = len(f)
    L = last_year(graph, f, year, out)
    Xnow, Xlast = inputs(f, L)
    has = L.has_last.to_numpy()
    log(f"pool {n} fields, with last year {has.mean():.1%}; inputs now {Xnow.shape[1]}, last {Xlast.shape[1]}; "
        f"{time.time() - t0:.0f} s")
    ti, tj = touching(graph, f.id)
    links = region_links(np.arange(n), n, ti, tj, groups(graph, f.id))
    lat0 = np.deg2rad(f.lat.mean())
    Pm = np.c_[f.lon * 111.32 * np.cos(lat0), f.lat * 110.57]
    Inb, _ = knn(Pm - Pm.mean(0), Pm - Pm.mean(0), map_k, np.arange(n))
    ops = ops_for(links, LINKS, Inb, n)
    log(f"graph ready, {time.time() - t0:.0f} s")
    T = {}
    for task in tasks:
        y = pd.Series(task_label(f, task))
        yl = pd.Series(task_label(L.fillna({"Description": "", "IRR_Method": ""}), task))
        classes = np.unique(y)
        yi = np.searchsorted(classes, y.to_numpy())
        idx = {c: i for i, c in enumerate(classes)}
        copy = np.array([idx.get(v, -1) for v in yl])
        copy[~has] = -2                                              # filled per run with F + G last
        cnt = np.bincount(yi, minlength=len(classes))
        keep = set(np.flatnonzero(cnt >= min_class))
        minor = set(np.flatnonzero(cnt / n * 100 < minor_share)) & keep
        changed = has & (copy != yi)
        T[task] = dict(yi=yi, copy=copy, keep=keep, minor=minor, changed=changed, C=len(classes), classes=classes)
        log(f"{task}: {len(classes)} classes ({len(keep)} scored); changed since last year: "
            f"{changed[has].mean():.1%} of fields with last year")
    return dict(f=f, L=L, n=n, Xnow=Xnow, Xlast=Xlast, has=has, links=links, Inb=Inb, ops=ops, T=T)


def make_pick(S, pname, k, seed):
    km = get_pick("kmedoids")
    if pname == "change":
        return change_pick(km, S["Xlast"], S["L"].ae_change.to_numpy(), S["has"], k, seed)
    return np.asarray(get_pick(pname)({"X": S["Xlast"]}, k, seed))


def cfg_proba(S, task, sel, seed):
    """Copy + F + G: posterior over the task's classes for every field (rows sum to 1), and F + G +last alone."""
    d, n, has, k = S["T"][task], S["n"], S["has"], len(sel)
    yi = d["yi"]
    seen, P = common.train_proba(S["Xlast"], yi, sel, seed)
    ys = np.searchsorted(seen, yi[sel])
    PG = np.exp(lg(P) + lg(g_model(P, S["links"], S.get("link_names", LINKS), S["Inb"], sel, ys, seed)))
    PG /= PG.sum(1, keepdims=True)
    Pfull = np.repeat(PG.mean(1, keepdims=True), d["C"], 1)        # classes not in the pick: neutral
    Pfull[:, seen] = PG
    hs = has[sel]
    e = max(float(np.mean(d["copy"][sel][hs] != yi[sel][hs])) if hs.any() else 0.5, 1 / (k + 1))
    prior = np.full((n, d["C"]), e / max(d["C"] - 1, 1))
    ok = d["copy"] >= 0
    prior[np.flatnonzero(ok), d["copy"][ok]] = 1 - e
    prior[~has] = 1.0 / d["C"]
    post = np.log(Pfull) + np.log(prior)
    post = np.exp(post - post.max(1, keepdims=True))
    fg = np.zeros((n, d["C"]))
    fg[:, seen] = PG
    return post / post.sum(1, keepdims=True), fg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids", "change"],
                    choices=["random", "kmedoids", "change"])
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report(a)

    t0 = time.time()
    S = prepare(a.graph, a.year, a.out, a.tasks, a.map_k, a.min_class_fields, a.minor_share,
                log=lambda m: print(m, flush=True))
    f, L, n, Xnow, Xlast, has = S["f"], S["L"], S["n"], S["Xnow"], S["Xlast"], S["has"]
    links, Inb, ops, T = S["links"], S["Inb"], S["ops"], S["T"]
    stats = pd.DataFrame([{"task": t, "n": n, "with_last": has.mean(), "changed": T[t]["changed"][has].mean(),
                           "classes": T[t]["C"]} for t in a.tasks])
    stats.to_csv(a.out / "lastyear_stats.csv", index=False)

    for pname in a.picks:
        paths = {t: a.out / f"lastyear_{t}_{pname}.csv" for t in a.tasks}
        outs, done = {}, None
        for t, p in paths.items():
            old = pd.read_csv(p) if p.exists() else pd.DataFrame()
            outs[t] = old.to_dict("records")
            d = set(old.budget) if len(old) else set()
            done = d if done is None else done & d
        for b in a.budgets:
            if b in done:
                continue
            k = max(1, round(b / 100 * n))
            for s in range(a.seeds):
                sel = make_pick(S, pname, k, s)
                rest = np.ones(n, bool)
                rest[sel] = False
                for task in a.tasks:
                    d = T[task]
                    yi = d["yi"]
                    row = {"pick": pname, "budget": b, "k": k, "seed": s, "n": n}
                    preds = {}
                    for v, X in (("now", Xnow), ("last", Xlast)):
                        seen, P = common.train_proba(X, yi, sel, s)
                        ys = np.searchsorted(seen, yi[sel])
                        PR = softmax(rsage(ops, X, sel, ys, len(seen), s))
                        preds[f"F_{v}"] = seen[P.argmax(1)]
                        preds[f"FG_{v}"] = seen[(lg(P) + lg(g_model(P, links, LINKS, Inb, sel, ys, s))).argmax(1)]
                        preds[f"RG_{v}"] = seen[(lg(PR) + lg(g_model(PR, links, LINKS, Inb, sel, ys, s))).argmax(1)]
                    cp = d["copy"].copy()
                    cp[cp == -2] = preds["FG_last"][cp == -2]
                    preds["COPY"] = cp
                    preds["CFG"] = cfg_proba(S, task, sel, s)[0].argmax(1)
                    ch = d["changed"] & rest
                    for m, p in preds.items():
                        full = p.copy()
                        full[sel] = yi[sel]
                        row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yi, full, d["keep"], d["minor"])
                        row[f"chacc_{m}"] = float(np.mean(p[ch] == yi[ch])) if ch.any() else np.nan
                    row["picked_changed"] = float(d["changed"][sel].mean())
                    outs[task].append(row)
                print(f"  {pname} {b:g}% seed {s}: " + "; ".join(
                    f"{t} copy {outs[t][-1]['f1_COPY']:.3f} / F+G+last {outs[t][-1]['f1_FG_last']:.3f} "
                    f"(changed {outs[t][-1]['chacc_FG_last']:.2f})" for t in a.tasks)
                    + f"; {time.time() - t0:.0f} s", flush=True)
            for t in a.tasks:
                pd.DataFrame(outs[t]).to_csv(paths[t], index=False)
            print(f"{pname} {b:g}% done, {time.time() - t0:.0f} s", flush=True)
    report(a)


def report(a):
    st = pd.read_csv(a.out / "lastyear_stats.csv") if (a.out / "lastyear_stats.csv").exists() else None
    L = [f"# This year from last year: {a.year}", "",
         "No survey column of this year is an input. +last = last year's survey of the same field and how much its "
         "AlphaEarth changed. Full = over all fields (picked keep their label). Changed = accuracy on the fields not "
         "picked whose label differs from last year. Mean over seeds.",
         ""]
    if st is not None:
        L += ["| task | fields | with last year | label changed since last year | classes |", "|---|---:|---:|---:|---:|"]
        L += [f"| {r.task} | {int(r.n):,} | {r.with_last:.1%} | {r.changed:.1%} | {int(r.classes)} |"
              for r in st.itertuples()]
        L.append("")
    for task in TASKS:
        parts = sorted(a.out.glob(f"lastyear_{task}_*.csv"))
        if not parts:
            continue
        d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        hm = d.groupby(["pick", "budget"]).mean(numeric_only=True)
        shown = [m for m in MODELS if m != "COPY"]                       # copying last year is not reported
        for metric, title in (("f1", "full macro-F1"), ("acc", "full accuracy"), ("chacc", "accuracy on changed fields")):
            L += [f"## {task}: {title}", "", "| pick | budget | " + " | ".join(MNAME[m] for m in shown) + " |",
                  "|---|---:|" + "---:|" * len(shown)]
            for (p, b), x in hm.iterrows():
                v = [x.get(f"{metric}_{m}", np.nan) for m in shown]
                best = np.nanmax(v)
                L.append(f"| {p} | {b:g}% | " + " | ".join(f"**{u:.3f}**" if u == best else f"{u:.3f}" for u in v) + " |")
            L.append("")
        L += [f"Share of picked fields that changed since last year ({task}): "
              + ", ".join(f"{p} {g.picked_changed.mean():.1%}" for p, g in d.groupby("pick")), ""]
    (a.out / "lastyear.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
