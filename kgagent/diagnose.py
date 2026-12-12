"""Step diagnose: does the knowledge graph carry the labels, and where / why does AlphaEarth fail? No model is trained.

    python -m kgagent diagnose --work graph_UT_state/splits/huc8/agent

Tasks: fallow (LU_Group) and irrigation (IRR_Method). Two field sets, each scored on its own:
  test        the test split (regions never used in training); AlphaEarth = the final model (pred_<task>.parquet)
  training    the training split; AlphaEarth = out of fold (oof_<task>.parquet: each region predicted by a model
              that never saw it)

Links (partners of a field-year; always another field-year of the same set, the same year, except previous_year)
  adjacent       polygons touch                                         Field -adjacent_to- Field
  adjacent_2     two touching steps away (not touching)
  place_of_use   under the same place-of-use polygon                    PlaceOfUse -covers-> Field
  same_right     under any place of use of the same water right (only places of use linked to a right)
  same_source    under any water right fed by the same active diversion point
  delivery       in the same canal delivery area                        DeliveryArea -covers-> Field
  huc12, huc10   in the same HUC12 / HUC10 watershed: the local reference ("any nearby field")
  previous_year  the same field one year earlier                        Field -previous_year-> Field

Table 1  AlphaEarth per class: how many, recall, precision, F1, and what it says most often when wrong.
Table 2  Where it fails: error rate and macro-F1 per HUC8 and per year.
Table 3  Why it fails: error rate for fields with / without a water link, and with a label changed / unchanged since
         last year; copy-last-year baseline against AlphaEarth on the fields that have last year's label.
Table 4  Do linked fields share the label?
           reached       share of field-years with at least one partner (with a label of this task)
           partners      median number of partners of a reached field
           same label    mean over reached fields of the share of partners with the same true label
           chance        the same if partners were random field-years of the same year in the set
           lift          same label / chance
Table 5  Do AlphaEarth's errors cluster along the link?
           error rate              AlphaEarth error rate on reached fields
           partners wrong, field wrong  mean share of partners AlphaEarth gets wrong, over fields it gets wrong
           partners wrong, field right  the same over fields it gets right
           ratio                   wrong / right (1 = errors not clustered along this link)
Table 6  Could labelled partners fix the errors? (upper bound: every partner labelled, majority vote of their labels)
           same label, AE wrong    mean share of partners with the field's true label, over fields AlphaEarth gets wrong
           fixed                   AlphaEarth wrong and the partners' majority label right (share of reached errors)
           broken                  AlphaEarth right and the partners' majority label wrong (share of reached rights)
           errors fixable          fixed fields / ALL AlphaEarth errors of the set (reach included)
           net                     (fixed - broken) / all field-years of the set: accuracy change if the majority
                                   label replaced AlphaEarth on every reached field

writes <work>/diagnose.md, diagnose.csv (tables 4-6)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import f1s, macro_f1
from .context import Context, edges

TASKS = ["fallow", "irrigation"]
LINKS = ["adjacent", "adjacent_2", "place_of_use", "same_right", "same_source", "delivery", "huc12", "huc10",
         "previous_year"]


def group_sum(r, key, V, N):
    """for each row: sum of V over the OTHER members of every group it belongs to (r = member rows, key = group)."""
    g, codes = pd.factorize(pd.Series(key))
    G = len(codes)
    rg = np.unique(np.asarray(r, np.int64) * G + g)            # a row counts once per group
    r, g = rg // G, rg % G
    out = np.zeros((N, V.shape[1]))
    for k in range(V.shape[1]):
        tot = np.bincount(g, weights=V[r, k], minlength=G)
        out[:, k] = np.bincount(r, weights=tot[g] - V[r, k], minlength=N)
    return out


def pair_sum(i, j, V, N):
    return np.stack([np.bincount(i, weights=V[j, k], minlength=N) for k in range(V.shape[1])], 1)


def links(ctx, ids, log):
    """{name: function V -> partner sums}."""
    N = ctx.N
    out = {}
    i, j = ctx.adj
    out["adjacent"] = lambda V, i=i, j=j: pair_sum(i, j, V, N)
    i2, j2 = ctx.adjacency_rings(2)[2]
    out["adjacent_2"] = lambda V, i=i2, j=j2: pair_sum(i, j, V, N)
    for name, (r, key) in ctx.groups().items():
        out[name] = lambda V, r=r, key=key: group_sum(r, key, V, N)
    pe = edges(ctx.graph, "previous_year", "field", "field")
    pe = pe[pe["src"].isin(ctx.row.index) & pe["dst"].isin(ctx.row.index)]
    pi, pj = ctx.row.loc[pe["src"]].values, ctx.row.loc[pe["dst"]].values
    out["previous_year"] = lambda V, i=pi, j=pj: pair_sum(i, j, V, N)
    log(f"[diagnose] links ready: {list(out)}")
    return out, (pi, pj)


def load(work, st, which):
    """per task: DataFrame (id, year, label, p_*) of the set, in the same row order for both tasks."""
    out = {}
    for t in TASKS:
        if which == "test":
            d = pd.read_parquet(Path(st["pred"]) / f"pred_{t}.parquet")
            d = d[d["split"] == "test"]
        else:
            d = pd.read_parquet(work / f"oof_{t}.parquet")
        out[t] = d.drop_duplicates("id").set_index("id")
    ids = pd.Index(sorted(set().union(*[set(d.index) for d in out.values()])))
    year = pd.concat([d["year"] for d in out.values()]).groupby(level=0).first().reindex(ids)
    return {t: d.reindex(ids) for t, d in out.items()}, pd.Series(ids), year.values.astype(int)


def pct(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def num(x, f="{:.3f}"):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


def table(head, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    return ["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def mean_where(x, m):
    return float(x[m].mean()) if m.any() else np.nan


def run_set(work, st, which, log):
    D, ids, years = load(work, st, which)
    ctx = Context(Path(st["graph"]), ids, years, log)
    N = ctx.N
    L_fun, (pi, pj) = links(ctx, ids, log)
    huc8 = np.array(["huc8:" + h[6:14] if isinstance(h, str) else "(none)" for h in ctx.huc12])
    water = ids.isin(ctx.pou["dst"]).values | ids.isin(ctx.da["dst"]).values
    title = {"test": "Test split (new regions; final AlphaEarth model)",
             "training": "Training split (AlphaEarth out of fold: each region predicted by a model that never saw it)"}
    L, rows = [f"# {title[which]}", ""], []
    for t in TASKS:
        d = D[t]
        pcols = [c for c in d.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        y = d["label"].map({c: k for k, c in enumerate(classes)}).fillna(-1).astype(int).values
        P = d[pcols].to_numpy(np.float64)
        valid = (y >= 0) & ~np.isnan(P).any(1)
        p0 = np.where(valid, np.nan_to_num(P).argmax(1), -1)
        e = valid & (p0 != y)
        n_all, n_err = int(valid.sum()), int(e.sum())
        yv, pv = y[valid], p0[valid]
        L += [f"## {t} ({C} classes): {n_all:,} field-years, AlphaEarth accuracy {1 - n_err / max(n_all, 1):.3f}, "
              f"macro-F1 {macro_f1(yv, pv, C):.3f}", ""]

        # table 1: per class
        f1 = f1s(yv, pv, C)
        r1 = []
        for k, c in enumerate(classes):
            m = yv == k
            if not m.any():
                continue
            wrong = pv[m & (pv != k)]
            top = ""
            if len(wrong):
                w = np.bincount(wrong, minlength=C)
                top = f"{classes[w.argmax()]} ({w.max() / m.sum():.0%})"
            pred_k = pv == k
            prec = (yv[pred_k] == k).mean() if pred_k.any() else np.nan
            r1.append([c, f"{int(m.sum()):,}", pct(m.mean()), num((pv[m] == k).mean()), num(prec), num(f1[k]), top])
        L += ["### 1. AlphaEarth per class", ""] + table(
            ["true class", "n", "share", "recall", "precision", "F1", "most common wrong answer (share of class)"], r1)

        # table 2: where
        r2 = []
        for kind, key in (("HUC8", huc8), ("year", years.astype(str))):
            for g in sorted(set(key[valid])):
                m = valid & (key == g)
                r2.append([f"{kind} {g}", f"{int(m.sum()):,}", pct(e[m].mean()), num(macro_f1(y[m], p0[m], C))])
        L += ["### 2. Where AlphaEarth fails", ""] + table(["group", "n", "error rate", "macro-F1"], r2)

        # table 3: why
        prev = np.full(N, -1)
        ok = valid[pj]
        prev[pi[ok]] = y[pj[ok]]          # last year's label of the same field (-1: none in the set)
        has_prev = valid & (prev >= 0)
        r3 = []
        for name, m in (("with a water link (place of use or delivery)", valid & water),
                        ("without a water link", valid & ~water),
                        ("label same as last year", has_prev & (prev == y)),
                        ("label changed since last year", has_prev & (prev != y)),
                        ("no last-year label in the set", valid & ~has_prev)):
            r3.append([name, f"{int(m.sum()):,}", pct(m.sum() / max(n_all, 1)), pct(e[m].mean()) if m.any() else ""])
        L += ["### 3. Why AlphaEarth fails", ""] + table(["field-years", "n", "share", "AlphaEarth error rate"], r3)
        if has_prev.any():
            m = has_prev
            L += [f"On the {int(m.sum()):,} field-years with last year's label: AlphaEarth accuracy "
                  f"{(p0[m] == y[m]).mean():.3f}, macro-F1 {macro_f1(y[m], p0[m], C):.3f}; copy last year accuracy "
                  f"{(prev[m] == y[m]).mean():.3f}, macro-F1 {macro_f1(y[m], prev[m], C):.3f}.", ""]

        # tables 4-6: links
        OH = np.zeros((N, C))
        OH[np.flatnonzero(valid), y[valid]] = 1
        V = np.c_[valid.astype(float), OH, e.astype(float)]
        freq = {yr: np.bincount(y[valid & (years == yr)], minlength=C) / max((valid & (years == yr)).sum(), 1)
                for yr in np.unique(years)}
        chance_i = np.array([freq[years[k]][y[k]] if valid[k] else np.nan for k in range(N)])
        r4, r5, r6 = [], [], []
        for name in LINKS:
            if name not in L_fun:
                continue
            S = L_fun[name](V)
            n, M, W = S[:, 0], S[:, 1:1 + C], S[:, 1 + C]
            reach = valid & (n > 0)
            nn = np.maximum(n, 1)
            same = M[np.arange(N), np.maximum(y, 0)] / nn
            wrong_share = W / nn
            maj = M.argmax(1)
            fixed = reach & e & (maj == y)
            broken = reach & ~e & (maj != y)
            r = dict(set=which, task=t, link=name, n=n_all, reached=reach.sum() / max(n_all, 1),
                     partners=float(np.median(n[reach])) if reach.any() else np.nan,
                     same=mean_where(same, reach), chance=mean_where(chance_i, reach),
                     error_rate=mean_where(e.astype(float), reach),
                     wrong_if_wrong=mean_where(wrong_share, reach & e), wrong_if_right=mean_where(wrong_share, reach & ~e),
                     same_if_wrong=mean_where(same, reach & e),
                     fixed=fixed.sum() / max((reach & e).sum(), 1), broken=broken.sum() / max((reach & ~e).sum(), 1),
                     fixable=fixed.sum() / max(n_err, 1), net=(fixed.sum() - broken.sum()) / max(n_all, 1))
            r["lift"] = r["same"] / r["chance"] if r["chance"] else np.nan
            r["ratio"] = r["wrong_if_wrong"] / r["wrong_if_right"] if r["wrong_if_right"] else np.nan
            rows.append(r)
            r4.append([name, pct(r["reached"]), num(r["partners"], "{:.0f}"), pct(r["same"]), pct(r["chance"]),
                       num(r["lift"], "{:.2f}")])
            r5.append([name, pct(r["error_rate"]), pct(r["wrong_if_wrong"]), pct(r["wrong_if_right"]),
                       num(r["ratio"], "{:.2f}")])
            r6.append([name, pct(r["same_if_wrong"]), pct(r["fixed"]), pct(r["broken"]), pct(r["fixable"]),
                       f"{100 * r['net']:+.1f} pts"])
        L += ["### 4. Do linked fields share the label?", ""] + table(
            ["link", "reached", "partners", "same label", "chance", "lift"], r4)
        L += ["### 5. Do AlphaEarth's errors cluster along the link?", ""] + table(
            ["link", "error rate", "partners wrong, field wrong", "partners wrong, field right", "ratio"], r5)
        L += ["### 6. Could labelled partners fix the errors? (every partner labelled, majority vote)", ""] + table(
            ["link", "same label, AE wrong", "fixed", "broken", "errors fixable", "net"], r6)
        log(f"[diagnose] {which} {t} done")
    return L, rows


def run_diagnose(work, sets=("test", "training"), log=print):
    work = Path(work)
    st = json.loads((work / "settings.json").read_text())
    L = ["# Diagnose: does the knowledge graph carry the labels, and where / why does AlphaEarth fail?", "",
         f"graph: `{st['graph']}`; predictions: `{st['pred']}`", "",
         __doc__.split("No model is trained.")[1].split("writes")[0].strip(), ""]
    rows = []
    for s in sets:
        if s == "training" and not (work / f"oof_{TASKS[0]}.parquet").exists():
            log("[diagnose] no oof_*.parquet: training set left out (run the oof step first)")
            continue
        l, r = run_set(work, st, s, log)
        L += l
        rows += r
    (work / "diagnose.md").write_text("\n".join(L) + "\n")
    pd.DataFrame(rows).to_csv(work / "diagnose.csv", index=False)
    log("\n".join(L))
    log(f"[diagnose] {work / 'diagnose.md'}")
