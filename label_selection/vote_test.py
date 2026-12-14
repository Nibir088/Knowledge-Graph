"""python label_selection/vote_test.py --graph GRAPH --out FOLDER [--picks random kmedoids]
       [--year 2023] [--min-fields 5000] [--budgets 1 2 2.5 5 10 15 20 25] [--seeds 10]

Test: does a simple network vote from the knowledge graph predict better than model F?
  Same test zones, budgets, seeds and picks as the pick methods (random_pick.py, kmedoids_pick.py),
  same model F (common.py), trained on the picked fields.
Network vote for an unlabelled field (no learning)
  For one link type (kg.py): the labels of the picked fields linked to it; the most common label wins
  (a tie goes to F's prediction if it is among the tied labels). A field in several groups of one link type
  gets the votes of each group.
  Best link: the vote of the strongest link type that reaches the field, in this order (from the diagnosis,
  share of linked fields with the same label): touching, place_of_use, same_right, same_source, delivery.
Numbers, on the fields not picked
  reach      share of them that have at least one picked field linked to them
  vote acc   accuracy of the vote on the reached fields
  F acc      accuracy of model F on the same reached fields
  macro-F1 F           model F alone, all fields not picked
  macro-F1 F + vote    the vote where it reaches, F elsewhere
  Summary (mean over test HUC8s): accuracy, macro-F1 and minority F1 (classes under --minor-share % of the
  HUC8) for F and F + vote, and the F1 of each class for F and F + vote (mean over the HUC8s that have it).
Outputs in --out: vote_test.md, vote_test.csv (one row per pick, HUC8, budget, seed, link)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common
from common import class_f1, load_fields, macro, region_inputs, train_predict
from kg import groups, touching

LINKS = ["touching", "place_of_use", "same_right", "same_source", "delivery"]


def get_pick(name):
    if name == "random":
        from random_pick import pick
    elif name == "kmedoids":
        from kmedoids_pick import pick
    elif name == "kgcover":
        from kgcover_pick import pick
    elif name == "clustercover":
        from clustercover_pick import pick
    elif name in ("vopt", "vopt_rff", "vopt_choose_rff"):
        import vopt_pick
        vopt_pick.RFF = 1000 if name.endswith("rff") else 0
        pick = vopt_pick.pick_choose if "choose" in name else vopt_pick.pick
    else:
        raise SystemExit(f"unknown pick {name}")
    return pick


def region_links(rows, N, ti, tj, gr):
    """Links of one HUC8 in local row numbers: touching pairs, and (member, group) for each group link."""
    local = np.full(N, -1)
    local[rows] = np.arange(len(rows))
    keep = (local[ti] >= 0) & (local[tj] >= 0)
    out = {"touching": (local[ti[keep]], local[tj[keep]])}
    for name, g in gr.items():
        m = local[g.row.to_numpy()]
        ok = m >= 0
        out[name] = (m[ok], pd.factorize(g.group.to_numpy()[ok])[0])
    return out


def votes(links, lab, y, C):
    """{link: n x C vote counts} from the picked fields (lab mask, y class index) to the others."""
    n = len(lab)
    out = {}
    i, j = links["touching"]
    s = lab[j] & ~lab[i]
    v = np.zeros((n, C))
    np.add.at(v, (i[s], y[j[s]]), 1)
    out["touching"] = v
    for name in LINKS[1:]:
        r, g = links[name]
        gc = np.zeros((g.max() + 1 if len(g) else 0, C))
        lm = lab[r]
        np.add.at(gc, (g[lm], y[r[lm]]), 1)
        v = np.zeros((n, C))
        np.add.at(v, r[~lm], gc[g[~lm]])
        out[name] = v
    return out


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--picks", nargs="+", default=["random", "kmedoids"])
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000)
    a.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--minor-share", type=float, default=10)
    a.add_argument("--min-class-fields", type=int, default=20,
                   help="classes with fewer fields in the HUC8 are left out of macro-F1 and minority F1")
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    print(f"{len(f)} labelled farm fields in {a.year}; {len(test)} test zones")
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    picks = {p: get_pick(p) for p in a.picks}
    rows = []
    for h8 in test:
        r = f[f.huc8 == h8]
        idx = r.index.to_numpy()
        links = region_links(idx, len(f), ti, tj, gr)
        X, y = region_inputs(r), r.label.to_numpy(object)
        classes = np.unique(y)
        yi = np.searchsorted(classes, y)
        share = r.label.value_counts(normalize=True) * 100
        keep = set(np.flatnonzero(np.bincount(yi, minlength=len(classes)) >= a.min_class_fields))
        minor = {int(np.searchsorted(classes, c)) for c in share[share < a.minor_share].index} & keep
        ctx = {"X": X, "fields": r.drop(columns="label").reset_index(drop=True), "extra": None,
               "graph": a.graph}
        for pname, pick in picks.items():
            for b in a.budgets:
                k = max(1, round(b / 100 * len(r)))
                t0 = time.time()
                for s in range(a.seeds):
                    sel = np.asarray(pick(ctx, k, s))
                    lab = np.zeros(len(r), bool)
                    lab[sel] = True
                    pf = train_predict(X, y, sel, s)
                    pfi = np.searchsorted(classes, pf)
                    tie = np.zeros((len(r), len(classes)))
                    tie[np.arange(len(r)), pfi] = 1e-3                 # a tie goes to F's prediction
                    V = votes(links, lab, yi, len(classes))
                    rest = ~lab
                    best = np.full(len(r), -1)
                    for name in reversed(LINKS):                       # strongest link written last
                        reach = V[name].sum(1) > 0
                        best[reach] = (V[name] + tie).argmax(1)[reach]
                    base = {"pick": pname, "huc8": h8, "budget": b, "k": k, "seed": s}
                    for name in LINKS + ["best link"]:
                        if name == "best link":
                            reach, pv = best >= 0, best
                        else:
                            reach, pv = V[name].sum(1) > 0, (V[name] + tie).argmax(1)
                        m = rest & reach
                        row = {**base, "link": name, "reach": m.sum() / rest.sum(),
                               "vote_acc": np.mean(pv[m] == yi[m]) if m.any() else np.nan,
                               "f_acc": np.mean(pfi[m] == yi[m]) if m.any() else np.nan}
                        if name == "best link":
                            comb = np.where(reach, pv, pfi)
                            fF, fV = class_f1(yi[rest], pfi[rest]), class_f1(yi[rest], comb[rest])
                            row["f1_F"], row["f1_F_vote"] = macro(fF, keep), macro(fV, keep)
                            row["minor_F"], row["minor_F_vote"] = macro(fF, minor), macro(fV, minor)
                            row["acc_F"] = np.mean(pfi[rest] == yi[rest])
                            row["acc_F_vote"] = np.mean(comb[rest] == yi[rest])
                            for c in fF:
                                row[f"F|{classes[c]}"], row[f"V|{classes[c]}"] = fF[c], fV[c]
                        rows.append(row)
                print(f"huc8 {h8} {pname}: budget {b:g}% (k {k}) done in {time.time() - t0:.0f} s")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "vote_test.csv", index=False)

    def ms(x):
        return f"{x.mean():.3f} ± {x.std():.3f}"

    lines = [f"# Network vote test, irrigation, {a.year}", "",
             "Same picks and model F as the pick methods. Vote = most common label among the picked fields linked "
             "to a field (no learning). Best link = vote of the strongest link that reaches the field "
             "(touching, place of use, water right, source, delivery area).",
             "All numbers on the fields not picked; mean ± std over the seeds.",
             f"Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out of macro-F1 and minority F1.", "",
             "## Best link, per HUC8", "",
             "| pick | HUC8 | budget | reach | vote acc | F acc (same fields) | macro-F1 F | macro-F1 F + vote |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    bl = d[d.link == "best link"]
    for (p, h, b), g in bl.groupby(["pick", "huc8", "budget"]):
        lines.append(f"| {p} | {h} | {b:g}% | {ms(g.reach)} | {ms(g.vote_acc)} | {ms(g.f_acc)} "
                     f"| {ms(g.f1_F)} | {ms(g.f1_F_vote)} |")
    lines += ["", "## Summary, mean over the test HUC8s (best link)", "",
              "| pick | budget | accuracy F | accuracy F + vote | macro-F1 F | macro-F1 F + vote "
              "| minority F1 F | minority F1 F + vote |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    hm = bl.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True).groupby(["pick", "budget"]).mean()
    for (p, b), x in hm.iterrows():
        lines.append(f"| {p} | {b:g}% | {x.acc_F:.3f} | {x.acc_F_vote:.3f} | {x.f1_F:.3f} | {x.f1_F_vote:.3f} "
                     f"| {x.minor_F:.3f} | {x.minor_F_vote:.3f} |")
    cls = sorted(c[2:] for c in bl.columns if c.startswith("F|"))
    lines += ["", "## F1 of each class: F -> F + vote, mean over the test HUC8s that have the class (best link)", "",
              "| pick | budget | " + " | ".join(cls) + " |", "|---|---:|" + "---:|" * len(cls)]
    for (p, b), x in hm.iterrows():
        lines.append(f"| {p} | {b:g}% | " + " | ".join(
            f"{x[f'F|{c}']:.3f} -> {x[f'V|{c}']:.3f}" if pd.notna(x[f"F|{c}"]) else "" for c in cls) + " |")
    lines += ["", "## Each link alone, mean over the test HUC8s", "",
              "| pick | budget | link | reach | vote acc | F acc (same fields) |", "|---|---:|---|---:|---:|---:|"]
    per = d.groupby(["pick", "budget", "link"], sort=False)[["reach", "vote_acc", "f_acc"]].mean().reset_index()
    for _, x in per.iterrows():
        lines.append(f"| {x.pick} | {x.budget:g}% | {x.link} | {x.reach:.3f} | {x.vote_acc:.3f} | {x.f_acc:.3f} |")
    (a.out / "vote_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
