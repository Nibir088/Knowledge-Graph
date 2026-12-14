"""The experiment every pick method shares: test zones, budgets, seeds, training, scores, report.

A method only supplies pick(ctx, k, seed) -> k row numbers of the HUC8's fields to label.
ctx holds what a method may use (never the labels):
  ctx["X"]       the HUC8's input matrix (common.region_inputs: AlphaEarth + crop)
  ctx["fields"]  the HUC8's fields table without the label column (id, huc8, CropGroup, A00..A63)
  ctx["graph"]   the graph folder
  ctx["extra"]   the HUC8's rows of what the method's optional prepare(graph, fields) returned
                 (prepare runs once on all fields of the year; e.g. graph facts per field)

Command line (same for every method)
  --graph GRAPH --out FOLDER [--year 2023] [--min-fields 5000] [--minor-share 10]
  [--budgets 1 2 2.5 5 10 15 20 25] [--seeds 10]
Test zones
  HUC8s with at least --min-fields labelled farm fields in the year. Each one is labelled on its own.
  The other HUC8s are not used for now (listed in the report).
Budgets
  budget = percent of the HUC8's labelled farm fields; k = round(budget / 100 * fields), at least 1.
  For each seed (0 .. seeds-1): pick k fields, reveal their irrigation labels, train the classifier on them,
  score on every other field of that HUC8. The report gives the mean and std over the seeds.
Outputs in --out
  aef_<year>.parquet  AlphaEarth means of that year (made on the first run, reused after)
  <name>.csv  one row per HUC8, budget and seed
  <name>.md   per test HUC8 and budget: mean ± std of macro-F1, minority F1, accuracy, classes in the pick;
              then the F1 of each class
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common
from common import load_fields, region_inputs, score, train_predict


def run(name: str, title: str, how: str, pick, argv=None, prepare=None):
    """name: output file name; title: report title; how: one line on how fields are picked."""
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000, help="a HUC8 is a test zone if it has at least this many fields")
    a.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25],
                   help="percent of the HUC8's fields")
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--minor-share", type=float, default=10,
                   help="a class is a minority class if it has under this percent of the HUC8's fields")
    a.add_argument("--min-class-fields", type=int, default=20,
                   help="classes with fewer fields in the HUC8 are left out of macro-F1 and minority F1")
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    size = f.huc8.value_counts()
    test, other = size[size >= a.min_fields], size[size < a.min_fields]
    print(f"{len(f)} labelled farm fields in {a.year}, {len(size)} HUC8; "
          f"{len(test)} test zones with >= {a.min_fields} fields")
    extra = prepare(a.graph, f.drop(columns="label")) if prepare else None
    rows, shares, counts = [], {}, {}
    for h8 in sorted(test.index):
        r = f[f.huc8 == h8]
        X, y = region_inputs(r), r.label.to_numpy(object)
        ctx = {"X": X, "fields": r.drop(columns="label").reset_index(drop=True),
               "extra": None if extra is None else extra[r.index.to_numpy()], "graph": a.graph}
        share = r.label.value_counts(normalize=True) * 100
        minor = set(share[share < a.minor_share].index)
        shares[h8], counts[h8] = share, r.label.value_counts()
        for b in a.budgets:
            k = max(1, round(b / 100 * len(r)))
            t0 = time.time()
            for s in range(a.seeds):
                sel = np.asarray(pick(ctx, k, s))
                assert len(sel) == k and len(np.unique(sel)) == k, "pick must return k different rows"
                p = train_predict(X, y, sel, s)
                rows.append({"huc8": h8, "fields": len(r), "classes": len(np.unique(y)),
                             "budget": b, "k": k, "seed": s, **score(y, p, sel, minor)})
            print(f"huc8 {h8}: budget {b:g}% (k {k}) done in {time.time() - t0:.0f} s")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / f"{name}.csv", index=False)

    t = d.groupby(["huc8", "fields", "classes", "budget", "k"]).agg(
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        mf=("minor_f1", "mean"), mf_sd=("minor_f1", "std"),
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        cls=("classes_picked", "mean"), cls_sd=("classes_picked", "std")).reset_index()
    lines = [f"# {title}, irrigation, {a.year}", "",
             f"Test zones: HUC8s with at least {a.min_fields} labelled farm fields, each labelled on its own.",
             f"Budget = percent of the HUC8's fields. {how} {a.seeds} seeds; "
             "scored on the other fields of the HUC8. Values are mean ± std over the seeds.",
             f"Minority F1 = mean F1 over the classes with under {a.minor_share:g}% of the HUC8's fields.",
             f"Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out of macro-F1 and minority F1 "
             "for every method (marked 'not scored'; their F1 is still shown).", "",
             "| HUC8 | fields | classes | budget | k | macro-F1 | minority F1 | accuracy | classes in pick |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, x in t.iterrows():
        lines.append(f"| {x.huc8} | {x.fields} | {x.classes} | {x.budget:g}% | {x.k} "
                     f"| {x.f1:.3f} ± {x.f1_sd:.3f} | {x.mf:.3f} ± {x.mf_sd:.3f} | {x.acc:.3f} ± {x.acc_sd:.3f} "
                     f"| {x.cls:.1f} ± {x.cls_sd:.1f} |")
    for h8, share in shares.items():
        cls = list(share.index)
        n = counts[h8]
        lines += ["", f"## F1 of each class, HUC8 {h8}", "",
                  "| budget | " + " | ".join(
                      f"{c} ({share[c]:.1f}%, {n[c]} fields"
                      f"{', not scored' if n[c] < a.min_class_fields else ', minority' if share[c] < a.minor_share else ''})"
                      for c in cls) + " |",
                  "|---:|" + "---:|" * len(cls)]
        for b, g in d[d.huc8 == h8].groupby("budget"):
            lines.append(f"| {b:g}% | " + " | ".join(
                f"{g[f'f1_{c}'].mean():.3f} ± {g[f'f1_{c}'].std():.3f}" for c in cls) + " |")
    lines += ["", f"Not used for now ({len(other)} HUC8 with fewer than {a.min_fields} fields, "
              f"{int(other.sum())} fields): " + ", ".join(f"{h} ({n})" for h, n in other.sort_index().items())]
    (a.out / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return a
