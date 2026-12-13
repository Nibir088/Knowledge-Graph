"""python label_selection/random_pick.py --graph GRAPH --out FOLDER
       [--year 2023] [--min-fields 5000] [--budgets 1 2 2.5 5 10 15 20 25] [--seeds 10]

Test zones
  HUC8s with at least --min-fields labelled farm fields in the year. Each one is labelled on its own.
  The other HUC8s are not used for now (listed in random.md).
Random pick, under different budgets
  budget = percent of the HUC8's labelled farm fields; k = round(budget / 100 * fields), at least 1.
  For each seed (0 .. seeds-1): pick k fields at random, reveal their irrigation labels,
  train the classifier on them, score on every other field of that HUC8.
  The table reports the mean and standard deviation over the seeds.
  See common.py for the inputs, classifier and score.
Outputs in --out
  aef_<year>.parquet  AlphaEarth means of that year (made on the first run, reused after)
  random.csv  one row per HUC8, budget and seed
  random.md   per test HUC8 and budget: mean and std over seeds of macro-F1, accuracy, classes in the pick
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_fields, region_inputs, score, train_predict


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000, help="a HUC8 is a test zone if it has at least this many fields")
    a.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25],
                   help="percent of the HUC8's fields")
    a.add_argument("--seeds", type=int, default=10)
    a = a.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    size = f.huc8.value_counts()
    test, other = size[size >= a.min_fields], size[size < a.min_fields]
    print(f"{len(f)} labelled farm fields in {a.year}, {len(size)} HUC8; "
          f"{len(test)} test zones with >= {a.min_fields} fields")
    rows = []
    for h8 in sorted(test.index):
        r = f[f.huc8 == h8]
        X, y = region_inputs(r), r.label.to_numpy(object)
        for b in a.budgets:
            k = max(1, round(b / 100 * len(r)))
            for s in range(a.seeds):
                pick = np.random.default_rng(s).choice(len(r), k, replace=False)
                p = train_predict(X, y, pick, s)
                rows.append({"huc8": h8, "fields": len(r), "classes": len(np.unique(y)),
                             "budget": b, "k": k, "seed": s, **score(y, p, pick)})
        print(f"huc8 {h8}: {len(r)} fields done")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "random.csv", index=False)

    t = d.groupby(["huc8", "fields", "classes", "budget", "k"]).agg(
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        cls=("classes_picked", "mean"), cls_sd=("classes_picked", "std")).reset_index()
    lines = [f"# Random pick, irrigation, {a.year}", "",
             f"Test zones: HUC8s with at least {a.min_fields} labelled farm fields, each labelled on its own.",
             f"Budget = percent of the HUC8's fields, picked at random; {a.seeds} seeds; "
             "scored on the other fields of the HUC8. Values are mean ± std over the seeds.", "",
             "| HUC8 | fields | classes | budget | k | macro-F1 | accuracy | classes in pick |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, x in t.iterrows():
        lines.append(f"| {x.huc8} | {x.fields} | {x.classes} | {x.budget:g}% | {x.k} "
                     f"| {x.f1:.3f} ± {x.f1_sd:.3f} | {x.acc:.3f} ± {x.acc_sd:.3f} | {x.cls:.1f} ± {x.cls_sd:.1f} |")
    lines += ["", f"Not used for now ({len(other)} HUC8 with fewer than {a.min_fields} fields, "
              f"{int(other.sum())} fields): " + ", ".join(f"{h} ({n})" for h, n in other.sort_index().items())]
    (a.out / "random.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
