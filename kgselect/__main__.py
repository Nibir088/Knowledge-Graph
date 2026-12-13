"""python -m kgselect --graph GRAPH --features features_aef.parquet --out FOLDER [--year 2023] [--k 50 100 200] [--repeats 10]

Method (only one so far)
  random: in each HUC8, pick k labelled farm fields at random (seed 0..repeats-1), reveal their
  irrigation labels, train the classifier on them, score on every other field of that HUC8.
  See kgselect/core.py for the region, inputs, classifier and score.
Outputs in --out
  random.csv  one row per HUC8, k and repeat
  random.md   per HUC8 and k: fields, classes, macro-F1 mean and std, accuracy, classes in the pick
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .core import load_fields, region_inputs, score, train_predict


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--features", required=True, type=Path, help="features_aef.parquet (id, A00..A63)")
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--k", type=int, nargs="+", default=[50, 100, 200])
    a.add_argument("--repeats", type=int, default=10)
    a = a.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.features, a.year)
    print(f"{len(f)} labelled farm fields in {a.year}, {f.huc8.nunique()} HUC8")
    rows = []
    for h8, r in f.groupby("huc8"):
        X, y = region_inputs(r), r.label.to_numpy(object)
        for k in a.k:
            if k >= len(r):
                continue
            for s in range(a.repeats):
                pick = np.random.default_rng(s).choice(len(r), k, replace=False)
                p = train_predict(X, y, pick, s)
                rows.append({"huc8": h8, "fields": len(r), "classes": len(np.unique(y)),
                             "k": k, "repeat": s, **score(y, p, pick)})
        print(f"huc8 {h8}: {len(r)} fields done")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "random.csv", index=False)

    t = d.groupby(["huc8", "fields", "classes", "k"]).agg(
        macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        accuracy=("accuracy", "mean"), classes_picked=("classes_picked", "mean")).reset_index()
    lines = [f"# Random pick, irrigation, {a.year}", "",
             f"Each HUC8 on its own. k fields picked at random, {a.repeats} repeats; scored on the other fields.", "",
             "| HUC8 | fields | classes | k | macro-F1 | std | accuracy | classes in pick |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, x in t.iterrows():
        lines.append(f"| {x.huc8} | {x.fields} | {x.classes} | {x.k} | {x.macro_f1:.3f} | {x.macro_f1_std:.3f} "
                     f"| {x.accuracy:.3f} | {x.classes_picked:.1f} |")
    (a.out / "random.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
