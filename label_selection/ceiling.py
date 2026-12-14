"""python label_selection/ceiling.py --graph GRAPH --out FOLDER [--seeds 3]

Ceiling of model F: its training F1 when it is trained on every field of the HUC8.
Same model F as everywhere (common.py: softmax regression on standardised AlphaEarth + one-hot CropGroup,
Adam lr 0.05, 300 steps, weight decay 1e-3), trained on all labelled fields of the test zone and scored on
those same fields. This is Score_D(theta_D): the potential of full training, the reference a pick of k
fields is compared with.
Scoring as everywhere else: classes with fewer than --min-class-fields fields in the HUC8 are left out of
macro-F1 and minority F1; minority = under --minor-share % of the HUC8's fields. Mean over --seeds seeds.
Outputs in --out: ceiling.md, ceiling.csv (one row per HUC8 and seed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common
from common import class_f1, load_fields, macro, region_inputs, train_predict


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000)
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--minor-share", type=float, default=10)
    a.add_argument("--min-class-fields", type=int, default=20)
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    rows = []
    for h8 in test:
        r = f[f.huc8 == h8]
        X, y = region_inputs(r), r.label.to_numpy(object)
        share = r.label.value_counts(normalize=True) * 100
        keep = common.scored(y)
        minor = set(share[share < a.minor_share].index) & keep
        allf = np.arange(len(y))
        for s in range(a.seeds):
            p = train_predict(X, y, allf, s)
            fc = class_f1(y, p)
            rows.append({"huc8": h8, "fields": len(r), "seed": s, "macro_f1": macro(fc, keep),
                         "minor_f1": macro(fc, minor), "accuracy": float(np.mean(p == y)),
                         **{f"f1_{c}": v for c, v in fc.items()}})
        print(f"huc8 {h8} ({len(r)} fields) done")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "ceiling.csv", index=False)

    h = d.groupby(["huc8", "fields"]).mean(numeric_only=True).drop(columns="seed")
    cls = [c for c in h.columns if c.startswith("f1_")]
    L = [f"# Ceiling of model F: training F1 on all fields, irrigation, {a.year}", "",
         f"Model F trained on every labelled field of the test zone and scored on the same fields "
         f"(mean over {a.seeds} seeds). Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out "
         f"of macro-F1 and minority F1; minority = under {a.minor_share:g}% of the HUC8's fields.", "",
         "| HUC8 | fields | macro-F1 | minority F1 | accuracy |", "|---|---:|---:|---:|---:|"]
    for (h8, n), x in h.iterrows():
        L.append(f"| {h8} | {n} | {x.macro_f1:.3f} | {x.minor_f1:.3f} | {x.accuracy:.3f} |")
    m = h.mean()
    L.append(f"| **mean** | | **{m.macro_f1:.3f}** | **{m.minor_f1:.3f}** | **{m.accuracy:.3f}** |")
    L += ["", "## F1 of each class (mean over the HUC8s that have it; in brackets: how many HUC8s)", "",
          "| " + " | ".join(c[3:] for c in cls) + " |", "|" + "---:|" * len(cls),
          "| " + " | ".join(f"{h[c].mean():.3f} ({h[c].notna().sum()})" for c in cls) + " |"]
    (a.out / "ceiling.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
