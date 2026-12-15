"""python label_selection/huc_count.py --graph GRAPH --out FOLDER [--year 2023] [--min-fields 5000]

How many HUC8s and fields there are, and how many each step leaves out.
Fields: farm fields of the year, step by step:
  all fields of the year -> Landuse Agricultural -> with an irrigation label (IRR_Method) -> in a HUC8
  -> with AlphaEarth features -> with a map position (lon / lat) = the fields the tests can use.
HUC8s: by number of usable fields: test zones (>= --min-fields), the rest in size bands, and the share of the usable
fields each group holds. Then one row per HUC8 (largest first).
Output: --out/huc_count.md (and printed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import aef_means, edges


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    a = ap.parse_args(argv)
    f = pq.read_table(a.graph / "nodes" / "field.parquet",
                      columns=["id", "year", "Landuse", "IRR_Method", "lon", "lat"]).to_pandas()
    f = f[f.year == a.year].drop_duplicates("id")
    steps = [("fields of the year", len(f))]
    f = f[f.Landuse == "Agricultural"]
    steps.append(("Landuse Agricultural", len(f)))
    f = f[f.IRR_Method.notna() & (f.IRR_Method.astype(str).str.strip() != "")]
    steps.append(("with an irrigation label", len(f)))
    cf = edges(a.graph, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
    hc = edges(a.graph, "contains", "huc12", "catchment").drop_duplicates("dst").set_index("dst")["src"]
    f = f.assign(huc8=f.id.map(cf).map(hc).str[6:14]).dropna(subset=["huc8"])
    steps.append(("in a HUC8", len(f)))
    hucs_before = f.huc8.nunique()
    ae = aef_means(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    f = f[f.id.isin(ae.id)]
    steps.append(("with AlphaEarth features", len(f)))
    f = f[f.lon.notna() & f.lat.notna()]
    steps.append(("with a map position = usable", len(f)))

    size = f.huc8.value_counts()
    N = len(f)
    bands = [(a.min_fields, np.inf, f"test zones (>= {a.min_fields})"), (1000, a.min_fields, "1000 - 4999"),
             (300, 1000, "300 - 999"), (20, 300, "20 - 299"), (0, 20, "under 20")]
    L = [f"# HUC8s and fields, {a.year}", "", "## Fields, step by step", "", "| step | fields | left out |",
         "|---|---:|---:|"]
    prev = None
    for name, v in steps:
        L.append(f"| {name} | {v} | {'' if prev is None else prev - v} |")
        prev = v
    L += ["", f"HUC8s with labelled fields: {hucs_before}; with usable fields: {len(size)}.", "",
          "## HUC8s by number of usable fields", "", "| group | HUC8s | fields | share of usable fields |",
          "|---|---:|---:|---:|"]
    for lo, hi, name in bands:
        s = size[(size >= lo) & (size < hi)]
        L.append(f"| {name} | {len(s)} | {s.sum()} | {s.sum() / N * 100:.1f}% |")
    L.append(f"| all | {len(size)} | {N} | 100% |")
    L += ["", "## Each HUC8", "", "| HUC8 | usable fields | group |", "|---|---:|---|"]
    for h, v in size.items():
        L.append(f"| {h} | {v} | " + next(name for lo, hi, name in bands if lo <= v < hi) + " |")
    (a.out / "huc_count.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
