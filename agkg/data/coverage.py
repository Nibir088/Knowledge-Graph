"""Go / no-go coverage checks, run before any modelling. Writes <work>/coverage.md (+ coverage_fallow.png when
matplotlib is installed).

  1 irrigation diversion points with a valid NodeId (> 0)
  2 agricultural field-years with at least one serves edge (below ~50%: water-right checks cannot carry the
    method), and by path
  3 basins (HUC8) with a usable supply contrast in 2021-2025: at least one dry (supply index < DRY) and one
    wet (>= WET) year
  4 fallow rate by priority bin x year: the motivating figure (junior rights should fallow more in dry years)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..kg import KG

DRY, WET = 85.0, 100.0
PRIORITY_BINS = [0, 1880, 1900, 1930, 1970, 3000]
PRIORITY_LABELS = ["< 1880", "1880-1899", "1900-1929", "1930-1969", ">= 1970"]


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                     (f"{v:,.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


def coverage(kg: KG, fields: pd.DataFrame, serves: pd.DataFrame, rights: pd.DataFrame, node_year: pd.DataFrame,
             out: Path) -> dict:
    res, lines = {}, ["# Coverage checks (go / no-go)", ""]
    dp = kg.node("diversion_point", ["id", "NodeId"])
    ok = (pd.to_numeric(dp["NodeId"], errors="coerce").fillna(0) > 0)
    res["dp_valid_nodeid"] = float(ok.mean()) if len(dp) else 0.0
    lines += [f"1. Irrigation diversion points with a valid NodeId: **{res['dp_valid_nodeid']:.1%}** of {len(dp):,}", ""]

    served = fields["id"].isin(serves["field"])
    by = serves.groupby("via")["field"].apply(lambda s: fields["id"].isin(s).mean())
    res["fields_served"] = float(served.mean())
    yr = fields.assign(served=served).groupby("year")["served"].mean()
    lines += [f"2. Agricultural field-years with a serves edge: **{res['fields_served']:.1%}** "
              f"({'GO' if res['fields_served'] >= 0.5 else 'NO-GO: water-right checks cannot carry the method'}); "
              + ", ".join(f"via {k} {v:.1%}" for k, v in by.items()) + "; by year "
              + ", ".join(f"{y} {v:.1%}" for y, v in yr.items()), ""]

    si = node_year[(node_year["attribute"] == "supply_index_apr1")]
    if len(si):
        b = si.groupby("node")["value"].agg(min="min", max="max", n="size",
                                            dry=lambda v: int((v < DRY).sum()), wet=lambda v: int((v >= WET).sum()))
        b["contrast"] = (b["dry"] > 0) & (b["wet"] > 0)
        res["basins_with_contrast"] = float(b["contrast"].mean())
        lines += [f"3. HUC8s with at least one dry (< {DRY:.0f}% of normal) and one wet (>= {WET:.0f}%) year: "
                  f"**{int(b['contrast'].sum())} of {len(b)}**", "",
                  md(b.reset_index().round(1)), ""]
    else:
        res["basins_with_contrast"] = 0.0
        lines += ["3. No supply index in node_year (run download_water_supply.py and rebuild the graph)", ""]

    f = fields[fields["label_fallow"] >= 0].merge(rights[["id", "most_senior_priority", "source_type"]], on="id",
                                                  how="left")
    f["priority_bin"] = pd.cut(f["most_senior_priority"], PRIORITY_BINS, labels=PRIORITY_LABELS, right=False)
    f["priority_bin"] = f["priority_bin"].astype(str).replace("nan", "no right")
    t = f.pivot_table(index="priority_bin", columns="year", values="label_fallow", aggfunc="mean")
    n = f.groupby("priority_bin").size()
    t.insert(0, "fields", n)
    lines += ["4. Fallow rate by most senior serving priority x year", "", md(t.reset_index().round(3)), ""]
    if len(si):
        f = f.merge(si.assign(huc8=si["node"].str[5:])[["huc8", "year", "value"]], on=["huc8", "year"], how="left")
        f["supply"] = np.where(f["value"] < DRY, "dry", np.where(f["value"] >= WET, "wet", "normal"))
        t2 = f[f["value"].notna()].pivot_table(index="priority_bin", columns="supply", values="label_fallow",
                                               aggfunc="mean")
        lines += ["Fallow rate by priority x basin supply that year", "", md(t2.reset_index().round(3)), ""]
    res["fallow_by_priority_year"] = t.drop(columns="fields").round(4).to_dict()
    (out / "coverage.md").write_text("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = t.drop(columns="fields").T.plot(marker="o", figsize=(7, 4))
        ax.set_ylabel("fallow rate"), ax.set_title("Fallow rate by most senior serving priority")
        plt.tight_layout(), plt.savefig(out / "coverage_fallow.png", dpi=150), plt.close()
    except ImportError:
        pass
    return res
