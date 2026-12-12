"""Do junior water rights go fallow more in dry years? One table from the graph and the labels, no model.

    python scripts/fallow_priority.py --graph graph_UT_state

Fields: agricultural field-years with LU_Group Active IR or Idle/Fallow (land that is irrigated or idle this year).
Fallow rate = Idle/Fallow / (Active IR + Idle/Fallow).

A field's water right and its priority (from the graph):
    Field <-covers- PlaceOfUse <-used_on- WaterRight <-under_right- DiversionPoint (active points only)
    priority = the year of the MOST SENIOR (earliest) active point of those rights: the right that protects it best.
    surface fields: at least one active surface point (Surface, Rediversion, Spring, Drain, Point to Point);
                    priority taken over the surface points only
    well-only fields: only active well points (Underground)
    no right: no place of use, no linked right or no active point

Year supply (statewide, from the graph): April 1 snow as % of the station median (mean over SNOTEL stations) and
end-of-March reservoir storage as % of capacity (sum over reservoir stations).

writes <graph>/fallow_priority.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kgagent.context import INACTIVE, SURFACE, WELL, edges, node, priority_year  # noqa: E402

BINS = [0, 1870, 1890, 1910, 1930, 1960, 1990, 3000]
NAMES = ["before 1870", "1870-1889", "1890-1909", "1910-1929", "1930-1959", "1960-1989", "1990 or later"]


def supply(g):
    sn = node(g, "snotel_station", ["id", "swe_apr1_median_in"] + [f"swe_apr1_in_{y}" for y in range(2015, 2031)])
    rs = node(g, "reservoir_station", ["id", "capacity"] + [f"storage_mar_acft_{y}" for y in range(2015, 2031)])
    out = {}
    for y in range(2015, 2031):
        s, r = f"swe_apr1_in_{y}", f"storage_mar_acft_{y}"
        snow = res = np.nan
        if s in sn:
            m = sn[s].notna() & (sn["swe_apr1_median_in"] > 0)
            snow = float((sn.loc[m, s] / sn.loc[m, "swe_apr1_median_in"]).mean()) if m.any() else np.nan
        if r in rs:
            m = rs[r].notna() & (rs["capacity"] > 0)
            res = float(rs.loc[m, r].sum() / rs.loc[m, "capacity"].sum()) if m.any() else np.nan
        if not (np.isnan(snow) and np.isnan(res)):
            out[y] = (snow, res)
    return out


def field_rights(g, ids):
    cov = edges(g, "covers", "place_of_use", "field")
    cov = cov[cov["dst"].isin(ids)].rename(columns={"src": "pou", "dst": "id"})
    uo = edges(g, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
    ur = edges(g, "under_right", "diversion_point", "water_right").rename(columns={"src": "point", "dst": "right"})
    dp = node(g, "diversion_point", ["id", "STATUS", "TYPE", "PRIORITY"]).rename(columns={"id": "point"})
    dp = dp[~dp["STATUS"].fillna("").isin(INACTIVE) & (dp["TYPE"] != "Abandonded Well")]
    dp = dp.assign(prio=dp["PRIORITY"].map(priority_year), surface=dp["TYPE"].isin(SURFACE), well=dp["TYPE"].isin(WELL))
    fp = cov.merge(uo, on="pou").merge(ur, on="right").merge(dp, on="point")[["id", "prio", "surface", "well"]]
    per = fp.groupby("id").agg(surface=("surface", "any"), well=("well", "any"))
    per["prio_surface"] = fp[fp["surface"]].groupby("id")["prio"].min()
    per["prio_well"] = fp[fp["well"]].groupby("id")["prio"].min()
    return per


def rate_table(d, years, sup, title):
    dry = min(sup, key=lambda y: sup[y][0]) if sup else None
    wet = max(sup, key=lambda y: sup[y][0]) if sup else None
    head = ["priority of the most senior right", "field-years"] + [str(y) for y in years]
    if dry is not None and wet is not None and dry != wet:
        head.append(f"{dry} (driest) - {wet} (wettest)")
    L = [f"### {title}", "", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for name, grp in d.groupby("cls", observed=False, sort=True):
        if len(grp) == 0:
            continue
        r = grp.groupby("year")["fallow"].mean()
        cells = [f"{100 * r[y]:.1f}%" if y in r else "" for y in years]
        row = [str(name), f"{len(grp):,}"] + cells
        if len(head) > len(years) + 2:
            row.append(f"{100 * (r.get(dry, np.nan) - r.get(wet, np.nan)):+.1f} pts")
        L.append("| " + " | ".join(row) + " |")
    return L + [""]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    a = ap.parse_args(argv)
    g = Path(a.graph)
    f = node(g, "field", ["id", "year", "Landuse", "LU_Group"])
    f = f[(f["Landuse"] == "Agricultural") & f["LU_Group"].isin(["Active IR", "Idle/Fallow"])].reset_index(drop=True)
    f["fallow"] = (f["LU_Group"] == "Idle/Fallow").astype(float)
    years = sorted(f["year"].unique())
    sup = {y: v for y, v in supply(g).items() if y in years}
    per = field_rights(g, set(f["id"])).reindex(f["id"])
    surface = per["surface"].fillna(False).astype(bool).values
    well = per["well"].fillna(False).astype(bool).values

    def classes(prio):
        c = pd.cut(pd.Series(prio), BINS, right=False, labels=NAMES)
        return c.cat.add_categories(["no priority date"]).fillna("no priority date")

    L = ["# Do junior water rights go fallow more in dry years?", "", f"graph: `{g}`", "",
         __doc__.split("no model.")[1].split("writes")[0].strip(), "",
         "## Water supply per year (statewide)", "", "| year | April 1 snow, % of median | reservoirs end of March, % of capacity |",
         "|---|---:|---:|"]
    for y in years:
        s, r = sup.get(y, (np.nan, np.nan))
        L.append(f"| {y} | {'' if np.isnan(s) else f'{100 * s:.0f}%'} | {'' if np.isnan(r) else f'{100 * r:.0f}%'} |")
    L += ["", "## Fallow rate (Idle/Fallow share of Active IR + Idle/Fallow) by right priority and year", ""]
    ds = f[surface].assign(cls=classes(per["prio_surface"].values[surface]).values)
    L += rate_table(ds, years, sup, f"Surface-water fields ({len(ds):,} field-years)")
    dw = f[well & ~surface].assign(cls=classes(per["prio_well"].values[well & ~surface]).values)
    L += rate_table(dw, years, sup, f"Well-only fields ({len(dw):,} field-years)")
    dn = f[~surface & ~well].assign(cls=pd.Categorical(["no water right"] * int((~surface & ~well).sum())))
    L += rate_table(dn, years, sup, f"Fields with no water right in the graph ({len(dn):,} field-years)")
    allf = f.assign(cls=pd.Categorical(["all fields"] * len(f)))
    L += rate_table(allf, years, sup, "All fields")
    text = "\n".join(L) + "\n"
    (g / "fallow_priority.md").write_text(text)
    print(text)
    print(f"[fallow_priority] {g / 'fallow_priority.md'}")


if __name__ == "__main__":
    main()
