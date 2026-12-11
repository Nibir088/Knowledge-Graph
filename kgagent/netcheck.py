"""Is the network correct? Check it against the labels, with no model.

    python -m kgagent netcheck --work graph_UT_state/splits/huc8/agent        (uses the graph of that run)

If the network is right, irrigated fields (LU_Group Active IR, IRR_Method not Dry Crop) should almost all reach water,
and dry / idle fields much less. For every agricultural field-year (all years, all splits):
  place_of_use        covered by a place-of-use polygon                   PlaceOfUse -covers-> Field
  pou_lists_rights    ... whose WRNUMS attribute lists at least one water right
  right_linked        ... and a WaterRight node is linked to it              WaterRight -used_on-> PlaceOfUse
  right_with_point    ... and that right has a diversion point (any status)  DiversionPoint -under_right-> WaterRight
  right_active_point  ... and an ACTIVE diversion point (what the water_facts block counts as "has a right")
  surface / well      the right's active points include a surface / well point
  delivery            in a canal delivery area                               DeliveryArea -covers-> Field
  any_water           place_of_use or delivery
A step that drops a lot from one column to the next shows where the chain breaks (missing data, a missing edge, or
the filter in our feature). writes <work>/netcheck.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .context import INACTIVE, SURFACE, WELL, edges, node

COLS = ["place_of_use", "pou_lists_rights", "right_linked", "right_with_point", "right_active_point", "surface", "well",
        "delivery", "any_water"]


def run_netcheck(work, log=print):
    work = Path(work)
    g = Path(json.loads((work / "settings.json").read_text())["graph"])
    f = node(g, "field", ["id", "year", "Landuse", "CropGroup", "IRR_Method", "LU_Group"])
    f = f[f["Landuse"] == "Agricultural"].reset_index(drop=True)
    ids = set(f["id"])
    cov = edges(g, "covers", "place_of_use", "field")
    cov = cov[cov["dst"].isin(ids)].rename(columns={"src": "pou", "dst": "id"})
    pou = node(g, "place_of_use", ["id", "WRNUMS"]).rename(columns={"id": "pou"})
    pou["lists"] = pou["WRNUMS"].fillna("").astype(str).str.strip().ne("") if "WRNUMS" in pou else False
    uo = edges(g, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
    ur = edges(g, "under_right", "diversion_point", "water_right").rename(columns={"src": "point", "dst": "right"})
    dp = node(g, "diversion_point", ["id", "STATUS", "TYPE"]).rename(columns={"id": "point"})
    dp["active"] = ~dp["STATUS"].fillna("").isin(INACTIVE) & (dp["TYPE"] != "Abandonded Well")
    dp["surface"] = dp["active"] & dp["TYPE"].isin(SURFACE)
    dp["well"] = dp["active"] & dp["TYPE"].isin(WELL)
    rp = ur.merge(dp, on="point").groupby("right").agg(any_point=("point", "size"), active=("active", "any"),
                                                       surface=("surface", "any"), well=("well", "any"))
    fr = cov.merge(pou[["pou", "lists"]], on="pou", how="left").merge(uo, on="pou", how="left") \
            .merge(rp, left_on="right", right_index=True, how="left")
    per = fr.groupby("id").agg(lists=("lists", "max"), linked=("right", lambda s: s.notna().any()),
                               point=("any_point", lambda s: s.notna().any()), active=("active", "max"),
                               surface=("surface", "max"), well=("well", "max"))
    da = edges(g, "covers", "delivery_area", "field")
    d = f.assign(place_of_use=f["id"].isin(cov["id"]),
                 pou_lists_rights=f["id"].map(per["lists"]).fillna(False).astype(bool),
                 right_linked=f["id"].map(per["linked"]).fillna(False).astype(bool),
                 right_with_point=f["id"].map(per["point"]).fillna(False).astype(bool),
                 right_active_point=f["id"].map(per["active"]).fillna(False).astype(bool),
                 surface=f["id"].map(per["surface"]).fillna(False).astype(bool),
                 well=f["id"].map(per["well"]).fillna(False).astype(bool),
                 delivery=f["id"].isin(da["dst"]))
    d["any_water"] = d["place_of_use"] | d["delivery"]
    L = ["# Network check against the labels (no model)", "", f"graph: `{g}`; agricultural field-years: {len(d):,}", "",
         __doc__.split("For every agricultural field-year (all years, all splits):")[1].split("writes")[0].strip(), "",
         "Cells: share of the field-years of that label with the link.", ""]
    for col in ["LU_Group", "IRR_Method", "CropGroup"]:
        t = d.groupby(col)[COLS].mean()
        t.insert(0, "n", d.groupby(col).size())
        t = t.sort_values("n", ascending=False)
        L += [f"## by {col}", "", "| " + col + " | n | " + " | ".join(COLS) + " |", "|---|---:|" + "---:|" * len(COLS)]
        for k, r in t.iterrows():
            L.append(f"| {k} | {int(r['n']):,} | " + " | ".join(f"{r[c]:.0%}" for c in COLS) + " |")
        L.append("")
    (work / "netcheck.md").write_text("\n".join(L) + "\n")
    log("\n".join(L))
    log(f"[netcheck] {work / 'netcheck.md'}")
