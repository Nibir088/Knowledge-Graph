"""DiversionPoint -[serves]-> Field, and the field attributes the water-right checks read.

Two paths in the graph, both ending in a polygon that covers >= 10% of the field (covers.share):
  water_right  DiversionPoint -under_right-> WaterRight -used_on-> PlaceOfUse -covers-> Field
               method given:WRNUM + built:overlap
  network      DiversionPoint -diverts_into-> NetworkNode -flows_to*-> NetworkNode -delivers_to-> DeliveryArea
               -covers-> Field          method given:NodeId + given:network lines + built:overlap
(The plan's NodeId -> PouPolygonId link does not exist in the data: 0 PouPolygonId values match a place of use.)
Diversion points whose STATUS is lapsed/abandoned/withdrawn/... or TYPE is "Abandonded Well" are left out.

writes  serves.parquet        dp, field, via, share
        field_rights.parquet  id, n_dps, n_rights, most_senior_priority (decimal year), has_surface_right,
                              has_well_right, source_type (surface | well | both)
        field_groups.parquet  id, group   (water right numbers and delivery areas serving the field; the
                              same-right check averages predictions over each group)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import INACTIVE_STATUS, SURFACE_TYPES, WELL_TYPES
from ..kg import KG


def priority_year(p) -> float:
    s = str(p).strip()
    if not s.isdigit() or s in ("0",):
        return np.nan
    if len(s) >= 8:
        y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
        return y + (max(m, 1) - 1) / 12 + (max(d, 1) - 1) / 366
    return float(s[:4]) if len(s) >= 4 else np.nan


def active_dps(kg: KG) -> pd.DataFrame:
    dp = kg.node("diversion_point", ["id", "WRNUM", "TYPE", "STATUS", "PRIORITY", "CFS", "ACFT"])
    dp = dp[~dp["STATUS"].fillna("").isin(INACTIVE_STATUS) & (dp["TYPE"] != "Abandonded Well")].copy()
    dp["priority"] = dp["PRIORITY"].map(priority_year)
    dp["surface"] = dp["TYPE"].isin(SURFACE_TYPES)
    dp["well"] = dp["TYPE"].isin(WELL_TYPES)
    return dp


def network_reach(kg: KG) -> pd.DataFrame:
    """network_node -> every delivery_area reachable downstream along network flows_to (incl. its own)."""
    nf = kg.edge("flows_to", "network_node", "network_node")
    dl = kg.edge("delivers_to", "network_node", "delivery_area")
    if dl.empty:
        return pd.DataFrame(columns=["node", "delivery_area"])
    down: dict[str, list[str]] = {}
    for a, b in zip(nf["src"], nf["dst"]):
        down.setdefault(a, []).append(b)
    deliv: dict[str, list[str]] = {}
    for a, b in zip(dl["src"], dl["dst"]):
        deliv.setdefault(a, []).append(b)
    starts = kg.edge("diverts_into", "diversion_point", "network_node")["dst"].unique()
    rows = []
    for s in starts:
        seen, stack = set(), [s]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(down.get(n, []))
        rows += [(s, d) for n in seen for d in deliv.get(n, [])]
    return pd.DataFrame(rows, columns=["node", "delivery_area"]).drop_duplicates()


def build_serves(kg: KG, fields: pd.DataFrame):
    dp = active_dps(kg)
    ids = set(fields["id"])
    cov = kg.edge("covers", None, "field", ["share"])
    cov = cov[cov["dst"].isin(ids)]
    # water-right path: aggregate diversion points per water right first (rights can have many points)
    ur = kg.edge("under_right", "diversion_point", "water_right").merge(dp, left_on="src", right_on="id")
    uo = kg.edge("used_on", "water_right", "place_of_use")
    wr_field = uo.rename(columns={"src": "wr", "dst": "pou"}).merge(
        cov.rename(columns={"src": "pou", "dst": "field"}), on="pou")
    wr_field = wr_field[wr_field["wr"].isin(ur["dst"])]
    serves_wr = ur[["src", "dst"]].rename(columns={"src": "dp", "dst": "wr"}).merge(wr_field, on="wr")
    serves_wr = serves_wr.groupby(["dp", "field"], as_index=False)["share"].max().assign(via="water_right")
    # network path
    reach = network_reach(kg)
    di = kg.edge("diverts_into", "diversion_point", "network_node")
    di = di[di["src"].isin(dp["id"])].rename(columns={"src": "dp", "dst": "node"})
    serves_net = di.merge(reach, on="node").merge(cov.rename(columns={"src": "delivery_area", "dst": "field"}),
                                                  on="delivery_area")
    serves_net = serves_net.groupby(["dp", "field"], as_index=False)["share"].max().assign(via="network")
    serves = pd.concat([serves_wr, serves_net], ignore_index=True)

    a = serves.merge(dp[["id", "WRNUM", "priority", "surface", "well"]], left_on="dp", right_on="id")
    r = a.groupby("field").agg(n_dps=("dp", "nunique"), n_rights=("WRNUM", "nunique"),
                               most_senior_priority=("priority", "min"), has_surface_right=("surface", "any"),
                               has_well_right=("well", "any")).reset_index().rename(columns={"field": "id"})
    r["source_type"] = np.select([r["has_surface_right"] & r["has_well_right"], r["has_surface_right"],
                                  r["has_well_right"]], ["both", "surface", "well"], "other")
    g1 = wr_field[["field", "wr"]].rename(columns={"wr": "group"})
    g2 = cov[cov["src"].str.startswith("delivery_area:")].rename(columns={"src": "group"})[["dst", "group"]] \
        .rename(columns={"dst": "field"})
    groups = pd.concat([g1, g2]).drop_duplicates().rename(columns={"field": "id"})
    return serves, r, groups
