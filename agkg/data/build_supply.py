"""Yearly water supply as one long table, node_year: (node, year, attribute, value, scope).

Static graph nodes stay single snapshots; everything that changes by year lives here. Year = water year
(Oct of the year before - Sep), which ends just after the summer the WRLU survey maps.

  station / gauge level (from the graph's yearly columns)
    snotel:<id>     swe_pct_apr1        1 Apr snow water equivalent / 1991-2020 1 Apr median x 100
    reservoir:<id>  storage_pct_apr1    end-of-March storage / its 1991-2020 average x 100
                    storage_pct_cap     end-of-March storage / capacity x 100
    usgs:<id>       flow_pct_normal     water-year mean flow / NHDPlus QAMA of its flowline x 100
  catchment level
    catchment:<id>  precip_pct_normal   water-year precipitation (supply grid) / NHDPlus precip_mm_yr x 100
                    upstream_storage_pct  capacity-weighted storage_pct_apr1 of the reservoirs upstream
                                          (reservoir -> its lake's catchment -> catchment flows_to, downstream)
                    upstream_ag_acres   agricultural acres in the catchments upstream (each split equally
                                        between a catchment's downstream branches)
  basin level (HUC8; scope = huc6 when the HUC8 has no station and the HUC6 has)
    huc8:<code>     swe_pct_apr1, storage_pct_apr1, flow_pct_normal, precip_pct_normal (area-weighted),
                    supply_index_apr1 = mean of the available swe_pct_apr1, storage_pct_apr1, flow_pct_normal
                    (all percent of normal; NRCS's SWSI itself is only published in PDFs)
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np
import pandas as pd

from ..config import YEARS
from ..kg import KG


def _yearly(df: pd.DataFrame, key: str, pattern: str) -> pd.DataFrame:
    """Wide <name>_<year> columns -> long (key, year, value)."""
    cols = [c for c in df.columns if re.fullmatch(pattern + r"_(\d{4})", c)]
    if not cols:
        return pd.DataFrame(columns=[key, "year", "value"])
    m = df[[key] + cols].melt(key, var_name="c", value_name="value")
    m["year"] = m["c"].str[-4:].astype(int)
    return m.drop(columns="c").dropna(subset=["value"])


def catchment_huc(kg: KG) -> pd.DataFrame:
    hc = kg.edge("contains", "huc12", "catchment").drop_duplicates("dst")
    out = pd.DataFrame({"catchment": hc["dst"], "huc8": hc["src"].str[6:14]})
    out["huc6"] = out["huc8"].str[:6]
    return out


def downstream_map(kg: KG) -> dict[str, list[str]]:
    e = kg.edge("flows_to", "catchment", "catchment")
    d: dict[str, list[str]] = {}
    for a, b in zip(e["src"], e["dst"]):
        d.setdefault(a, []).append(b)
    return d


def topo_order(nodes, down: dict) -> list[str]:
    indeg = {n: 0 for n in nodes}
    for a, bs in down.items():
        for b in bs:
            if b in indeg:
                indeg[b] += 1
    q = deque(n for n, k in indeg.items() if k == 0)
    order = []
    while q:
        n = q.popleft()
        order.append(n)
        for b in down.get(n, []):
            if b in indeg:
                indeg[b] -= 1
                if indeg[b] == 0:
                    q.append(b)
    return order


def build_supply(kg: KG, fields: pd.DataFrame, edit=None) -> pd.DataFrame:
    """edit(stations, precip) -> (stations, precip): scenario hook on the inputs (station rows: node, year,
    attribute, value; precip rows: id, year, value = water-year mm). Everything downstream is recomputed."""
    rows = []

    def add(node, year, attr, value, scope="own"):
        rows.append(pd.DataFrame({"node": node, "year": year, "attribute": attr, "value": value, "scope": scope}))

    ch = catchment_huc(kg)
    loc = lambda typ: kg.edge("contains", "catchment", typ).drop_duplicates("dst").rename(
        columns={"src": "catchment", "dst": "node"}).merge(ch, on="catchment", how="left")

    # stations
    s = kg.node("snotel_station")
    if len(s) and "swe_apr1_median_in" in s:
        v = _yearly(s, "id", "swe_apr1_in").merge(s[["id", "swe_apr1_median_in"]], on="id")
        v = v[v["swe_apr1_median_in"] > 0]
        add(v["id"], v["year"], "swe_pct_apr1", 100 * v["value"] / v["swe_apr1_median_in"])
    r = kg.node("reservoir_station")
    if len(r) and "storage_mar_avg_acft" in r:
        v = _yearly(r, "id", "storage_mar_acft").merge(r[["id", "storage_mar_avg_acft", "capacity"]], on="id")
        ok = v["storage_mar_avg_acft"] > 0
        add(v.loc[ok, "id"], v.loc[ok, "year"], "storage_pct_apr1", 100 * v.loc[ok, "value"] / v.loc[ok, "storage_mar_avg_acft"])
        ok = v["capacity"] > 0
        add(v.loc[ok, "id"], v.loc[ok, "year"], "storage_pct_cap", 100 * v.loc[ok, "value"] / v.loc[ok, "capacity"])
    g = kg.node("stream_gauge")
    if len(g):
        m = kg.edge("measures", "stream_gauge", "flowline")
        q = kg.node("flowline", ["id", "QAMA"]).set_index("id")["QAMA"]
        g["qama"] = g["id"].map(m.set_index("src")["dst"]).map(q)
        v = _yearly(g, "id", "mean_cfs").merge(g[["id", "qama"]], on="id")
        v = v[v["qama"] > 0]
        add(v["id"], v["year"], "flow_pct_normal", 100 * v["value"] / v["qama"])
    st = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["node", "year", "attribute", "value", "scope"])

    # catchment precipitation
    c = kg.node("catchment")
    pr = _yearly(c, "id", "ppt_wy_mm").merge(c[["id", "precip_mm_yr", "AreaSqKm"]], on="id")
    pr = pr[pr["precip_mm_yr"] > 0]
    if edit is not None:
        st, pr = edit(st.copy(), pr.copy())
        rows = [st]
    add(pr["id"], pr["year"], "precip_pct_normal", 100 * pr["value"] / pr["precip_mm_yr"])

    # upstream reservoirs and upstream farmland
    down = downstream_map(kg)
    res = st[st["attribute"] == "storage_pct_apr1"]
    if len(res):
        rw = kg.edge("measures", "reservoir_station", "waterbody")
        wc = kg.edge("contains", "catchment", "waterbody").set_index("dst")["src"]
        rc = kg.edge("contains", "catchment", "reservoir_station").set_index("dst")["src"]
        start = r["id"].map(rw.set_index("src")["dst"]).map(wc).fillna(r["id"].map(rc))
        cap = r.set_index("id")["capacity"]
        below = []
        for rid, c0 in zip(r["id"], start):
            if pd.isna(c0):
                continue
            seen, stack = set(), [c0]
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                stack.extend(down.get(n, []))
            below += [(n, rid) for n in seen]
        if below:
            b = pd.DataFrame(below, columns=["catchment", "node"]).merge(res, on="node")
            b["w"] = b["node"].map(cap).fillna(1.0)
            b["wv"] = b["w"] * b["value"]
            a = b.groupby(["catchment", "year"])[["wv", "w"]].sum().reset_index()
            add(a["catchment"], a["year"], "upstream_storage_pct", a["wv"] / a["w"])
    order = topo_order(c["id"], down)
    for y in YEARS:
        acres = fields[fields["year"] == y].groupby("catchment")["Acres"].sum()
        if acres.empty:
            continue
        own = {n: float(acres.get(n, 0.0)) for n in order}
        up = {n: 0.0 for n in order}
        for n in order:  # sources first: pass (own + upstream) on, split between branches
            ds = [d for d in down.get(n, []) if d in up]
            for d in ds:
                up[d] += (own[n] + up[n]) / len(ds)
        u = pd.Series(up)
        u = u[u > 0]
        add(u.index, y, "upstream_ag_acres", u.values)

    # basin (HUC8) aggregates with HUC6 fallback
    def basin(attr, typ, how="mean"):
        v = st[st["attribute"] == attr].merge(loc(typ), on="node")
        if v.empty:
            return
        agg = (lambda x: x.median()) if how == "median" else (lambda x: x.mean())
        h8 = v.groupby(["huc8", "year"])["value"].agg(agg).reset_index()
        h6 = v.groupby(["huc6", "year"])["value"].agg(agg).reset_index()
        all8 = ch[["huc8", "huc6"]].drop_duplicates()
        full = all8.merge(pd.DataFrame({"year": sorted(v["year"].unique())}), how="cross")
        full = full.merge(h8, on=["huc8", "year"], how="left").merge(h6, on=["huc6", "year"], how="left",
                                                                      suffixes=("", "_6"))
        full["scope"] = np.where(full["value"].notna(), "huc8", np.where(full["value_6"].notna(), "huc6", None))
        full["value"] = full["value"].fillna(full["value_6"])
        full = full.dropna(subset=["value"])
        add("huc8:" + full["huc8"], full["year"], attr, full["value"], full["scope"])

    basin("swe_pct_apr1", "snotel_station")
    basin("storage_pct_apr1", "reservoir_station")
    basin("flow_pct_normal", "stream_gauge", how="median")
    p = pr.merge(ch, left_on="id", right_on="catchment")
    if len(p):
        p["w"] = p["AreaSqKm"].fillna(0)
        p["wv"] = p["w"] * 100 * p["value"] / p["precip_mm_yr"]
        a = p.groupby(["huc8", "year"])[["wv", "w"]].sum().reset_index()
        a = a[a["w"] > 0]
        add("huc8:" + a["huc8"], a["year"], "precip_pct_normal", a["wv"] / a["w"], "huc8")
    ny = pd.concat(rows, ignore_index=True)
    comp = ny[ny["node"].str.startswith("huc8:") & ny["attribute"].isin(["swe_pct_apr1", "storage_pct_apr1",
                                                                         "flow_pct_normal"])]
    if len(comp):
        si = comp.groupby(["node", "year"])["value"].mean().reset_index()
        add(si["node"], si["year"], "supply_index_apr1", si["value"], "huc8")
        ny = pd.concat(rows, ignore_index=True)
    ny["year"] = ny["year"].astype(int)
    ny["value"] = ny["value"].astype(float)
    return ny.drop_duplicates(["node", "year", "attribute"])
