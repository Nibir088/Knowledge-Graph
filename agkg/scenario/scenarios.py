"""Water-supply scenarios as JSON-friendly specs, turned into edits of the supply inputs (station-years and
catchment precipitation). `propagate` recomputes everything downstream of the edit.

  {"kind": "replay",     "target_year": 2025, "source_year": 2021}                 historical replay
  {"kind": "pct_normal", "target_year": 2025, "value": 60}                          every supply input at 60% of normal
  {"kind": "percentile", "target_year": 2025, "percentile": 10}                     each input at its own p-th
                                                                                    percentile over the graph's years
  {"kind": "reservoir",  "target_year": 2025, "reservoirs": ["Jordanelle"], "storage_pct": 40}   (or "scale": 0.5)
  {"kind": "precip",     "target_year": 2025, "scale": 0.7}
  {"kind": "combo", "parts": [ ... ]}

Optional on every kind: "huc8": ["16020203", ...] restricts the edit to those basins; "attributes": a subset of
swe_pct_apr1, storage_pct_apr1, flow_pct_normal, precip (default all).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATTRS = ("swe_pct_apr1", "storage_pct_apr1", "flow_pct_normal", "precip")
KINDS = ("replay", "pct_normal", "percentile", "reservoir", "precip", "combo")


def lookups(kg) -> dict:
    """node -> huc8 for stations and catchments; reservoir id -> name."""
    from ..data.build_supply import catchment_huc
    ch = catchment_huc(kg)
    c8 = ch.set_index("catchment")["huc8"]
    st = {}
    for typ in ("snotel_station", "reservoir_station", "stream_gauge"):
        e = kg.edge("contains", "catchment", typ).drop_duplicates("dst")
        st.update(dict(zip(e["dst"], e["src"].map(c8))))
    r = kg.node("reservoir_station")
    name = next((c for c in ("name", "stationName", "NAME") if c in r.columns), None)
    return {"station_huc8": st, "catchment_huc8": c8.to_dict(),
            "reservoir_name": dict(zip(r["id"], r[name].astype(str))) if name and len(r) else {}}


def validate(spec: dict) -> dict:
    if spec.get("kind") not in KINDS:
        raise ValueError(f"scenario kind must be one of {KINDS}: {spec}")
    if spec["kind"] == "combo":
        for p in spec["parts"]:
            p.setdefault("target_year", spec.get("target_year"))
            validate(p)
        return spec
    if "target_year" not in spec:
        raise ValueError(f"scenario needs target_year: {spec}")
    need = {"replay": "source_year", "pct_normal": "value", "percentile": "percentile", "precip": "scale"}
    if spec["kind"] in need and need[spec["kind"]] not in spec:
        raise ValueError(f"{spec['kind']} scenario needs {need[spec['kind']]}")
    if spec["kind"] == "reservoir" and not ({"storage_pct", "scale"} & set(spec)):
        raise ValueError("reservoir scenario needs storage_pct or scale")
    return spec


def make_edit(spec: dict, lk: dict):
    spec = validate(spec)

    def edit(st: pd.DataFrame, pr: pd.DataFrame):
        parts = spec["parts"] if spec["kind"] == "combo" else [spec]
        for p in parts:
            st, pr = _apply(p, st, pr, lk)
        return st, pr
    return edit


def _apply(p, st, pr, lk):
    y = int(p["target_year"])
    attrs = set(p.get("attributes") or ATTRS)
    h8 = set(p["huc8"]) if p.get("huc8") else None
    in_st = (st["year"] == y) & st["attribute"].isin(attrs | {"storage_pct_cap"} if "storage_pct_apr1" in attrs else attrs)
    in_pr = (pr["year"] == y) if "precip" in attrs else np.zeros(len(pr), bool)
    if h8 is not None:
        in_st &= st["node"].map(lk["station_huc8"]).isin(h8)
        in_pr &= pr["id"].map(lk["catchment_huc8"]).isin(h8)
    k = p["kind"]
    if k == "replay":
        src = int(p["source_year"])
        sv = st[st["year"] == src].set_index(["node", "attribute"])["value"]
        new = pd.Series(list(zip(st.loc[in_st, "node"], st.loc[in_st, "attribute"])), index=st.index[in_st]).map(sv)
        st.loc[in_st, "value"] = new.values
        st = st[~(in_st & new.reindex(st.index).isna())]           # station without the source year: no value
        pv = pr[pr["year"] == src].set_index("id")["value"]
        pr.loc[in_pr, "value"] = pr.loc[in_pr, "id"].map(pv).values
        pr = pr[~(in_pr & pr["value"].isna())]
    elif k == "pct_normal":
        v = float(p["value"])
        cap = in_st & (st["attribute"] == "storage_pct_cap")
        old = st.loc[in_st & (st["attribute"] == "storage_pct_apr1")].set_index("node")["value"]
        st.loc[cap, "value"] *= v / st.loc[cap, "node"].map(old).values
        st.loc[in_st & ~cap, "value"] = v
        pr.loc[in_pr, "value"] = pr.loc[in_pr, "precip_mm_yr"] * v / 100
    elif k == "percentile":
        q = float(p["percentile"])
        qs = st.groupby(["node", "attribute"])["value"].quantile(q / 100)
        st.loc[in_st, "value"] = pd.Series(list(zip(st.loc[in_st, "node"], st.loc[in_st, "attribute"]))).map(qs).values
        qp = pr.groupby("id")["value"].quantile(q / 100)
        pr.loc[in_pr, "value"] = pr.loc[in_pr, "id"].map(qp).values
    elif k == "reservoir":
        want = [str(x).lower() for x in p["reservoirs"]]
        ids = {i for i, n in lk["reservoir_name"].items() if any(w in n.lower() or w == i.lower() for w in want)}
        if not ids:
            raise ValueError(f"no reservoir station matches {p['reservoirs']}")
        sel = (st["year"] == y) & st["node"].isin(ids) & st["attribute"].isin(["storage_pct_apr1", "storage_pct_cap"])
        old = st.loc[sel & (st["attribute"] == "storage_pct_apr1")].set_index("node")["value"]
        f = (float(p["storage_pct"]) / st.loc[sel, "node"].map(old)) if "storage_pct" in p else float(p["scale"])
        st.loc[sel, "value"] = st.loc[sel, "value"] * f
    elif k == "precip":
        pr.loc[in_pr, "value"] *= float(p["scale"])
    return st, pr


def describe(spec: dict) -> str:
    k = spec["kind"]
    if k == "combo":
        return " + ".join(describe({**p, "target_year": p.get("target_year", spec.get("target_year"))})
                          for p in spec["parts"])
    where = f" in HUC8 {', '.join(spec['huc8'])}" if spec.get("huc8") else ""
    y = spec["target_year"]
    return {"replay": lambda: f"{y} with {spec['source_year']} water supply{where}",
            "pct_normal": lambda: f"{y} with every supply input at {spec['value']}% of normal{where}",
            "percentile": lambda: f"{y} with supply at its {spec['percentile']}th percentile{where}",
            "reservoir": lambda: f"{y} with {', '.join(spec['reservoirs'])} at "
                                 f"{spec.get('storage_pct', '')}{'% of average' if 'storage_pct' in spec else ''}"
                                 f"{'x' + str(spec['scale']) if 'scale' in spec else ''} storage",
            "precip": lambda: f"{y} with precipitation x{spec['scale']}{where}"}[k]()
