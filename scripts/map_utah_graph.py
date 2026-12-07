#!/usr/bin/env python3
"""Satellite map of the Utah hydrology graph (scripts/build_utah_graph.py) drawn as a graph.

    python scripts/map_utah_graph.py --graph graph_UT_utahlake --raw <raw> --huc 1602020203

Every node is a point and every edge a straight arrow between two node points, for the HUC12s whose
code starts with --huc (a HUC8, HUC10 or HUC12 code; default: the HUC10 with the most diversions).
GIVEN edges come from a dataset (thin, solid); BUILT edges were made by a rule (dashed; click for the
rule). Field polygons and NHD lines are background layers. Writes <graph>/utah_map.html.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_source_graph import AREA_CRS, ESRI, arrows, gj  # noqa: E402

NODE = {"junction": ("#ffffff", 3), "waterbody": ("#22d3ee", 5), "diversion": ("#111827", 5),
        "well": ("#d97706", 4), "spring": ("#2dd4bf", 4), "field": ("#4ade80", 4), "water_right": ("#a78bfa", 3), "aquifer": ("#fbbf24", 9),
        "huc12": ("#d1d5db", 7)}
EDGE = {  # relation -> colour, given?, shown at start
    "flows_to": ("#38bdf8", True, True), "diverts_for": ("#a78bfa", True, True),
    "irrigates": ("#22c55e", False, False),
    "pumps_from": ("#f59e0b", False, False), "fed_by": ("#14b8a6", False, False),
    "overlies": ("#fde68a", False, False), "drains_to": ("#c084fc", False, False),
    "contains": ("#fda4af", False, False)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--huc", help="HUC8 / HUC10 / HUC12 code prefix of the area to draw")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import folium

    nodes = {f.stem: pd.read_parquet(f) for f in (args.graph / "nodes").glob("*.parquet")}
    edges = {f.stem: pd.read_parquet(f) for f in (args.graph / "edges").glob("*.parquet")}
    huc = args.huc or nodes["diversion"]["huc12"].str[:10].value_counts().index[0]
    print(f"[map] area: HUC12s starting with {huc}")

    keep = {}
    for t, df in nodes.items():
        if t in ("huc4", "huc8"):
            continue
        code = df["code"] if t == "huc12" else df["huc12"]
        keep[t] = df[code.fillna("").str.startswith(huc)]
    ir = edges["irrigates"]
    keep["water_right"] = nodes["water_right"][nodes["water_right"]["id"].isin(
        ir.loc[ir["dst"].isin(keep["field"]["id"]), "src"])]
    keep["aquifer"] = nodes["aquifer"][nodes["aquifer"]["id"].isin(
        edges["overlies"].loc[edges["overlies"]["src"].isin(keep["field"]["id"]), "dst"])]
    allpts = pd.concat([pd.DataFrame({"id": d["id"], "lon": d["lon"], "lat": d["lat"]}) for d in nodes.values()])
    allpts = allpts.drop_duplicates("id").dropna()
    xy = gpd.GeoSeries(gpd.points_from_xy(allpts["lon"], allpts["lat"]), crs=4326).to_crs(AREA_CRS)
    P = pd.DataFrame({"x": xy.x.values, "y": xy.y.values}, index=allpts["id"].values)
    ids = set().union(*(set(d["id"]) for d in keep.values()))

    c = keep["huc12"]
    m = folium.Map(location=[float(c["lat"].mean()), float(c["lon"].mean())], zoom_start=12, tiles=None,
                   control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=19).add_to(m)

    # background shapes
    meta = json.loads((args.graph / "graph_meta.json").read_text())
    w = gpd.read_parquet(args.raw / "utah" / "wrlu.parquet")
    w = w[w["OBJECTID"].isin(keep["field"]["wrlu_objectid"])].to_crs(AREA_CRS)
    gj(m, w[["Description", "IRR_Method", "LU_Group", "geometry"]], "shape · WRLU fields",
       {"color": "#86efac", "weight": 1, "fillOpacity": 0.15}, ["Description", "IRR_Method", "LU_Group"])
    fl = pd.concat([gpd.read_parquet(args.raw / "nhdplus_hr" / h / "NHDFlowline.parquet",
                                     columns=["NHDPlusID", "geometry"]) for h in meta["huc4"]])
    reaches = set(edges["flows_to"].loc[edges["flows_to"]["src"].isin(ids), "nhdplusid"].dropna().astype("int64"))
    fl = fl[fl["NHDPlusID"].astype("int64").isin(reaches)].to_crs(AREA_CRS)
    fl["geometry"] = shapely.force_2d(fl.geometry.values)
    gj(m, fl[["geometry"]], "shape · NHD lines", {"color": "#bae6fd", "weight": 1.5, "opacity": 0.6}, show=False)

    # edges
    for rel, (col, given, show) in EDGE.items():
        e = edges[rel]
        e = e[e["src"].isin(P.index) & e["dst"].isin(P.index)]
        e = e[e["src"].isin(ids) | e["dst"].isin(ids)] if rel in ("diverts_for", "irrigates", "overlies") else \
            e[e["src"].isin(ids) & e["dst"].isin(ids)]
        if rel == "contains":
            e = e[e["src_type"] == "huc12"]
        if not len(e):
            continue
        fields = [k for k in ("src", "dst", "method", "ftype", "length_km", "q_m3s", "overlap_share")
                  if k in e.columns]
        g = gpd.GeoDataFrame(e[fields].reset_index(drop=True), crs=AREA_CRS,
                             geometry=arrows(P.loc[e["src"], ["x", "y"]].values, P.loc[e["dst"], ["x", "y"]].values,
                                             max_m=60))
        style = {"color": col, "weight": 2, "opacity": 0.85} if given else \
            {"color": col, "weight": 2.5, "opacity": 0.9, "dashArray": "6 4"}
        gj(m, g, f"{'GIVEN' if given else 'BUILT'} edge · {rel}", style, fields, show=show)

    # nodes
    fields_of = {"junction": ["id", "kind"], "waterbody": ["id", "kind", "area_km2", "on_river"],
                 "diversion": ["id", "n_rights", "cfs", "uses", "source_name", "on_river", "snap_m"],
                 "well": ["id", "n_rights", "cfs", "uses", "source_name"], "spring": ["id", "n_rights", "cfs"],
                 "field": ["id", "crop", "irrigation_method", "status", "acres"], "aquifer": ["id", "name"],
                 "water_right": ["id", "type_of_right", "priority", "uses", "cfs", "n_points", "point"],
                 "huc12": ["id", "name"]}
    for t in ("huc12", "aquifer", "field", "waterbody", "junction", "water_right", "spring", "well", "diversion"):
        d = keep[t]
        if not len(d):
            continue
        col, rad = NODE[t]
        g = gpd.GeoDataFrame(d[fields_of[t]], geometry=gpd.points_from_xy(d["lon"], d["lat"]), crs=4326)
        gj(m, g, f"node · {t}", {"color": "#111827", "fillColor": col, "fillOpacity": 1, "weight": 0.8},
           fields_of[t], show=t not in ("huc12", "aquifer"), point={"radius": rad})
    folium.LayerControl(collapsed=False).add_to(m)
    rows = "".join(f"<div><span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
                   f"background:{c};border:1px solid #111;margin-right:6px'></span>{t}</div>"
                   for t, (c, _) in NODE.items())
    rows += "".join(f"<div><span style='display:inline-block;width:22px;border-top:3px {'solid' if g else 'dashed'} "
                    f"{c};margin-right:6px;vertical-align:middle'></span>{r} ({'given' if g else 'built'})</div>"
                    for r, (c, g, _) in EDGE.items())
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(17,24,39,.88);color:#f9fafb;"
        f"font:12px/1.4 system-ui,sans-serif;padding:8px 10px;border-radius:6px'><b>Utah hydrology graph · HUC {huc}</b>"
        f"{rows}</div>"))
    out = args.out or args.graph / "utah_map.html"
    m.save(out)
    print(f"[map] wrote {out} ({out.stat().st_size / 1e6:.1f} MB); nodes: "
          + ", ".join(f"{t} {len(d):,}" for t, d in keep.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
