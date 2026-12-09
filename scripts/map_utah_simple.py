#!/usr/bin/env python3
"""Map of the simple Utah graph (scripts/build_utah_simple.py) for one or more HUC12s.

    python scripts/map_utah_simple.py --graph graph_UT_simple --huc12 160202020503

Draws every node with its raw shape (polygon / line / point; click for all raw attributes) and every
edge as a straight line between the two nodes' points (arrow = direction; click for method and share).
Each node type and each edge type is its own layer that can be switched on and off. A schema box
shows the node and edge types. Writes <graph>/map_<huc12>.html unless --out is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_source_graph import AREA_CRS, ESRI, arrows  # noqa: E402
from map_utah_nodes import POD_TYPE, layer, sw  # noqa: E402

CROP = {"Hay/Turf": "#84cc16", "Pasture Land": "#22c55e", "Grain/Seeds": "#facc15", "Field Crops": "#f59e0b",
        "Orchard": "#ef4444", "Garden": "#f97316", "Small Fruit": "#ec4899", "Fallow/Idle": "#a8a29e",
        "None": "#e5e7eb"}
EDGES = [  # (rel, src_type, dst_type, colour, directed, shown)
    ("contains", "huc8", "huc12", "#ffffff", True, False),
    ("contains", "huc12", "catchment", "#e5e7eb", True, False),
    ("contains", "catchment", "field", "#86efac", True, True),
    ("contains", "catchment", "waterbody", "#67e8f9", True, True),
    ("contains", "catchment", "diversion_point", "#fbbf24", True, False),
    ("drains_to", "catchment", "flowline", "#c084fc", True, True),
    ("flows_to", "flowline", "flowline", "#38bdf8", True, True),
    ("flows_to", "catchment", "catchment", "#f97316", True, False),
    ("passes_through", "flowline", "waterbody", "#0ea5e9", True, True),
    ("adjacent_to", "field", "field", "#f472b6", False, False),
    ("previous_year", "field", "field", "#fde047", True, False),
]
GIVEN = {("contains", "huc8"), ("drains_to", "catchment"), ("flows_to", "flowline"), ("flows_to", "catchment"),
         ("passes_through", "flowline")}


def schema_box() -> str:
    node = [("HUC8 / HUC12", "#e5e7eb", "WBD"), ("Catchment", "#94a3b8", "NHDPlus HR"),
            ("Flowline", "#38bdf8", "NHDPlus HR"), ("Waterbody", "#22d3ee", "NHDPlus HR"),
            ("Field", "#22c55e", "WRLU 2025"), ("DiversionPoint", "#f59e0b", "Points of Diversion (USES has I)")]
    rows = "".join(f"<div>{sw(c)}<b>{n}</b> <span style='opacity:.7'>{s}</span></div>" for n, c, s in node)
    rel = [("HUC8 → contains → HUC12", True), ("HUC12 → contains → Catchment", False),
           ("Catchment → contains → Field", False), ("Catchment → contains → Waterbody", False),
           ("Catchment → contains → DiversionPoint", False), ("Catchment → drains_to → Flowline", True),
           ("Flowline → flows_to → Flowline", True), ("Catchment → flows_to → Catchment", True),
           ("Flowline → passes_through → Waterbody", True),
           ("Field — adjacent_to — Field (same year)", False),
           ("Field → previous_year → Field (same place, earlier year)", False)]
    rows += "<div style='margin-top:6px'><b>Edges</b> (solid = given, dashed = built)</div>"
    rows += "".join(f"<div><span style='display:inline-block;width:20px;border-top:2px {'solid' if g else 'dashed'} "
                    f"#f9fafb;margin-right:6px;vertical-align:middle'></span>{r}</div>" for r, g in rel)
    rows += "<div style='margin-top:6px'><b>Field colour = CropGroup</b></div>" + "".join(
        f"<div>{sw(c)}{k}</div>" for k, c in CROP.items())
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--huc12", nargs="+", required=True)
    ap.add_argument("--year", type=int, help="WRLU survey year of the fields to draw (default: latest)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import folium

    G = args.graph
    E = {f.stem: pd.read_parquet(f) for f in (G / "edges").glob("*.parquet")}
    N = {f.stem: gpd.read_parquet(f) for f in (G / "nodes").glob("*.parquet")}
    con = E["contains"]
    h12 = N["huc12"][N["huc12"]["huc12"].isin(args.huc12)]
    if h12.empty:
        sys.exit(f"{args.huc12} not in {G}")
    cats = set(con.loc[con["src"].isin(h12["id"]) & (con["dst_type"] == "catchment"), "dst"])
    inside = set(con.loc[con["src"].isin(cats), "dst"])
    fls = set(E["drains_to"].loc[E["drains_to"]["src"].isin(cats), "dst"])
    keep = {
        "huc8": N["huc8"][N["huc8"]["huc8"].isin(h12["huc12"].str[:8])], "huc12": h12,
        "catchment": N["catchment"][N["catchment"]["id"].isin(cats)],
        "flowline": N["flowline"][N["flowline"]["id"].isin(fls)],
        "waterbody": N["waterbody"][N["waterbody"]["id"].isin(inside)],
        "field": N["field"][N["field"]["id"].isin(inside)],
        "field_prev": None,
        "diversion_point": N["diversion_point"][N["diversion_point"]["id"].isin(inside)],
    }
    fy = keep["field"]
    year = args.year or int(fy["year"].max()) if "year" in fy else None
    if year is not None:
        keep["field"] = fy[fy["year"] == year]
    pe = E.get("previous_year")
    if pe is not None and len(keep["field"]):
        pe = pe[pe["src"].isin(keep["field"]["id"])]
        keep["field_prev"] = N["field"][N["field"]["id"].isin(pe["dst"])]
    else:
        keep.pop("field_prev")
    ids = set().union(*(set(d["id"]) for d in keep.values()))
    P = pd.concat([d[["id", "lon", "lat"]] for d in N.values()]).drop_duplicates("id").set_index("id")
    xy = gpd.GeoSeries(gpd.points_from_xy(P["lon"], P["lat"]), crs=4326).to_crs(AREA_CRS)
    P["x"], P["y"] = xy.x.values, xy.y.values

    c = h12.to_crs(4326).union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=13, tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=20).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets (OSM)", show=False).add_to(m)
    line = lambda col, w=1.5, fo=0.0, dash=None: {"color": col, "weight": w, "fillOpacity": fo, "opacity": 0.95,
                                                   **({"dashArray": dash} if dash else {})}
    nodecols = lambda d: d.drop(columns=["lon", "lat"])
    # node shapes
    layer(m, nodecols(keep["huc8"]), sw("#ffffff") + "node · HUC8", line("#ffffff", 3, dash="10 6"))
    layer(m, nodecols(keep["huc12"]), sw("#e5e7eb") + "node · HUC12", line("#e5e7eb", 2.5))
    layer(m, nodecols(keep["catchment"]), sw("#94a3b8") + "node · Catchment", line("#94a3b8", 1, 0.03, "3 3"))
    f = keep["field"]
    layer(m, nodecols(f), "node · Field (colour = CropGroup)", line("#22c55e", 1, 0.35),
          color_col=f["CropGroup"].map(CROP).fillna("#e5e7eb"))
    if "field_prev" in keep:
        fp = keep["field_prev"]
        layer(m, nodecols(fp), sw("#fde047") + f"node · Field, previous year ({', '.join(map(str, sorted(fp['year'].unique())))})",
              line("#fde047", 2, 0.0, "4 3"), show=False)
    layer(m, nodecols(keep["waterbody"]), sw("#22d3ee") + "node · Waterbody", line("#22d3ee", 1.5, 0.45))
    layer(m, nodecols(keep["flowline"]), sw("#38bdf8") + "node · Flowline", line("#38bdf8", 2.5))
    d = keep["diversion_point"]
    layer(m, nodecols(d), "node · DiversionPoint (colour = TYPE)",
          {"color": "#111827", "fillOpacity": 1, "weight": 0.8}, radius=4,
          color_col=d["TYPE"].map(POD_TYPE).fillna("#ffffff"))
    # edges
    for rel, a, b, col, directed, show in EDGES:
        e = E.get(rel)
        if e is None:
            continue
        e = e[(e["src_type"] == a) & (e["dst_type"] == b) & e["src"].isin(ids) & e["dst"].isin(ids)]
        if e.empty:
            continue
        A, B = P.loc[e["src"], ["x", "y"]].values, P.loc[e["dst"], ["x", "y"]].values
        geom = arrows(A, B, max_m=50) if directed else gpd.GeoSeries.from_xy(A[:, 0], A[:, 1]).shortest_line(
            gpd.GeoSeries.from_xy(B[:, 0], B[:, 1])).values
        if year is not None and (rel == "adjacent_to" or (rel == "contains" and b == "field")):
            e = e[e["dst"].isin(keep["field"]["id"])]
        cols = [k for k in ("src", "dst", "method", "share", "shared_m", "iou", "share_new", "share_old", "same_shape")
                if k in e.columns]
        g = gpd.GeoDataFrame(e[cols].reset_index(drop=True), geometry=list(geom), crs=AREA_CRS)
        given = (rel, a) in GIVEN
        layer(m, g, f"edge · {a} → {rel} → {b}" + (" (given)" if given else " (built)"),
              line(col, 2 if given else 1.8, 0, None if given else "6 4"), show=show)
    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(17,24,39,.9);color:#f9fafb;"
        "font:12px/1.45 system-ui,sans-serif;padding:8px 10px;border-radius:6px;max-width:330px'>"
        f"<b>Utah hydrology knowledge graph · HUC12 {', '.join(args.huc12)}"
        f"{' · fields ' + str(year) if year else ''}</b>"
        f"<div style='margin-top:4px'><b>Nodes</b> (one per raw row)</div>{schema_box()}</div>"))
    out = args.out or G / f"map_{args.huc12[0]}.html"
    m.save(out)
    print(f"[map] wrote {out} ({out.stat().st_size / 1e6:.1f} MB); "
          + ", ".join(f"{k} {len(v):,}" for k, v in keep.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
