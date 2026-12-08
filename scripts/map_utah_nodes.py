#!/usr/bin/env python3
"""Satellite map of the raw Utah node layers (no edges, no processing) for a few HUC12s.

    python scripts/map_utah_nodes.py --raw <raw> --huc12 160202020503 [160202030306 ...]

Every layer is one raw dataset, drawn with its own geometry (polygon / line / point) and every raw
attribute in the popup. Each layer (and each TYPE / NodeType / FType class) can be switched on and off
in the layer box. Features are taken where they intersect the chosen HUC12s; nothing is merged,
snapped or estimated. Writes <out> (default: utah_nodes_<huc12>.html).

Node layers
  Field           WRLU 2025 polygons                         key OBJECTID
  DiversionPoint  Points of Diversion, USES contains "I"     key OBJECTID   (one row = one right at one point)
  PlaceOfUse      Place of Use (Irrigation) polygons         key RECORD_ID
  Aquifer         Aquifer Areas polygons                     key OBJECTID
  NetworkNode     Distribution Network nodes (points)        key NodeId
  NetworkLine     Distribution Network lines                 key recordId
  NetworkField    Distribution Network delivery polygons     key OBJECTID
  Flowline        NHDPlus HR flowlines (+VAA, EROMMA by id)  key NHDPlusID
  Catchment       NHDPlus HR catchments                      key NHDPlusID
  Waterbody       NHDPlus HR waterbodies                     key Permanent_Identifier
  HUC12 / HUC8    WBD                                        key huc code
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_source_graph import ESRI  # noqa: E402

DROP = {"Shape__Area", "Shape__Length", "GlobalID", "Creator", "CreationDate", "Editor", "EditDate", "URL",
        "dbURL", "WebLink", "Date_only", "Text_Multiline", "huc4", "shape_length", "shape_area", "tnmid",
        "metasourceid", "sourcedatadesc", "sourceoriginator", "sourcefeatureid", "loaddate", "referencegnis_ids"}
POD_TYPE = {"Underground": "#f59e0b", "Surface": "#111827", "Rediversion": "#6366f1", "Spring": "#2dd4bf",
            "Abandonded Well": "#78716c", "Drain": "#a16207", "Point to Point": "#ec4899", "Point of Return": "#ef4444"}
NODE_TYPE = {0: ("canal point (turnout, pump, split)", "#e5e7eb"), 1: ("reservoir", "#0ea5e9"),
             2: ("municipal / industrial user", "#f43f5e"), 3: ("delivery to fields", "#22c55e"),
             4: ("spring", "#2dd4bf"), 5: ("well", "#f59e0b")}
FTYPE = {460: ("stream / river", "#38bdf8"), 558: ("artificial path (through a lake)", "#0369a1"),
         336: ("canal / ditch", "#a3e635"), 428: ("pipeline", "#d946ef"), 420: ("underground conduit", "#9ca3af"),
         566: ("coastline", "#f8fafc"), 334: ("connector", "#fde047")}
WB_FTYPE = {390: "lake / pond", 436: "reservoir", 466: "swamp / marsh", 361: "playa", 378: "ice mass", 493: "estuary"}


def sw(col: str) -> str:
    return (f"<span style='display:inline-block;width:10px;height:10px;background:{col};"
            f"border:1px solid #111;margin-right:4px'></span>")


def clean(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    g = g[[c for c in g.columns if c not in DROP]].to_crs(4326)
    g = g.set_geometry(shapely.force_2d(shapely.set_precision(g.geometry.values, 1e-7)))
    g = g[~g.geometry.is_empty]
    for c in ("BegDate", "EndDate"):  # epoch ms -> date, display only
        if c in g:
            g[c] = pd.to_datetime(g[c], unit="ms", errors="coerce").dt.date
    for c in g.columns:
        if c != "geometry":
            g[c] = g[c].astype(str).where(g[c].notna(), "")
    return g


def layer(m, g, name, style, show=True, radius=None, color_col=None):
    import folium
    if not len(g):
        return
    if color_col is not None:
        g = g.assign(_col=list(color_col))
    g = clean(g)
    fields = [c for c in g.columns if c not in ("geometry", "_col")]
    kw = {"tooltip": folium.GeoJsonTooltip(fields=fields[:4], sticky=False),
          "popup": folium.GeoJsonPopup(fields=fields, max_width=460)}
    if radius:
        kw["marker"] = folium.CircleMarker(radius=radius, fill=True)
    fn = (lambda f, s=style: {**s, "color": f["properties"]["_col"], "fillColor": f["properties"]["_col"]}
          if "_col" in f["properties"] else s)
    fg = folium.FeatureGroup(name=f"{name} ({len(g):,})", show=show)
    folium.GeoJson(g.to_json(), style_function=fn, **kw).add_to(fg)
    fg.add_to(m)


def pick(path: Path, area, cols=None) -> gpd.GeoDataFrame:
    g = gpd.read_parquet(path, columns=cols)
    a = area.to_crs(g.crs).union_all()
    g = g.iloc[g.sindex.query(a, predicate="intersects")]  # whole feature kept, not clipped
    return g.sort_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="folder with utah/, nhdplus_hr/, wbd/")
    ap.add_argument("--huc12", nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import folium

    R = args.raw
    hu2 = args.huc12[0][:2]
    h12 = gpd.read_parquet(R / "wbd" / hu2 / "WBDHU12.parquet")
    area = h12[h12["huc12"].isin(args.huc12)]
    if area.empty:
        sys.exit(f"HUC12 {args.huc12} not in {R / 'wbd' / hu2}")
    huc4s = sorted({h[:4] for h in args.huc12})
    print(f"[map] area: {', '.join(area['huc12'] + ' ' + area['name'])}")

    U = R / "utah"
    L = {}
    L["Field"] = pick(U / "wrlu.parquet", area)
    pod = pick(U / "points_of_diversion.parquet", area)
    L["DiversionPoint"] = pod[pod["USES"].str.contains("I", na=False)].copy()
    L["PlaceOfUse"] = pick(U / "place_of_use.parquet", area)
    L["Aquifer"] = pick(U / "aquifers.parquet", area)
    L["NetworkNode"] = pick(U / "network_nodes.parquet", area)
    L["NetworkLine"] = pick(U / "network_lines.parquet", area)
    L["NetworkField"] = pick(U / "network_fields.parquet", area)
    fl, ca, wb = [], [], []
    for h4 in huc4s:
        N = R / "nhdplus_hr" / h4
        f = pick(N / "NHDFlowline.parquet", area)
        vaa = pd.read_parquet(N / "NHDPlusFlowlineVAA.parquet", columns=["NHDPlusID", "StreamOrde", "HydroSeq"])
        ero = pd.read_parquet(N / "NHDPlusEROMMA.parquet", columns=["NHDPlusID", "QAMA"])
        fl.append(f.merge(vaa, on="NHDPlusID", how="left").merge(ero, on="NHDPlusID", how="left"))  # same id
        ca.append(pick(N / "NHDPlusCatchment.parquet", area))
        wb.append(pick(N / "NHDWaterbody.parquet", area))
    L["Flowline"], L["Catchment"], L["Waterbody"] = (pd.concat(x) for x in (fl, ca, wb))
    h8 = gpd.read_parquet(R / "wbd" / hu2 / "WBDHU8.parquet")
    L["HUC8"] = h8[h8["huc8"].isin({h[:8] for h in args.huc12})]
    L["HUC12"] = area

    # display helper only: how many DiversionPoint rows sit on exactly the same coordinate
    d = L["DiversionPoint"]
    xy = d.geometry.x.astype(str) + "," + d.geometry.y.astype(str)
    d["rows_at_same_xy"] = xy.map(xy.value_counts())

    c = area.to_crs(4326).union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=13, tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=20).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets (OSM)", show=False).add_to(m)

    line = lambda col, w=1.5, fo=0.0, dash=None: {"color": col, "weight": w, "fillOpacity": fo, "opacity": 0.95,
                                                   **({"dashArray": dash} if dash else {})}
    # polygons, bottom to top
    layer(m, L["HUC8"], sw("#ffffff") + "HUC8 (WBD)", line("#ffffff", 3, dash="10 6"))
    layer(m, L["HUC12"], sw("#e5e7eb") + "HUC12 (WBD)", line("#e5e7eb", 2.5))
    layer(m, L["Aquifer"], sw("#fbbf24") + "Aquifer (UGS)", line("#fbbf24", 2.5, 0.06))
    layer(m, L["Catchment"], sw("#94a3b8") + "Catchment (NHDPlus HR)", line("#94a3b8", 0.8, dash="3 3"))
    layer(m, L["NetworkField"], sw("#14b8a6") + "NetworkField (delivery area)", line("#14b8a6", 2, 0.12))
    layer(m, L["PlaceOfUse"], sw("#c084fc") + "PlaceOfUse", line("#c084fc", 1.2, 0.18))
    layer(m, L["Field"], sw("#4ade80") + "Field (WRLU 2025)", line("#4ade80", 1, 0.12))
    w = L["Waterbody"]
    w = w.assign(ftype_meaning=w["FType"].map(WB_FTYPE).fillna(""))
    layer(m, w, sw("#22d3ee") + "Waterbody (NHDPlus HR)", line("#22d3ee", 1.5, 0.35))
    # lines
    f = L["Flowline"]
    layer(m, f, "Flowline (NHDPlus HR) — colour by FType", line("#38bdf8", 2),
          color_col=f["FType"].map(lambda t: FTYPE.get(int(t), ("", "#38bdf8"))[1]))
    layer(m, L["NetworkLine"], sw("#f97316") + "NetworkLine (canal / pipe / river)", line("#f97316", 2.5, dash="8 4"))
    # points, one sub-layer per class
    n = L["NetworkNode"]
    for t, (lab, col) in NODE_TYPE.items():
        layer(m, n[n["NodeType"] == t], sw(col) + f"NetworkNode {t}: {lab}",
              {"color": "#111827", "fillColor": col, "fillOpacity": 1, "weight": 1.5}, radius=6)
    for t, col in POD_TYPE.items():
        layer(m, d[d["TYPE"] == t], sw(col) + f"DiversionPoint: {t}",
              {"color": "#ffffff", "fillColor": col, "fillOpacity": 1, "weight": 1}, radius=4)
    other = d[~d["TYPE"].isin(POD_TYPE)]
    layer(m, other, sw("#ffffff") + "DiversionPoint: other TYPE",
          {"color": "#111827", "fillColor": "#ffffff", "fillOpacity": 1, "weight": 1}, radius=4)

    folium.LayerControl(collapsed=False).add_to(m)
    rows = "".join(f"<div>{sw(col)}{lab} ({t})</div>" for t, (lab, col) in FTYPE.items()
                   if t in set(f["FType"].astype(int)))
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(17,24,39,.88);color:#f9fafb;"
        "font:12px/1.4 system-ui,sans-serif;padding:8px 10px;border-radius:6px;max-width:330px'>"
        f"<b>Utah raw node layers · HUC12 {', '.join(args.huc12)}</b><br>"
        "No edges. Each feature is one raw row. Click for all raw attributes.<br>"
        "<i>DiversionPoint: several rows can sit on the same spot (one per right); "
        "see rows_at_same_xy.</i><br><b>Flowline FType</b>" + rows + "</div>"))
    out = args.out or Path(f"utah_nodes_{args.huc12[0]}.html")
    m.save(out)
    print(f"[map] wrote {out} ({out.stat().st_size / 1e6:.1f} MB); "
          + ", ".join(f"{k} {len(v):,}" for k, v in L.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
