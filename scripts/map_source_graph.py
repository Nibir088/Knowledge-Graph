#!/usr/bin/env python3
"""Satellite map of a source graph (scripts/build_source_graph.py), to check every edge by eye.

    python scripts/map_source_graph.py --graph graph_CA_1804 --raw /scratch/.../raw
    python scripts/map_source_graph.py --graph graph_CA_1804 --raw ... --detail-huc8 18040003 18040001

Layers are of two kinds (see the legend on the map):
  GIVEN  taken from the data as published: muted colours, solid thin lines
  BUILT  constructed by a rule in build_source_graph.py: bright colours, dashed or thick lines;
         click any of them for the rule's inputs (distance, names, weights)

Whole study area: HUC8/HUC12 lines, CAFOs, sewage plants and outfalls, discharges_to,
outlet reaches, facilities close to a HUC12 line. Detail watersheds (--detail-huc8; default:
the HUC8 with the most sewage plants): every reach and waterbody, lake flows_to edges (and
the ones dropped), pond drains_to, CAFO drains_to, reaches crossing their HUC12 line.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*geographic CRS.*")

from kgdata.graph_io import load_tables  # noqa: E402

AREA_CRS = 5070
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
LABELS = "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
# colours: GIVEN muted, BUILT bright
C = {"huc": "#e5e7eb", "reach": "#7dd3fc", "canal": "#bef264", "lake": "#38bdf8", "cafo": "#fb923c",
     "sewage": "#3b82f6", "outfall": "#22d3ee",
     "discharge": "#facc15", "unlinked": "#ef4444", "outlet": "#e879f9", "inflow": "#22c55e",
     "outflow": "#a855f7", "dropped": "#ef4444", "pond_drain": "#f472b6", "cafo_drain": "#f97316",
     "crossing": "#fb7185", "near_line": "#ffffff"}


def to_wgs(g, tol=None):
    g = g.to_crs(4326)
    geom = g.geometry.simplify(tol) if tol else g.geometry
    g = g.set_geometry(shapely.set_precision(geom.values, 1e-6))
    return g[~g.geometry.is_empty]


def gj(m, g, name, style, fields=None, show=True, point=None):
    import folium
    g = g.copy()
    for c in g.columns:
        if c != "geometry":
            g[c] = g[c].astype(str).where(g[c].notna(), "")
    kw = {}
    if fields:
        kw["tooltip"] = folium.GeoJsonTooltip(fields=fields, sticky=False)
        kw["popup"] = folium.GeoJsonPopup(fields=fields, max_width=420)
    if point:
        kw["marker"] = folium.CircleMarker(**point)
    fg = folium.FeatureGroup(name=f"{name} ({len(g):,})", show=show)
    folium.GeoJson(g.to_json(), style_function=lambda f, s=style: s, **kw).add_to(fg)
    fg.add_to(m)


def legend(m, detail):
    import folium
    rows = [("GIVEN (as published)", None, ""),
            ("HUC8 / HUC12 boundary", C["huc"], "line"), ("stream / river", C["reach"], "line"),
            ("canal / ditch / pipeline", C["canal"], "line"), ("lake / pond / reservoir", C["lake"], "box"),
            ("CAFO (Cal-FF footprint)", C["cafo"], "box"), ("sewage plant (EPA point)", C["sewage"], "dot"),
            ("outfall (EPA)", C["outfall"], "dot"),
            ("BUILT (by a rule) — click for details; switch layers on at the right", None, ""),
            ("discharges_to: discharge point → nearest water", C["discharge"], "dash"),
            ("plant with no water within the snap distance", C["unlinked"], "ring"),
            ("outlet: huc12 → reach (lowest HydroSeq)", C["outlet"], "line"),
            ("contains: facility near a HUC12 line", C["near_line"], "ring"),
            ("contains: reach crossing its HUC12 line", C["crossing"], "line"),
            ("flows_to: reach → lake (enters)", C["inflow"], "line"),
            ("flows_to: lake → reach (leaves)", C["outflow"], "line"),
            ("flows_to dropped (closed a loop)", C["dropped"], "dash"),
            ("drains_to: pond → reach of its catchment", C["pond_drain"], "dash"),
            ("drains_to: CAFO → reach (area share)", C["cafo_drain"], "dash")]
    html = []
    for label, col, kind in rows:
        if col is None:
            html.append(f"<div style='margin-top:6px;font-weight:600'>{label}</div>")
            continue
        sym = {"line": f"border-top:3px solid {col};height:0;margin-top:7px",
               "dash": f"border-top:3px dashed {col};height:0;margin-top:7px",
               "box": f"background:{col};opacity:.7;height:10px",
               "dot": f"background:{col};border-radius:50%;height:10px;width:10px",
               "ring": f"border:2px solid {col};border-radius:50%;height:8px;width:8px"}[kind]
        html.append(f"<div style='display:flex;gap:6px;align-items:flex-start'><div style='width:22px;{sym}'></div>"
                    f"<div>{label}</div></div>")
    box = (f"<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(17,24,39,.88);"
           f"color:#f9fafb;font:12px/1.35 system-ui,sans-serif;padding:8px 10px;border-radius:6px;max-width:300px'>"
           f"<div style='font-weight:700'>Source graph check</div><div>detail HUC8: {', '.join(detail)}</div>"
           + "".join(html) + "</div>")
    m.get_root().html.add_child(folium.Element(box))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True, help="output folder of build_source_graph.py")
    ap.add_argument("--raw", type=Path, required=True, help="the download folder used for the graph")
    ap.add_argument("--detail-huc8", nargs="+", help="HUC8s drawn in full (default: most sewage plants)")
    ap.add_argument("--near-line-m", type=float, default=300, help="flag facilities this close to a HUC12 line")
    ap.add_argument("--out", type=Path, help="HTML file (default <graph>/graph_map.html)")
    args = ap.parse_args()
    import folium

    meta = json.loads((args.graph / "graph_meta.json").read_text())
    hu4s = meta["huc4"]
    nodes, edges = load_tables(args.graph)
    reach_n, wb_n, cafo_n, sew_n = nodes["reach"], nodes["waterbody"], nodes["cafo"], nodes["sewage"]
    if args.detail_huc8:
        detail = args.detail_huc8
    else:
        detail = [sew_n["huc12"].str[:8].value_counts().index[0]] if len(sew_n) else \
            [reach_n["huc12"].str[:8].value_counts().index[-1]]
    print(f"[map] detail HUC8s: {', '.join(detail)}")

    # ---- geometries from the download folder
    h12 = pd.concat([gpd.read_parquet(f, columns=["huc12", "name", "tohuc", "geometry"])
                     for f in sorted((args.raw / "wbd").glob("*/WBDHU12.parquet"))])
    h12 = h12[h12["huc12"].isin(set(nodes["huc12"]["code"]))].to_crs(AREA_CRS).reset_index(drop=True)
    h8 = h12.assign(huc8=h12["huc12"].str[:8]).dissolve("huc8").reset_index()[["huc8", "geometry"]]
    h8 = h8.merge(nodes["huc8"][["code", "name"]], left_on="huc8", right_on="code", how="left")
    fl = pd.concat([gpd.read_parquet(args.raw / "nhdplus_hr" / h / "NHDFlowline.parquet",
                                     columns=["NHDPlusID", "ftype_name", "geometry"]) for h in hu4s])
    fl["id"] = "reach:" + fl["NHDPlusID"].astype("int64").astype(str)
    fl = fl.drop_duplicates("id").set_index("id")
    fl = gpd.GeoDataFrame(fl, geometry="geometry", crs=fl.crs).to_crs(AREA_CRS)
    fl["geometry"] = shapely.force_2d(fl.geometry.values)
    wb = pd.concat([gpd.read_parquet(args.raw / "nhdplus_hr" / h / "NHDWaterbody.parquet",
                                     columns=["Permanent_Identifier", "geometry"]) for h in hu4s])
    wb["id"] = "waterbody:" + wb["Permanent_Identifier"].astype(str)
    wb = wb.drop_duplicates("id").set_index("id")
    wb = gpd.GeoDataFrame(wb, geometry="geometry", crs=wb.crs).to_crs(AREA_CRS)
    wb = wb[wb.index.isin(set(wb_n["id"]))]
    geom_of = pd.concat([fl.geometry, wb.geometry])

    in_detail_r = reach_n[reach_n["huc12"].fillna("").str[:8].isin(detail)].set_index("id")
    in_detail_w = wb_n[wb_n["huc12"].fillna("").str[:8].isin(detail)].set_index("id")

    m = folium.Map(location=[float(reach_n["lat"].median()), float(reach_n["lon"].median())], zoom_start=9,
                   tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=19).add_to(m)
    folium.TileLayer(tiles=LABELS, attr="Esri", name="Place names", overlay=True, show=False).add_to(m)

    # ================= GIVEN
    g = to_wgs(h12, 30)
    g["tohuc"] = g["tohuc"].astype(str)
    gj(m, g[["huc12", "name", "tohuc", "geometry"]], "GIVEN · HUC12 boundaries (WBD)",
       {"color": C["huc"], "weight": 1, "fillOpacity": 0, "opacity": 0.6}, ["huc12", "name", "tohuc"])
    gj(m, to_wgs(h8, 50)[["huc8", "name", "geometry"]], "GIVEN · HUC8 boundaries (WBD)",
       {"color": C["huc"], "weight": 3, "fillOpacity": 0, "opacity": 0.9}, ["huc8", "name"])

    rd = fl.loc[fl.index.intersection(in_detail_r.index)].join(
        in_detail_r[["ftype", "stream_order", "huc12", "q_m3s"]])
    rd["reach"] = rd.index
    for canal, colour, label in ((False, C["reach"], "streams / rivers"), (True, C["canal"], "canals / ditches / pipelines")):
        sub = rd[rd["ftype"].isin(["CanalDitch", "Pipeline", "UndergroundConduit"]) == canal]
        gj(m, to_wgs(sub[["reach", "ftype", "stream_order", "huc12", "q_m3s", "geometry"]], 5),
           f"GIVEN · {label} (detail)", {"color": colour, "weight": 1.2, "opacity": 0.8},
           ["reach", "ftype", "stream_order", "huc12", "q_m3s"])
    wd = wb.loc[wb.index.intersection(in_detail_w.index)].join(in_detail_w[["ftype", "area_m2", "on_network", "treatment_pond"]])
    wd["waterbody"] = wd.index
    gj(m, to_wgs(wd[["waterbody", "ftype", "area_m2", "on_network", "treatment_pond", "geometry"]], 5),
       "GIVEN · lakes / ponds / reservoirs (detail)", {"color": C["lake"], "weight": 1, "fillOpacity": 0.25},
       ["waterbody", "ftype", "area_m2", "on_network", "treatment_pond"])

    cf = args.raw / "ca_cafo" / "cal_ff_facilities.parquet"
    foot = None
    if cf.exists():
        foot = gpd.read_parquet(cf, columns=["facility_id", "animal_type", "geometry"])
        foot["id"] = "cafo:CA-CALFF-" + foot["facility_id"].astype(str)
        foot = foot[foot["id"].isin(set(cafo_n["id"]))].to_crs(AREA_CRS)
        foot["geometry"] = foot.geometry.make_valid().buffer(0)        # some footprints self-intersect
        gj(m, to_wgs(foot[["id", "animal_type", "geometry"]], 2), "GIVEN · CAFO footprints (Cal-FF)",
           {"color": C["cafo"], "weight": 1.5, "fillOpacity": 0.35}, ["id", "animal_type"])
    cp = gpd.GeoDataFrame(cafo_n, geometry=gpd.points_from_xy(cafo_n["lon"], cafo_n["lat"]), crs=4326)
    gj(m, cp[["id", "animal_type", "status", "huc12", "geometry"]], "GIVEN · CAFO points (Cal-FF)",
       {"color": "#111827", "fillColor": C["cafo"], "fillOpacity": 0.9, "weight": 1},
       ["id", "animal_type", "status", "huc12"], point={"radius": 4})
    sp = gpd.GeoDataFrame(sew_n, geometry=gpd.points_from_xy(sew_n["lon"], sew_n["lat"]), crs=4326)
    sp_cols = ["id", "status", "facility_type", "receiving_water_echo", "flow_mgd", "linked_to_water", "huc12"]
    gj(m, sp[sp_cols + ["geometry"]], "GIVEN · sewage plants (EPA point)",
       {"color": "#111827", "fillColor": C["sewage"], "fillOpacity": 1, "weight": 1.5}, sp_cols, point={"radius": 7})

    # ================= BUILT
    # discharges_to
    d = edges["discharges_to"].copy()
    if len(d):
        pts = gpd.GeoSeries(gpd.points_from_xy(d["from_lon"], d["from_lat"]), crs=4326).to_crs(AREA_CRS)
        tgt = geom_of.reindex(d["dst"]).values
        d["geometry"] = shapely.shortest_line(pts.values, tgt)
        d = d.merge(sew_n[["id", "receiving_water_echo"]], left_on="src", right_on="id", how="left")
        dl = gpd.GeoDataFrame(d, geometry="geometry", crs=AREA_CRS)
        f = ["src", "dst", "dst_type", "distance_m", "via", "outfalls", "receiving_water_echo"]
        gj(m, to_wgs(dl[f + ["geometry"]]), "BUILT · discharges_to (discharge point → nearest water)",
           {"color": C["discharge"], "weight": 4, "dashArray": "6 4"}, f)
        op = gpd.GeoDataFrame(d[f], geometry=pts.values, crs=AREA_CRS)
        gj(m, to_wgs(op), "BUILT · discharges_to: discharge point used",
           {"color": "#111827", "fillColor": C["outfall"], "fillOpacity": 1, "weight": 1}, f, point={"radius": 5})
        tg = gpd.GeoDataFrame(d[f], geometry=tgt, crs=AREA_CRS)
        gj(m, to_wgs(tg), "BUILT · discharges_to: water it was linked to",
           {"color": C["discharge"], "weight": 5, "opacity": 0.9, "fillOpacity": 0.2}, f)
    un = sp[~sp["linked_to_water"].astype(bool)]
    gj(m, un[sp_cols + ["geometry"]], "BUILT · plants with no water within the snap distance",
       {"color": C["unlinked"], "fillOpacity": 0, "weight": 3}, sp_cols, point={"radius": 12})

    # outlet
    o = edges["outlet"].merge(nodes["huc12"][["id", "name", "tohuc"]], left_on="src", right_on="id", how="left")
    o = o.merge(reach_n[["id", "ftype", "stream_order", "hydroseq"]], left_on="dst", right_on="id", how="left",
                suffixes=("", "_r"))
    o["geometry"] = geom_of.reindex(o["dst"]).values
    og = gpd.GeoDataFrame(o, geometry="geometry", crs=AREA_CRS)
    f = ["src", "name", "tohuc", "dst", "ftype", "stream_order", "hydroseq"]
    gj(m, to_wgs(og[f + ["geometry"]]), "BUILT · outlet (huc12 → reach with lowest HydroSeq)",
       {"color": C["outlet"], "weight": 6, "opacity": 0.95}, f, show=False)
    ends = og.copy()
    ends["geometry"] = shapely.get_point(shapely.get_geometry(og.geometry.values, -1), -1)   # downstream end
    gj(m, to_wgs(ends[f + ["geometry"]]), "BUILT · outlet point (downstream end)",
       {"color": "#111827", "fillColor": C["outlet"], "fillOpacity": 1, "weight": 1}, f, point={"radius": 4}, show=False)

    # contains: facilities near a HUC12 line
    border = h12.boundary.union_all()
    fac = pd.concat([cafo_n[["id", "huc12", "lon", "lat"]], sew_n[["id", "huc12", "lon", "lat"]]])
    fp = gpd.GeoDataFrame(fac, geometry=gpd.points_from_xy(fac["lon"], fac["lat"]), crs=4326).to_crs(AREA_CRS)
    fp["to_line_m"] = fp.distance(border).round(0)
    near = fp[fp["to_line_m"] < args.near_line_m]
    gj(m, to_wgs(near[["id", "huc12", "to_line_m", "geometry"]]),
       f"BUILT · contains: facility < {args.near_line_m:g} m from a HUC12 line",
       {"color": C["near_line"], "fillOpacity": 0, "weight": 2.5}, ["id", "huc12", "to_line_m"], point={"radius": 10}, show=False)

    # contains: detail reaches that cross their HUC12 line
    poly = h12.set_index("huc12").geometry
    rr = rd[rd["huc12"].notna()].copy()
    own = poly.reindex(rr["huc12"]).values
    inside_len = shapely.length(shapely.intersection(rr.geometry.values, own))
    rr["share_in_huc12"] = np.round(inside_len / np.maximum(shapely.length(rr.geometry.values), 1e-9), 3)
    cross = rr[rr["share_in_huc12"] < 0.999]
    gj(m, to_wgs(cross[["reach", "ftype", "huc12", "share_in_huc12", "geometry"]], 5),
       "BUILT · contains: reach crossing its HUC12 line (detail)",
       {"color": C["crossing"], "weight": 4, "opacity": 0.9}, ["reach", "ftype", "huc12", "share_in_huc12"], show=False)

    # flows_to with lakes (detail), and the dropped ones
    det_ids = set(in_detail_r.index) | set(in_detail_w.index)
    fw = edges["flows_to"]
    fw = fw[(fw["src_type"] != "reach") | (fw["dst_type"] != "reach")]
    fw = fw[fw["src"].isin(det_ids) | fw["dst"].isin(det_ids)]
    dr = pd.read_parquet(args.graph / "review" / "dropped_flows_to.parquet") \
        if (args.graph / "review" / "dropped_flows_to.parquet").exists() else pd.DataFrame(columns=fw.columns)
    dr = dr[dr["src"].isin(det_ids) | dr["dst"].isin(det_ids)]
    ll = (fw["src_type"] == "waterbody") & (fw["dst_type"] == "waterbody")
    for sel, colour, label in ((fw["dst_type"].eq("waterbody") & ~ll, C["inflow"], "flows_to reach → lake (enters)"),
                               (fw["src_type"].eq("waterbody") & ~ll, C["outflow"], "flows_to lake → reach (leaves)")):
        e = fw[sel].copy()
        rid = np.where(e["src_type"] == "reach", e["src"], e["dst"])           # draw the reach of the edge
        e["geometry"] = geom_of.reindex(rid).values
        gj(m, to_wgs(gpd.GeoDataFrame(e, geometry="geometry", crs=AREA_CRS).dropna(subset=["geometry"]), 5),
           f"BUILT · {label} (detail)", {"color": colour, "weight": 4, "opacity": 0.9}, ["src", "dst"], show=False)
    e = fw[ll].copy()
    if len(e):
        e["geometry"] = shapely.shortest_line(shapely.point_on_surface(geom_of.reindex(e["src"]).values),
                                              shapely.point_on_surface(geom_of.reindex(e["dst"]).values))
        gj(m, to_wgs(gpd.GeoDataFrame(e, geometry="geometry", crs=AREA_CRS)), "BUILT · flows_to lake → lake (detail)",
           {"color": C["outflow"], "weight": 3, "dashArray": "8 4"}, ["src", "dst"], show=False)
    if len(dr):
        rid = np.where(dr["src_type"] == "reach", dr["src"], dr["dst"])
        dr = dr.assign(geometry=geom_of.reindex(rid).values)
        gj(m, to_wgs(gpd.GeoDataFrame(dr, geometry="geometry", crs=AREA_CRS).dropna(subset=["geometry"]), 5),
           "BUILT · flows_to dropped: closed a loop (detail)",
           {"color": C["dropped"], "weight": 5, "dashArray": "4 4"}, ["src", "dst", "reason"], show=False)

    # drains_to: pond -> reach, cafo -> reach (detail)
    dt = edges["drains_to"]
    for typ, colour, label in (("waterbody", C["pond_drain"], "drains_to pond → reach of its catchment"),
                               ("cafo", C["cafo_drain"], "drains_to CAFO → reach (area share)")):
        e = dt[(dt["src_type"] == typ) & dt["dst"].isin(set(in_detail_r.index))].copy()
        if not len(e):
            continue
        if typ == "cafo":
            src_geom = (foot.set_index("id").geometry if foot is not None else cp.to_crs(AREA_CRS).set_index("id").geometry)
            src_pt = shapely.point_on_surface(src_geom.reindex(e["src"]).values)
        else:
            src_pt = shapely.point_on_surface(geom_of.reindex(e["src"]).values)
        e["geometry"] = shapely.shortest_line(src_pt, geom_of.reindex(e["dst"]).values)
        e["length_m"] = np.round(shapely.length(e["geometry"].values), 0)
        cols = ["src", "dst", "length_m"] + (["weight"] if "weight" in e and e["weight"].notna().any() else [])
        gj(m, to_wgs(gpd.GeoDataFrame(e[cols + ["geometry"]], geometry="geometry", crs=AREA_CRS)),
           f"BUILT · {label} (detail)", {"color": colour, "weight": 2.5, "dashArray": "5 5"}, cols, show=False)

    # huc12 -> huc12 (given), off by default
    hd = dt[dt["src_type"] == "huc12"].copy()
    cen = h12.set_index("huc12").geometry.representative_point()
    hd["geometry"] = shapely.shortest_line(cen.reindex(hd["src"].str[6:]).values, cen.reindex(hd["dst"].str[6:]).values)
    gj(m, to_wgs(gpd.GeoDataFrame(hd[["src", "dst", "geometry"]], geometry="geometry", crs=AREA_CRS)),
       "GIVEN · huc12 → huc12 (WBD tohuc)", {"color": C["huc"], "weight": 1.5, "opacity": 0.8}, ["src", "dst"], show=False)

    dbox = to_wgs(h8[h8["huc8"].isin(detail)]).total_bounds
    m.fit_bounds([[dbox[1], dbox[0]], [dbox[3], dbox[2]]])
    legend(m, detail)
    folium.LayerControl(collapsed=False).add_to(m)
    out = args.out or (args.graph / "graph_map.html")
    m.save(str(out))
    print(f"[map] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"[map] reaches crossing their HUC12 line (detail): {len(cross):,} of {len(rr):,}; facilities < "
          f"{args.near_line_m:g} m from a HUC12 line: {len(near):,} of {len(fp):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
