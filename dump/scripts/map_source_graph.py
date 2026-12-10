#!/usr/bin/env python3
"""Satellite map of a source graph (scripts/build_source_graph.py) drawn as a graph: every node
is one point, every edge a straight arrow between two node points.

    python scripts/map_source_graph.py --graph graph_CA_1804 --raw /scratch/.../raw
    python scripts/map_source_graph.py --graph graph_CA_1804 --raw ... --detail-huc8 18040003 18040001

Node points
  reach       midpoint of the flowline           huc4/8/12   a point inside the area
  waterbody   a point inside the polygon         cafo        Cal-FF point
  sewage      EPA plant point

Edges (arrow = direction; arrowhead at 60 % of the line)
  GIVEN  taken from the data as published: thin, muted colours
  BUILT  constructed by a rule in build_source_graph.py: thick, bright colours, dashed;
         click for the rule's inputs (distance, names, weights)
Every edge type is its own layer; switch them on one at a time.

Reaches, waterbodies and the edges between them are drawn only for the detail watersheds
(--detail-huc8; default: the HUC8 with the most sewage plants). The NHD shapes (stream lines,
lake outlines, HUC12 lines, CAFO footprints) are background layers, off by default, to compare
the node points with the satellite image.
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
NODE = {"huc4": "#ffffff", "huc8": "#e5e7eb", "huc12": "#d1d5db", "reach": "#7dd3fc", "canal": "#bef264",
        "waterbody": "#22d3ee", "cafo": "#fb923c", "sewage": "#3b82f6",
        "junction": "#ffffff"}
NODE_R = {"huc4": 10, "huc8": 8, "huc12": 6, "reach": 2.5, "canal": 2.5, "waterbody": 4, "cafo": 5, "sewage": 8, "junction": 3}
GIVEN = {"flows_to": "#7dd3fc", "passes_through": "#67e8f9", "huc_drains": "#e5e7eb", "huc_contains": "#9ca3af"}
BUILT = {"discharges_to": "#facc15", "lake_in": "#22c55e", "lake_out": "#a855f7", "dropped": "#ef4444",
         "pond_drains": "#f472b6", "cafo_drains": "#f97316", "contains": "#fda4af", "outlet": "#e879f9",
         "unlinked": "#ef4444", "near_line": "#ffffff", "crossing": "#fb7185"}


# ----------------------------------------------------------------------------- drawing helpers

def arrows(xy_from, xy_to, at=0.6, size=0.18, max_m=120.0):
    """Straight line A -> B plus a small arrowhead at `at` of its length (AREA_CRS metres)."""
    a, b = np.asarray(xy_from, float), np.asarray(xy_to, float)
    v = b - a
    L = np.hypot(v[:, 0], v[:, 1])
    u = v / np.maximum(L, 1e-9)[:, None]
    p = a + at * v
    s = np.minimum(size * L, max_m)[:, None]
    perp = np.stack([-u[:, 1], u[:, 0]], 1)
    w1, w2 = p - s * u + 0.5 * s * perp, p - s * u - 0.5 * s * perp
    return [shapely.MultiLineString([[tuple(a[i]), tuple(b[i])], [tuple(w1[i]), tuple(p[i]), tuple(w2[i])]])
            for i in range(len(a))]


def gj(m, g, name, style, fields=None, show=True, point=None):
    import folium
    g = g.to_crs(4326)
    g = g.set_geometry(shapely.set_precision(g.geometry.values, 1e-6))
    g = g[~g.geometry.is_empty]
    for c in g.columns:
        if c != "geometry":
            g[c] = g[c].astype(str).where(g[c].notna(), "")
    kw = {}
    if fields:
        kw["tooltip"] = folium.GeoJsonTooltip(fields=fields, sticky=False)
        kw["popup"] = folium.GeoJsonPopup(fields=fields, max_width=420)
    if point:
        kw["marker"] = folium.CircleMarker(fill=True, **point)
    fg = folium.FeatureGroup(name=f"{name} ({len(g):,})", show=show)
    folium.GeoJson(g.to_json(), style_function=lambda f, s=style: s, **kw).add_to(fg)
    fg.add_to(m)


def legend(m, detail):
    import folium
    rows = [("NODES (one point each)", None, ""),
            ("HUC4 / HUC8 / HUC12 (point inside the area)", NODE["huc12"], "dot"),
            ("reach: stream / river (midpoint)", NODE["reach"], "dot"),
            ("junction: where reaches meet (line end)", NODE["junction"], "dot"), ("reach: canal / ditch / pipeline", NODE["canal"], "dot"),
            ("waterbody (point inside)", NODE["waterbody"], "dot"), ("CAFO", NODE["cafo"], "dot"),
            ("sewage plant", NODE["sewage"], "dot"),
            ("GIVEN edges (from the data)", None, ""),
            ("flows_to reach → junction → reach", GIVEN["flows_to"], "line"), ("passes_through reach → lake", GIVEN["passes_through"], "line"),
            ("huc12 → huc12 (tohuc) · contains huc → huc", GIVEN["huc_drains"], "line"),
            ("BUILT edges (by a rule; click for details)", None, ""),
            ("discharges_to sewage → water", BUILT["discharges_to"], "dash"),
            ("flows_to reach → lake (enters)", BUILT["lake_in"], "dash"),
            ("flows_to lake → reach / lake (leaves)", BUILT["lake_out"], "dash"),
            ("flows_to dropped (closed a loop)", BUILT["dropped"], "dash"),
            ("drains_to pond → reach", BUILT["pond_drains"], "dash"),
            ("drains_to CAFO → reach", BUILT["cafo_drains"], "dash"),
            ("contains huc12 → node", BUILT["contains"], "dash"),
            ("outlet huc12 → reach", BUILT["outlet"], "dash"),
            ("plant not linked to water", BUILT["unlinked"], "ring"),
            ("node near / across a HUC12 line", BUILT["near_line"], "ring")]
    html = []
    for label, col, kind in rows:
        if col is None:
            html.append(f"<div style='margin-top:6px;font-weight:600'>{label}</div>")
            continue
        sym = {"line": f"border-top:2px solid {col};height:0;margin-top:7px",
               "dash": f"border-top:3px dashed {col};height:0;margin-top:7px",
               "dot": f"background:{col};border:1px solid #111;border-radius:50%;height:9px;width:9px",
               "ring": f"border:2px solid {col};border-radius:50%;height:8px;width:8px"}[kind]
        html.append(f"<div style='display:flex;gap:6px;align-items:flex-start'><div style='width:22px;{sym}'></div>"
                    f"<div>{label}</div></div>")
    box = (f"<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(17,24,39,.88);"
           f"color:#f9fafb;font:12px/1.35 system-ui,sans-serif;padding:8px 10px;border-radius:6px;max-width:300px'>"
           f"<div style='font-weight:700'>Source graph (nodes and edges)</div>"
           f"<div>reaches/lakes drawn for HUC8 {', '.join(detail)}</div>" + "".join(html) + "</div>")
    m.get_root().html.add_child(folium.Element(box))


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True, help="output folder of build_source_graph.py")
    ap.add_argument("--raw", type=Path, required=True, help="the download folder used for the graph")
    ap.add_argument("--detail-huc8", nargs="+", help="HUC8s whose reaches and waterbodies are drawn")
    ap.add_argument("--near-line-m", type=float, default=300, help="flag facilities this close to a HUC12 line")
    ap.add_argument("--out", type=Path, help="HTML file (default <graph>/graph_map.html)")
    args = ap.parse_args()
    import folium

    meta = json.loads((args.graph / "graph_meta.json").read_text())
    hu4s = meta["huc4"]
    nodes, edges = load_tables(args.graph)
    sew_n = nodes["sewage"]
    detail = args.detail_huc8 or ([sew_n["huc12"].str[:8].value_counts().index[0]] if len(sew_n)
                                  else [nodes["reach"]["huc12"].str[:8].value_counts().index[-1]])
    print(f"[map] detail HUC8s: {', '.join(detail)}")

    # ---- one point per node (AREA_CRS)
    alln = []
    for t, df in nodes.items():
        alln.append(pd.DataFrame({"id": df["id"], "type": t, "lon": df["lon"], "lat": df["lat"]}))
    allpts = pd.concat(alln, ignore_index=True).dropna(subset=["lon", "lat"])
    xy = gpd.GeoSeries(gpd.points_from_xy(allpts["lon"], allpts["lat"]), crs=4326).to_crs(AREA_CRS)
    P = pd.DataFrame({"x": xy.x.values, "y": xy.y.values}, index=allpts["id"].values)
    P = P[~P.index.duplicated()]

    def in_detail(df):
        return df["huc12"].fillna("").str[:8].isin(detail)

    det_reach = nodes["reach"][in_detail(nodes["reach"])]
    det_wb = nodes["waterbody"][in_detail(nodes["waterbody"])]
    det_j = nodes["junction"][in_detail(nodes["junction"])] if "junction" in nodes else nodes["reach"].iloc[:0]
    det_ids = set(det_reach["id"]) | set(det_wb["id"]) | set(det_j["id"])

    def node_layer(df, name, colour, radius, fields, show=True, ring=None):
        g = gpd.GeoDataFrame(df[fields], geometry=gpd.points_from_xy(P.loc[df["id"], "x"], P.loc[df["id"], "y"]),
                             crs=AREA_CRS)
        style = {"color": ring or "#111827", "fillColor": colour, "fillOpacity": 0 if ring else 1,
                 "weight": 2.5 if ring else 0.8}
        gj(m, g, name, style, fields, show=show, point={"radius": radius})

    def edge_layer(e, name, colour, fields, given, show=True):
        e = e[e["src"].isin(P.index) & e["dst"].isin(P.index)]
        if not len(e):
            return
        geom = arrows(P.loc[e["src"], ["x", "y"]].values, P.loc[e["dst"], ["x", "y"]].values)
        g = gpd.GeoDataFrame(e[fields].reset_index(drop=True), geometry=geom, crs=AREA_CRS)
        style = ({"color": colour, "weight": 1.5, "opacity": 0.75} if given else
                 {"color": colour, "weight": 3, "opacity": 0.95, "dashArray": "6 4"})
        gj(m, g, f"{'GIVEN' if given else 'BUILT'} edge · {name}", style, fields, show=show)

    m = folium.Map(location=[float(det_reach["lat"].median()), float(det_reach["lon"].median())], zoom_start=11,
                   tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=19).add_to(m)
    folium.TileLayer(tiles=LABELS, attr="Esri", name="Place names", overlay=True, show=False).add_to(m)

    # ---- background shapes (off by default)
    h12 = pd.concat([gpd.read_parquet(f, columns=["huc12", "geometry"]) for f in sorted((args.raw / "wbd").glob("*/WBDHU12.parquet"))])
    h12 = h12[h12["huc12"].isin(set(nodes["huc12"]["code"]))].to_crs(AREA_CRS)
    gj(m, gpd.GeoDataFrame(h12[["huc12"]], geometry=h12.boundary.simplify(30).values, crs=AREA_CRS),
       "shape · HUC12 lines", {"color": "#e5e7eb", "weight": 1, "opacity": 0.6}, ["huc12"], show=False)
    fl = pd.concat([gpd.read_parquet(args.raw / "nhdplus_hr" / h / "NHDFlowline.parquet", columns=["NHDPlusID", "geometry"])
                    for h in hu4s])
    fl["id"] = "reach:" + fl["NHDPlusID"].astype("int64").astype(str)
    fl = fl[fl["id"].isin(set(det_reach["id"]))].to_crs(AREA_CRS)
    fl["geometry"] = shapely.force_2d(fl.geometry.values)
    gj(m, gpd.GeoDataFrame(fl[["id"]], geometry=fl.geometry.simplify(5).values, crs=AREA_CRS),
       "shape · NHD stream lines (detail)", {"color": "#bae6fd", "weight": 1, "opacity": 0.5}, show=False)
    wb = pd.concat([gpd.read_parquet(args.raw / "nhdplus_hr" / h / "NHDWaterbody.parquet",
                                     columns=["Permanent_Identifier", "geometry"]) for h in hu4s])
    wb["id"] = "waterbody:" + wb["Permanent_Identifier"].astype(str)
    wb = wb[wb["id"].isin(set(det_wb["id"]))].to_crs(AREA_CRS)
    gj(m, gpd.GeoDataFrame(wb[["id"]], geometry=wb.geometry.simplify(5).values, crs=AREA_CRS),
       "shape · NHD lake outlines (detail)", {"color": "#67e8f9", "weight": 1, "fillOpacity": 0.15}, show=False)
    cf = args.raw / "ca_cafo" / "cal_ff_facilities.parquet"
    if cf.exists():
        foot = gpd.read_parquet(cf, columns=["facility_id", "geometry"])
        foot["id"] = "cafo:CA-CALFF-" + foot["facility_id"].astype(str)
        foot = foot[foot["id"].isin(set(nodes["cafo"]["id"]))].to_crs(AREA_CRS)
        foot["geometry"] = foot.geometry.make_valid().buffer(0)
        gj(m, foot[["id", "geometry"]], "shape · CAFO footprints (Cal-FF)",
           {"color": NODE["cafo"], "weight": 1, "fillOpacity": 0.2}, show=False)

    # ---- nodes
    for t in ("huc4", "huc8", "huc12"):
        node_layer(nodes[t], f"node · {t}", NODE[t], NODE_R[t], ["id", "name"] + (["tohuc"] if t == "huc12" else []),
                   show=t != "huc12")
    rf = ["id", "ftype", "stream_order", "hydroseq", "q_m3s", "huc12"]
    canal = det_reach["ftype"].isin(["CanalDitch", "Pipeline", "UndergroundConduit"])
    node_layer(det_reach[~canal], "node · reach: stream / river (detail)", NODE["reach"], NODE_R["reach"], rf)
    node_layer(det_reach[canal], "node · reach: canal / ditch / pipeline (detail)", NODE["canal"], NODE_R["canal"], rf)
    if len(det_j):
        node_layer(det_j, "node · junction (detail)", NODE["junction"], NODE_R["junction"],
                   ["id", "kind", "n_in", "n_out", "huc12"])
    node_layer(det_wb, "node · waterbody (detail)", NODE["waterbody"], NODE_R["waterbody"],
               ["id", "ftype", "area_m2", "on_network", "treatment_pond", "huc12"])
    node_layer(nodes["cafo"], "node · CAFO", NODE["cafo"], NODE_R["cafo"],
               [c for c in ("id", "animal_type", "status", "n_buildings", "huc12") if c in nodes["cafo"]])
    sf = ["id", "status", "facility_type", "receiving_water_echo", "flow_mgd", "linked_to_water", "huc12"]
    node_layer(sew_n, "node · sewage plant", NODE["sewage"], NODE_R["sewage"], sf)

    # ---- GIVEN edges
    fw = edges["flows_to"]
    net = ["reach", "junction"]
    rr = fw[fw["src_type"].isin(net) & fw["dst_type"].isin(net) & fw["src"].isin(det_ids)]
    edge_layer(rr, "flows_to reach → junction → reach (detail)", GIVEN["flows_to"],
               [c for c in ("src", "dst", "f_e", "f_method", "Q_w_m3s", "tau_e_s") if c in rr], True)
    pt = edges["passes_through"]
    edge_layer(pt[pt["src"].isin(det_ids)], "passes_through reach → lake (detail)", GIVEN["passes_through"],
               ["src", "dst"], True, show=False)
    dt = edges["drains_to"]
    edge_layer(dt[dt["src_type"] == "huc12"], "drains_to huc12 → huc12 (WBD tohuc)", GIVEN["huc_drains"], ["src", "dst"],
               True, show=False)
    ct = edges["contains"]
    edge_layer(ct[ct["src_type"].isin(["huc4", "huc8"])], "contains huc4 → huc8 → huc12 (codes)", GIVEN["huc_contains"],
               ["src", "dst"], True, show=False)

    # ---- BUILT edges
    d = edges["discharges_to"]
    edge_layer(d, "discharges_to sewage → reach / lake", BUILT["discharges_to"],
               ["src", "dst", "dst_type", "distance_m", "via", "outfalls"], False)
    lake = fw[(fw["src_type"] == "waterbody") | (fw["dst_type"] == "waterbody")]
    lake = lake[lake["src"].isin(det_ids) | lake["dst"].isin(det_ids)]
    edge_layer(lake[lake["dst_type"] == "waterbody"], "flows_to reach → lake (detail)", BUILT["lake_in"],
               ["src", "dst"], False, show=False)
    edge_layer(lake[lake["src_type"] == "waterbody"], "flows_to lake → reach / lake (detail)", BUILT["lake_out"],
               ["src", "dst"], False, show=False)
    rv = args.graph / "review" / "dropped_flows_to.parquet"
    if rv.exists():
        dr = pd.read_parquet(rv)
        edge_layer(dr[dr["src"].isin(det_ids) | dr["dst"].isin(det_ids)], "flows_to dropped: closed a loop (detail)",
                   BUILT["dropped"], ["src", "dst", "reason"], False, show=False)
    edge_layer(dt[(dt["src_type"] == "waterbody") & dt["dst"].isin(det_ids)], "drains_to pond → reach (detail)",
               BUILT["pond_drains"], ["src", "dst"], False, show=False)
    cd = dt[(dt["src_type"] == "cafo") & dt["dst"].isin(det_ids)]
    edge_layer(cd, "drains_to CAFO → reach (detail)", BUILT["cafo_drains"],
               ["src", "dst"] + (["weight"] if "weight" in cd else []), False, show=False)
    hc = ct[ct["src_type"] == "huc12"]
    edge_layer(hc[hc["dst_type"].isin(["cafo", "sewage"])], "contains huc12 → CAFO / sewage plant", BUILT["contains"],
               ["src", "dst", "dst_type"], False, show=False)
    edge_layer(hc[hc["dst"].isin(det_ids)], "contains huc12 → reach / lake (detail)", BUILT["contains"],
               ["src", "dst", "dst_type"], False, show=False)
    edge_layer(edges["outlet"], "outlet huc12 → reach", BUILT["outlet"], ["src", "dst"], False, show=False)

    # ---- BUILT checks (rings around nodes)
    node_layer(sew_n[~sew_n["linked_to_water"].astype(bool)], "check · plant not linked to water", BUILT["unlinked"],
               14, sf, ring=BUILT["unlinked"])
    border = h12.boundary.union_all()
    fac = pd.concat([nodes["cafo"][["id", "huc12"]], sew_n[["id", "huc12"]]])
    fp = gpd.GeoSeries(gpd.points_from_xy(P.loc[fac["id"], "x"], P.loc[fac["id"], "y"]), crs=AREA_CRS)
    fac["to_line_m"] = fp.distance(border).round(0).values
    near = fac[fac["to_line_m"] < args.near_line_m]
    node_layer(near, f"check · CAFO / plant < {args.near_line_m:g} m from a HUC12 line", BUILT["near_line"], 11,
               ["id", "huc12", "to_line_m"], show=False, ring=BUILT["near_line"])
    poly = h12.set_index("huc12").geometry
    fl = fl.set_index("id").join(det_reach.set_index("id")[["huc12"]])
    fl = fl[fl["huc12"].notna()]
    own = poly.reindex(fl["huc12"]).values
    share = shapely.length(shapely.intersection(fl.geometry.values, own)) / np.maximum(shapely.length(fl.geometry.values), 1e-9)
    cross = fl[share < 0.999].reset_index()
    cross["share_in_huc12"] = np.round(share[share < 0.999], 3)
    node_layer(cross, "check · reach crossing its HUC12 line (detail)", BUILT["crossing"], 6,
               ["id", "huc12", "share_in_huc12"], show=False, ring=BUILT["crossing"])

    b = gpd.GeoSeries(gpd.points_from_xy(det_reach["lon"], det_reach["lat"]), crs=4326).total_bounds
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    legend(m, detail)
    folium.LayerControl(collapsed=False).add_to(m)
    out = args.out or (args.graph / "graph_map.html")
    m.save(str(out))
    print(f"[map] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"[map] detail: {len(det_reach):,} reach nodes, {len(det_wb):,} waterbody nodes; reaches crossing their "
          f"HUC12 line: {len(cross):,}; facilities < {args.near_line_m:g} m from a HUC12 line: {len(near):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
