#!/usr/bin/env python3
"""Utah hydrology knowledge graph: rivers, lakes, diversions, wells, springs, aquifers and farm fields.

    python scripts/download_utah.py --out <raw>/utah                      # Utah state layers
    python scripts/download_nhdplus_hr.py --huc4 1602 ... --out <raw>/nhdplus_hr
    python scripts/build_utah_graph.py --raw <raw> --out graph_UT                       # all Utah HUC4s on disk
    python scripts/build_utah_graph.py --raw <raw> --huc4 1602 \
        --huc8 16020201 16020202 16020203 16020204 --out graph_UT_utahlake            # pilot area

Every node is a point; the river is a chain of points (junction, waterbody, diversion) and each
river edge is a stretch of an NHD flowline (a reach) between two of them.

Nodes (<out>/nodes/<type>.parquet; id = "<type>:<key>")
  huc4, huc8, huc12  WBD hydrologic units
  junction           where NHD flowlines meet (HY_Features nexus): source, confluence, split, join, end
  waterbody          NHD waterbody: lake/pond, reservoir, treatment pond, marsh, playa (kind)
  diversion          surface point of diversion (Utah water rights, TYPE = Surface), rows at one place merged
  well               point of diversion TYPE = Underground (merged by well ID WIN, else by place)
  spring             point of diversion TYPE = Spring (merged by place)
  water_right        Utah water right (WRNUM) with a kept point of diversion: type, priority date, cfs,
                     acre-ft, uses (point = centre of its place of use, else its first point of diversion)
  aquifer            UGS aquifer area
  field              WRLU polygon with land use Agricultural (crop, irrigation method, status, acres)

Edges (<out>/edges/<relation>.parquet; src, dst, src_type, dst_type, method + attributes)
  flows_to   junction|waterbody|diversion -> junction|waterbody|diversion: one NHD reach, or the part
             of it on each side of a diversion (given: NHDPlusFlow; built: lake and diversion placement)
  diverts_for diversion|well|spring -> water_right: the right's points of diversion (given)
  irrigates  water_right -> field: the field is >= --pou-min-share inside place-of-use polygons and the
             right's place of use covers >= --pou-min-right-share of it (built)
  pumps_from well -> aquifer; fed_by spring -> aquifer (built: point inside the aquifer area)
  overlies   field -> aquifer (built: share of the field over the aquifer >= --aquifer-min-share)
  drains_to  field|off-river waterbody -> junction at the end of the reach of its NHD catchment (built);
             huc12 -> huc12 (given: WBD tohuc)
  contains   huc4 -> huc8 -> huc12 (given: code); huc12 -> every node whose point is inside (built)

Also <out>/graph_report.md (counts, checks, rules), <out>/graph_meta.json, <out>/review/*.parquet.
Load into Neo4j with scripts/export_neo4j.py.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*geographic CRS.*")

from build_graph import (AREA_CRS, Report, _stats, _tbl, build_reaches, load_catchments, lonlat,  # noqa: E402
                         point_catchment, study_huc4s)
from build_source_graph import build_hucs, concat, edge_frame, in_huc12  # noqa: E402

WATERBODY_KIND = {390: "lake/pond", 436: "reservoir", 466: "marsh", 361: "playa"}
TREATMENT_FCODES = {43612, 43624}
KEEP_STATUS = {"A": "approved", "P": "perfected (certificated, claim, decree)"}   # POD SUMMARY_ST
SNAP_FTYPES = ("StreamRiver", "ArtificialPath", "CanalDitch", "Connector")


def key_xy(g):
    """Place key of points in EPSG:4326 (~1 m)."""
    return g.x.map("{:.5f}".format) + "_" + g.y.map("{:.5f}".format)


def nodes_frame(ids, pts_area, **attrs):
    x, y = lonlat(gpd.GeoSeries(pts_area, crs=AREA_CRS))
    d = pd.DataFrame({"id": list(ids), **{k: list(v) if not np.isscalar(v) else v for k, v in attrs.items()}})
    d["lon"], d["lat"] = x, y
    return d


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, a):
        p = self.p
        while p.get(a, a) != a:
            p[a] = p.get(p[a], p[a])
            a = p[a]
        return a

    def union(self, a, b, keep=None):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if keep is not None and rb == keep:
            ra, rb = rb, ra
        self.p[rb] = ra


# ----------------------------------------------------------------------------- river

def build_river(r, flows, study12, w, rep):
    """Junctions from NHD line ends; river edges junction -> junction (one per reach); lakes on the river
    become one node each (their inside flow paths are removed and the junctions on them merged)."""
    rep.section("River: junctions and reaches")
    rr = r.set_index("id")
    net = rr[rr["in_network"]]
    G = nx.Graph()
    G.add_edges_from(zip("d|" + flows["src"], "s|" + flows["dst"]))
    comp = {}
    for cc in nx.connected_components(G):
        outs = sorted(k[2:] for k in cc if k[0] == "s")
        jid = "junction:" + outs[0].split(":", 1)[1]
        comp.update(dict.fromkeys(cc, jid))
    nid = net.index.str.split(":", n=1).str[1]
    start_j = pd.Series([comp.get("s|" + i, "junction:start-" + n) for i, n in zip(net.index, nid)], net.index)
    end_j = pd.Series([comp.get("d|" + i, "junction:end-" + n) for i, n in zip(net.index, nid)], net.index)

    geom = net.geometry.values
    sp = shapely.get_point(shapely.get_geometry(geom, 0), 0)
    ep = shapely.get_point(shapely.get_geometry(geom, -1), -1)
    mem = pd.DataFrame({"jid": np.r_[start_j.values, end_j.values],
                        "reach": np.r_[net.index, net.index],
                        "side": ["out"] * len(net) + ["in"] * len(net),
                        "x": np.r_[shapely.get_x(sp), shapely.get_x(ep)],
                        "y": np.r_[shapely.get_y(sp), shapely.get_y(ep)]})
    j = mem.groupby("jid").agg(x=("x", "median"), y=("y", "median"),
                               n_in=("side", lambda s: int((s == "in").sum())),
                               n_out=("side", lambda s: int((s == "out").sum())))
    ends = j.index[j["n_out"] == 0]
    end_reach = mem[(mem["side"] == "in") & mem["jid"].isin(ends)].groupby("jid")["reach"].first()
    j["kind"] = np.select([j["n_in"] == 0, j["n_out"] == 0, (j["n_in"] > 1) & (j["n_out"] > 1),
                           j["n_in"] > 1, j["n_out"] > 1],
                          ["source", "end", "confluence and split", "confluence", "split"], "join")
    er = end_reach.reindex(j.index[j["kind"] == "end"])
    j.loc[er.index, "kind"] = np.where(er.map(rr["is_outlet"]).fillna(False).astype(bool), "outlet",
                                       np.where(er.map(rr["leaves_study_area"]).fillna(False).astype(bool),
                                                "leaves the HUC4s", "end"))

    # split share of each reach at its start junction (QAMA share among the reaches leaving it)
    q = net["q_m3s"].fillna(0).clip(lower=0)
    outs = pd.DataFrame({"jid": start_j.values, "q": q.values}, index=net.index)
    n_out = outs.groupby("jid")["q"].transform("size")
    tot = outs.groupby("jid")["q"].transform("sum")
    f_e = np.where(n_out == 1, 1.0, np.where(tot > 0, outs["q"] / tot.replace(0, np.nan), 1.0 / n_out))

    e = pd.DataFrame({"reach": net.index, "src": start_j.values, "dst": end_j.values,
                      "nhdplusid": net["NHDPlusID"].astype("int64").values, "ftype": net["ftype_name"].values,
                      "length_km": net["LengthKM"].values, "stream_order": net["StreamOrde"].values,
                      "q_m3s": net["q_m3s"].values, "f_e": np.round(f_e, 6), "huc12": net["huc12"].values,
                      "wb": net["WBArea_Permanent_Identifier"].values})
    e = e[e["huc12"].isin(study12)]
    rep.add(f"{len(e):,} reaches in the study HUC12s become river edges (junction -> junction); "
            f"{len(net) - len(e):,} reaches of the HUC4s are outside")

    # lakes on the river: drop the flow paths inside them, merge their junctions into the lake node
    wid = set(w["id"])
    e["wb"] = ("waterbody:" + e["wb"].astype(str)).where(e["wb"].notna())
    inside = e["wb"].isin(wid)
    dsu = DSU()
    for a, b, wb in e.loc[inside, ["src", "dst", "wb"]].itertuples(index=False):
        dsu.union(wb, a, keep=wb)
        dsu.union(wb, b, keep=wb)
    reach_end = dict(zip(e["reach"], e["dst"]))
    lake_reach = dict(zip(e.loc[inside, "reach"], e.loc[inside, "wb"]))
    on_river = set(e.loc[inside, "wb"])
    rep.add(f"{int(inside.sum()):,} flow paths inside {len(on_river):,} waterbodies removed; the junctions on them "
            "are merged into the waterbody node (a river entering or leaving the lake now ends or starts at it)")
    e = e[~inside].copy()
    e["src"] = e["src"].map(dsu.find)
    e["dst"] = e["dst"].map(dsu.find)
    loops = e["src"] == e["dst"]
    rep.add(f"{int(loops.sum()):,} reaches that leave and re-enter the same waterbody removed (self-loops)")
    e = e[~loops]
    jn = j.loc[j.index.isin(set(e["src"]) | set(e["dst"]))]
    rep.add(f"{len(jn):,} junctions:{_tbl(jn['kind'].value_counts().to_dict())}")
    return e, jn, dsu, reach_end, lake_reach, on_river


def place_diversions(e, div, r, lake_reach, snap_m, rep):
    """Put each surface diversion on the river: the nearest reach within snap_m is cut in two at the
    diversion (start -> diversion -> end). A diversion on a flow path inside a lake takes from the lake."""
    rep.section("Diversions on the river")
    lines = r[r["id"].isin(set(e["reach"]) | set(lake_reach)) & r["ftype_name"].isin(SNAP_FTYPES)][["id", "geometry"]]
    j = gpd.sjoin_nearest(div[["id", "geometry"]], lines, max_distance=snap_m, distance_col="dist_m")
    j = j[~j.index.duplicated()]
    div["snap_reach"] = j["id_right"].reindex(div.index)
    div["snap_m"] = j["dist_m"].reindex(div.index).round(1)
    snapped = div[div["snap_reach"].notna()]
    rep.add(f"{len(snapped):,} of {len(div):,} diversions are within {snap_m:g} m of an NHD flowline "
            f"(distance {_stats(snapped['snap_m'])} m); {len(div) - len(snapped):,} stay off the river "
            "(they can still supply fields)")
    tolake = snapped[snapped["snap_reach"].isin(lake_reach)]
    lake_edges = edge_frame(tolake["snap_reach"].map(lake_reach), tolake["id"], "waterbody", "diversion",
                            method="built:diversion on a flow path inside the waterbody",
                            reach=tolake["snap_reach"].values, length_km=0.0)
    on = snapped[~snapped["snap_reach"].isin(lake_reach)].copy()
    geom = r.set_index("id").geometry
    on["t"] = shapely.line_locate_point(geom.loc[on["snap_reach"]].values, on.geometry.values, normalized=True)
    on = on.sort_values(["snap_reach", "t"])
    ee = e.set_index("reach")
    pieces, cut = [], set()
    for reach, grp in on.groupby("snap_reach", sort=False):
        if reach not in ee.index:
            continue
        base = ee.loc[reach]
        pts = [base["src"]] + list(grp["id"]) + [base["dst"]]
        ts = [0.0] + list(grp["t"]) + [1.0]
        for k in range(len(pts) - 1):
            p = base.to_dict()
            p.update(reach=reach, src=pts[k], dst=pts[k + 1], length_km=base["length_km"] * (ts[k + 1] - ts[k]),
                     f_e=base["f_e"] if k == 0 else np.nan, piece=f"{k + 1}/{len(pts) - 1}")
            pieces.append(p)
        cut.add(reach)
    rep.add(f"{len(cut):,} reaches cut at {int(on['snap_reach'].isin(cut).sum()):,} diversions; "
            f"{len(tolake):,} diversions take from a waterbody")
    e = pd.concat([e[~e["reach"].isin(cut)], pd.DataFrame(pieces)], ignore_index=True)
    return e, lake_edges, div


# ----------------------------------------------------------------------------- water rights

def clean_pod(pod, rep):
    rep.section("Points of diversion (water rights)")
    rep.add(f"{len(pod):,} rows (one per water right and point):{_tbl(pod['TYPE'].value_counts().to_dict())}")
    keep = pod["SUMMARY_ST"].isin(KEEP_STATUS)
    rep.add(f"kept {int(keep.sum()):,} rows whose right is approved (A) or perfected (P: certificated, water user "
            f"claim, decree); left out:{_tbl(pod.loc[~keep, 'STATUS'].replace('', '(blank)').value_counts().head(8).to_dict())}")
    pod = pod[keep].copy()
    mon = pod["SOURCE"].fillna("").str.startswith("Non-Production")
    rep.add(f"{int(mon.sum()):,} monitoring / non-production wells left out")
    pod = pod[~mon]
    pod["place"] = key_xy(pod.geometry)
    return pod


def merge_points(pod, kind, rep):
    """One node per place (per WIN for wells) with all its water rights."""
    p = pod.copy()
    if kind == "well":
        p["key"] = np.where(p["WIN"].fillna(0) > 0, p["WIN"].fillna(0).astype("int64").astype(str), "loc-" + p["place"])
    else:
        p["key"] = p["place"]
    p["id"] = f"{kind}:" + p["key"]
    u = p.drop_duplicates(["id", "WRNUM"])
    g = u.groupby("id")
    out = pd.DataFrame({
        "water_rights": g["WRNUM"].agg(lambda s: sorted(set(s))),
        "n_rights": g["WRNUM"].nunique(),
        "cfs": g["CFS"].sum().round(4),
        "acft": g["ACFT"].sum().round(3),
        "uses": g["USES"].agg(lambda s: "".join(sorted(set("".join(s.fillna("")))))),
        "source_name": g["SOURCE"].agg(lambda s: "; ".join(list(dict.fromkeys(s.fillna("")))[:3])),
        "network_node": g["NodeId"].max(),
    })
    if kind == "well":
        out["win"] = g["WIN"].max()
    geom = p.drop_duplicates("id").set_index("id").geometry
    out = gpd.GeoDataFrame(out, geometry=geom.reindex(out.index).values, crs=4326).reset_index(names="id")
    rep.add(f"{kind}: {len(p):,} rows -> {len(out):,} nodes")
    return out, p[["id", "WRNUM"]].drop_duplicates()


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="folder with wbd/, nhdplus_hr/, utah/")
    ap.add_argument("--huc4", nargs="+", default=[], help="HUC4s (default: all HUC4s listing UT on disk)")
    ap.add_argument("--huc8", nargs="+", default=[], help="keep only these HUC8s (pilot area)")
    ap.add_argument("--snap-m", type=float, default=100.0, help="diversion -> NHD flowline snap distance")
    ap.add_argument("--pou-min-share", type=float, default=0.5,
                    help="share of a field inside place-of-use polygons (all rights together)")
    ap.add_argument("--pou-min-right-share", type=float, default=0.1,
                    help="share of such a field covered by one water right's place of use, for an irrigates edge")
    ap.add_argument("--aquifer-min-share", type=float, default=0.5, help="share of a field over an aquifer")
    ap.add_argument("--list-huc4", action="store_true", help="print the HUC4s whose HUC8s list UT in WBD and exit")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.list_huc4:
        h8 = pd.concat([pd.read_parquet(f, columns=["huc8", "states"]) for f in sorted((args.raw / "wbd").glob("*/WBDHU8.parquet"))])
        print(" ".join(sorted({h[:4] for h in h8.loc[h8["states"].fillna("").str.contains("UT"), "huc8"]})))
        return 0
    if args.out is None:
        ap.error("--out is required")
    t0 = time.time()
    rep = Report()
    out = args.out
    for d in ("nodes", "edges", "review"):
        (out / d).mkdir(parents=True, exist_ok=True)
    ut = args.raw / "utah"

    hu4s = study_huc4s(args.raw, "UT", args.huc4, rep)
    huc_nodes, huc_contains, huc_drains, h12 = build_hucs(args.raw, hu4s, rep)
    h12_all = h12
    st = huc_nodes["huc12"]["states"].fillna("").str.contains("UT")
    if args.huc8:
        st &= huc_nodes["huc12"]["code"].str[:8].isin(args.huc8)
    study12 = set(huc_nodes["huc12"].loc[st, "code"])
    h12 = h12[h12["huc12"].isin(study12)]
    huc_nodes["huc12"] = huc_nodes["huc12"][huc_nodes["huc12"]["code"].isin(study12)]
    huc_nodes["huc8"] = huc_nodes["huc8"][huc_nodes["huc8"]["code"].isin({c[:8] for c in study12})]
    huc_nodes["huc4"] = huc_nodes["huc4"][huc_nodes["huc4"]["code"].isin({c[:4] for c in study12})]
    hid = set().union(*(set(v["id"]) for v in huc_nodes.values()))
    huc_contains = huc_contains[huc_contains["src"].isin(hid) & huc_contains["dst"].isin(hid)]
    huc_drains = huc_drains[huc_drains["src"].isin(hid) & huc_drains["dst"].isin(hid)]
    rep.add(f"study area: {len(study12):,} HUC12s in Utah" + (f" (HUC8s {', '.join(args.huc8)})" if args.huc8 else ""))
    area = h12.dissolve().geometry.iloc[0]

    # ---- reaches and waterbodies
    r, flows = build_reaches(args.raw, hu4s, rep)
    r = gpd.GeoDataFrame(r, geometry="geometry", crs=r.crs).to_crs(AREA_CRS)
    r["geometry"] = shapely.force_2d(r.geometry.values)
    r["id"] = "reach:" + r["NHDPlusID"].astype("int64").astype(str)
    r["huc12"] = in_huc12(r.geometry.interpolate(0.5, normalized=True), h12_all)

    rep.section("Waterbodies")
    wb = gpd.read_parquet(args.raw / "nhdplus_hr" / hu4s[0] / "NHDWaterbody.parquet") if len(hu4s) == 1 else \
        pd.concat([gpd.read_parquet(args.raw / "nhdplus_hr" / h / "NHDWaterbody.parquet") for h in hu4s])
    wb = wb.drop_duplicates("Permanent_Identifier")
    w = wb[wb["FType"].isin(WATERBODY_KIND)].to_crs(AREA_CRS).reset_index(drop=True)
    w["geometry"] = shapely.force_2d(w.geometry.values)
    w["id"] = "waterbody:" + w["Permanent_Identifier"].astype(str)
    w["kind"] = np.where(w["FCode"].isin(TREATMENT_FCODES), "treatment pond", w["FType"].map(WATERBODY_KIND))
    w["pt"] = w.geometry.representative_point()
    w["huc12"] = in_huc12(gpd.GeoSeries(w["pt"], crs=AREA_CRS), h12)
    w = w[w["huc12"].notna()].reset_index(drop=True)
    rep.add(f"{len(w):,} waterbodies in the study area:{_tbl(w['kind'].value_counts().to_dict())}")
    rep.add(f"left out (ice, estuary, other):{_tbl(wb.loc[~wb['FType'].isin(WATERBODY_KIND), 'FType'].value_counts().to_dict())}")

    river, junc, dsu, reach_end, lake_reach, on_river = build_river(r, flows, study12, w, rep)
    w["on_river"] = w["id"].isin(on_river)

    # ---- water rights: diversions, wells, springs
    pod = gpd.read_parquet(ut / "points_of_diversion.parquet")
    pod = clean_pod(pod, rep)
    pod = pod[pod.to_crs(AREA_CRS).within(area).values]
    rep.add(f"{len(pod):,} kept rows inside the study area")
    div, div_wr = merge_points(pod[pod["TYPE"] == "Surface"], "diversion", rep)
    well, well_wr = merge_points(pod[pod["TYPE"] == "Underground"], "well", rep)
    spring, spring_wr = merge_points(pod[pod["TYPE"] == "Spring"], "spring", rep)
    rep.add(f"other types left out:{_tbl(pod.loc[~pod['TYPE'].isin(['Surface', 'Underground', 'Spring']), 'TYPE'].value_counts().to_dict())}")
    div = div.to_crs(AREA_CRS)
    river, div_lake, div = place_diversions(river, div, r, lake_reach, args.snap_m, rep)

    # ---- aquifers
    rep.section("Aquifers")
    aq = gpd.read_parquet(ut / "aquifers.parquet").to_crs(AREA_CRS)
    aq["geometry"] = aq.geometry.make_valid()
    aq = aq[aq.intersects(area)].reset_index(drop=True)
    name = aq["ValleyName"].fillna("").str.strip()
    aq["name"] = np.where(name != "", name, "unnamed " + aq["OBJECTID"].astype(str))
    aq["id"] = "aquifer:" + aq["name"].str.lower().map(lambda s: re.sub(r"[^a-z0-9]+", "-", s).strip("-"))
    aq = aq.drop_duplicates("id")
    rep.add(f"{len(aq):,} aquifer areas touch the study area: {', '.join(aq['name'])}")

    # ---- fields
    rep.section("Fields (WRLU)")
    f = gpd.read_parquet(ut / "wrlu.parquet")
    rep.add(f"WRLU polygons on disk: {len(f):,}; land use:{_tbl(f['Landuse'].value_counts().to_dict())}")
    f = f[f["Landuse"] == "Agricultural"].to_crs(AREA_CRS)
    f["geometry"] = f.geometry.make_valid()
    f["pt"] = f.geometry.representative_point()
    f["huc12"] = in_huc12(gpd.GeoSeries(f["pt"], crs=AREA_CRS), h12)
    f = f[f["huc12"].notna()].reset_index(drop=True)
    f["id"] = "field:" + f["SURV_YEAR"].astype(str) + "-" + f["OBJECTID"].astype(str)
    rep.add(f"{len(f):,} agricultural fields in the study area:{_tbl(f['LU_Group'].value_counts().to_dict())}")

    # ---- water rights: place of use -> field
    rep.section("Water rights: source -> water right -> field")
    pou = gpd.read_parquet(ut / "place_of_use.parquet").to_crs(AREA_CRS)
    pou["geometry"] = pou.geometry.make_valid()
    pou = pou[pou.intersects(area)].reset_index(drop=True)
    empty = pou["WRNUMS"].fillna("").str.strip() == ""
    rep.add(f"{int(empty.sum()):,} of {len(pou):,} place-of-use polygons have no water right number "
            f"({pou.loc[empty, 'SOURCE'].fillna('').replace('', '(blank)').value_counts().to_dict()}); "
            "they count toward the field's place-of-use share but cannot link a source")
    jj = gpd.sjoin(f[["id", "geometry"]], pou[["WRNUMS", "geometry"]], predicate="intersects")
    a = f.geometry.loc[jj.index].values
    b = pou.geometry.loc[jj["index_right"]].values
    jj["share"] = shapely.area(shapely.intersection(a, b)) / shapely.area(a)
    total = jj.groupby("id")["share"].sum().clip(upper=1)          # field share inside any place of use
    jj = jj[jj["id"].map(total) >= args.pou_min_share]
    fr = jj.assign(WRNUM=jj["WRNUMS"].fillna("").str.split(",")).explode("WRNUM")
    fr["WRNUM"] = fr["WRNUM"].str.strip()
    fr = fr[fr["WRNUM"] != ""].groupby(["id", "WRNUM"])["share"].sum().clip(upper=1).reset_index()
    fr = fr[fr["share"] >= args.pou_min_right_share]
    rep.add(f"{len(pou):,} place-of-use polygons; {int((total >= args.pou_min_share).sum()):,} fields are at least "
            f"{args.pou_min_share:.0%} inside place-of-use polygons; each water right covering at least "
            f"{args.pou_min_right_share:.0%} of such a field links its sources to it "
            f"({fr['id'].nunique():,} fields, {fr['WRNUM'].nunique():,} water rights)")
    src_wr = pd.concat([div_wr.assign(t="diversion"), well_wr.assign(t="well"), spring_wr.assign(t="spring")])
    no_src = fr.loc[~fr["WRNUM"].isin(src_wr["WRNUM"]), "WRNUM"].nunique()
    rep.add(f"{no_src:,} of those water rights have no kept point of diversion in the study area "
            "(source outside it, or the right is not approved/perfected): no edge")

    # water right nodes: every right with a kept point of diversion in the study area
    rights = pod[pod["WRNUM"].isin(src_wr["WRNUM"])].sort_values("OBJECTID")
    g = rights.groupby("WRNUM")
    wr = pd.DataFrame({"type_of_right": g["TYPE_OF_RIGHT"].first(), "status": g["STATUS"].first(),
                       "priority": g["PRIORITY"].first(), "uses": g["USES"].first(),
                       "cfs": g["CFS"].max(), "acft": g["ACFT"].max(),
                       "n_points": g["place"].nunique()})
    # node point: the area-weighted centre of the right's place of use (where the water is used);
    # a right with no mapped place of use sits at its first point of diversion
    pe = pou.assign(WRNUM=pou["WRNUMS"].fillna("").str.split(",")).explode("WRNUM")
    pe["WRNUM"] = pe["WRNUM"].str.strip()
    pe = pe[pe["WRNUM"].isin(wr.index)]
    c = pe.geometry.centroid
    pe = pe.assign(ax=c.x * pe.area, ay=c.y * pe.area, a=pe.area).groupby("WRNUM")[["ax", "ay", "a"]].sum()
    pou_pt = pd.Series(gpd.points_from_xy(pe["ax"] / pe["a"], pe["ay"] / pe["a"]), index=pe.index)
    first = rights.drop_duplicates("WRNUM").set_index("WRNUM").geometry.to_crs(AREA_CRS)
    pt = pou_pt.reindex(wr.index).where(lambda x: x.notna(), first.reindex(wr.index))
    wr["point"] = np.where(wr.index.isin(pou_pt.index), "place of use", "first point of diversion")
    wr = gpd.GeoDataFrame(wr, geometry=list(pt.values), crs=AREA_CRS).reset_index(names="wrnum")
    wr["id"] = "water_right:" + wr["wrnum"]
    rep.add(f"{len(wr):,} water rights with a kept point of diversion in the study area; points of diversion per "
            f"right: {_stats(wr['n_points'])}; node point:{_tbl(wr['point'].value_counts().to_dict())}")
    sw = src_wr.drop_duplicates(["id", "WRNUM"])
    diverts = edge_frame(sw["id"], "water_right:" + sw["WRNUM"], sw["t"].values, "water_right",
                         method="given:points of diversion (water right number)")
    irr = fr[fr["WRNUM"].isin(set(wr["wrnum"]))]
    irrigates = edge_frame("water_right:" + irr["WRNUM"], irr["id"], "water_right", "field",
                           method="built:place of use of the right covers the field",
                           overlap_share=irr["share"].round(3))
    rep.add(f"diverts_for (source -> water right): {len(diverts):,} edges"
            f"{_tbl(diverts['src_type'].value_counts().to_dict())}")
    rep.add(f"irrigates (water right -> field): {len(irrigates):,} edges; fields per right: "
            f"{_stats(irrigates.groupby('src').size())}; rights per field: {_stats(irrigates.groupby('dst').size())}")
    # summary: which sources reach each field through its rights
    kind_of = sw.groupby("WRNUM")["t"].agg(set)
    fk = irr.assign(k=irr["WRNUM"].map(kind_of)).groupby("id")["k"].agg(lambda x: set().union(*x))
    got = f["id"].isin(fk.index)
    by = pd.crosstab(f["LU_Group"], got)
    rep.add("fields with at least one water right, by status:" + "".join(
        f"\n  - {k}: {int(by.loc[k, True]) if True in by.columns else 0:,} of {int(by.loc[k].sum()):,}" for k in by.index))
    rep.add(f"source mix per field:{_tbl(fk.map(lambda x: ' + '.join(sorted(x))).value_counts().to_dict())}")

    # ---- groundwater links
    rep.section("Groundwater links")
    well = well.to_crs(AREA_CRS)
    spring = spring.to_crs(AREA_CRS)

    def within_aq(pts, kind, rel):
        j2 = gpd.sjoin(pts[["id", "geometry"]], aq[["id", "geometry"]], predicate="within")
        e2 = edge_frame(j2["id_left"], j2["id_right"], kind, "aquifer", method="built:point inside the aquifer area")
        rep.add(f"{rel}: {len(e2):,} edges ({j2['id_left'].nunique():,} of {len(pts):,} {kind}s inside an aquifer area)")
        return e2
    pumps = within_aq(well, "well", "pumps_from")
    fed = within_aq(spring, "spring", "fed_by")
    j3 = gpd.sjoin(f[["id", "geometry"]], aq[["id", "geometry"]], predicate="intersects")
    a = f.geometry.loc[j3.index].values
    b = aq.set_index("id").geometry.loc[j3["id_right"]].values
    j3["share"] = shapely.area(shapely.intersection(a, b)) / shapely.area(a)
    j3 = j3[j3["share"] >= args.aquifer_min_share]
    overlies = edge_frame(j3["id_left"], j3["id_right"], "field", "aquifer", method="built:field over the aquifer area",
                          overlap_share=j3["share"].round(3))
    rep.add(f"overlies: {len(overlies):,} edges; {j3['id_left'].nunique():,} of {len(f):,} fields are at least "
            f"{args.aquifer_min_share:.0%} over an aquifer area")

    # ---- drains_to (catchment -> reach -> junction at its end)
    rep.section("drains_to: fields and off-river waterbodies")
    catch = load_catchments(args.raw, hu4s, set(r["NHDPlusID"]), rep)

    def to_junction(ids, pts, kind):
        g = gpd.GeoDataFrame({"id": list(ids)}, geometry=list(pts), crs=AREA_CRS)
        c = point_catchment(g, catch)
        reach = "reach:" + c.dropna().astype("int64").astype(str)
        node = reach.map(lambda x: dsu.find(reach_end[x]) if x in reach_end else lake_reach.get(x))
        ok = node.notna()
        cat_has_reach = c.isin(set(r["NHDPlusID"]))
        rep.add(f"{kind}: {int(ok.sum()):,} of {len(g):,} drain to the end of their catchment's reach; no edge for "
                f"{int((~cat_has_reach).sum()):,} in a catchment with no flowline (NHDPlus sink: no surface outlet) "
                f"and {int((cat_has_reach & ~ok).sum()):,} whose reach is outside the study area")
        return edge_frame(g.loc[node[ok].index, "id"], node[ok].values, kind,
                          np.where(node[ok].str.startswith("waterbody:"), "waterbody", "junction"),
                          method="built:end of the reach of its NHD catchment")
    fdr = to_junction(f["id"], f["pt"], "field")
    off = w[~w["on_river"]]
    wdr = to_junction(off["id"], off["pt"], "waterbody")
    wdr = wdr[wdr["src"] != wdr["dst"]]

    # ---- river edges, checks
    rep.section("River edges and checks")
    river = river.copy()
    node_type = lambda s: np.select([s.str.startswith("waterbody:"), s.str.startswith("diversion:")],  # noqa: E731
                                    ["waterbody", "diversion"], "junction")
    river["src_type"], river["dst_type"] = node_type(river["src"]), node_type(river["dst"])
    river["method"] = np.where(river.get("piece").notna() if "piece" in river else False,
                               "given:NHDPlusFlow; built:cut at a diversion", "given:NHDPlusFlow")
    river.loc[river["src_type"].eq("waterbody") | river["dst_type"].eq("waterbody"), "method"] = \
        "given:NHDPlusFlow; built:lake merged into one node"
    flows_to = concat([river.drop(columns=["wb", "huc12"]), div_lake])
    G = nx.DiGraph()
    G.add_edges_from(zip(flows_to["src"], flows_to["dst"]))
    cyc = [c for c in nx.strongly_connected_components(G) if len(c) > 1]
    bad = set().union(*cyc) if cyc else set()
    loop = flows_to["src"].isin(bad) & flows_to["dst"].isin(bad) & \
        (flows_to["src_type"].eq("waterbody") | flows_to["dst_type"].eq("waterbody"))
    if loop.any():
        flows_to[loop].to_parquet(out / "review" / "dropped_flows_to.parquet", index=False)
        flows_to = flows_to[~loop]
    rep.add(f"{int(loop.sum()):,} edges at a waterbody dropped: they closed a loop (review/dropped_flows_to.parquet)")
    G = nx.DiGraph()
    G.add_edges_from(zip(flows_to["src"], flows_to["dst"]))
    dag = nx.is_directed_acyclic_graph(G)
    rep.add(f"flows_to: {len(flows_to):,} edges{_tbl(flows_to.groupby(['src_type', 'dst_type']).size().rename(lambda x: x).to_dict())}")
    rep.add(f"flows_to has no loop: {dag}")
    if not dag:
        rep.add(f"loops left: {sum(1 for c in nx.strongly_connected_components(G) if len(c) > 1)}")

    # ---- nodes
    nodes = dict(huc_nodes)
    jx = junc.copy()
    nodes["junction"] = nodes_frame(jx.index, gpd.points_from_xy(jx["x"], jx["y"]), kind=jx["kind"].values,
                                    n_in=jx["n_in"].values, n_out=jx["n_out"].values)
    nodes["waterbody"] = nodes_frame(w["id"], w["pt"], kind=w["kind"].values, ftype=w["FType"].values,
                                     fcode=w["FCode"].values, area_km2=(w.area / 1e6).round(4).values,
                                     on_river=w["on_river"].values)
    for kind, g in (("diversion", div), ("well", well), ("spring", spring)):
        cols = [c for c in g.columns if c not in ("id", "geometry")]
        nodes[kind] = nodes_frame(g["id"], g.geometry.values, **{c: g[c].values for c in cols})
    nodes["diversion"]["on_river"] = nodes["diversion"]["snap_reach"].notna()
    nodes["water_right"] = nodes_frame(wr["id"], wr.geometry.values, wrnum=wr["wrnum"].values,
                                       type_of_right=wr["type_of_right"].values, status=wr["status"].values,
                                       priority=wr["priority"].values, uses=wr["uses"].values, cfs=wr["cfs"].values,
                                       acft=wr["acft"].values, n_points=wr["n_points"].values,
                                       point=wr["point"].values)
    nodes["aquifer"] = nodes_frame(aq["id"], aq.geometry.representative_point().values, name=aq["name"].values,
                                   aquifer_type=aq["AquiferType"].values,
                                   area_km2=(aq.area / 1e6).round(2).values)
    nodes["field"] = nodes_frame(f["id"], f["pt"], crop=f["Description"].values, crop_group=f["CropGroup"].values,
                                 irrigation_method=f["IRR_Method"].values, status=f["LU_Group"].values,
                                 acres=f["Acres"].round(3).values, basin=f["Basin"].values, subarea=f["SubArea"].values,
                                 county=f["County"].values, year=f["SURV_YEAR"].values,
                                 wrlu_objectid=f["OBJECTID"].values)
    for t in ("junction", "waterbody", "diversion", "well", "spring", "water_right", "aquifer", "field"):
        pts = gpd.GeoSeries(gpd.points_from_xy(nodes[t]["lon"], nodes[t]["lat"]), crs=4326).to_crs(AREA_CRS)
        nodes[t]["huc12"] = in_huc12(pts, h12)

    # ---- contains
    rep.section("contains")
    cont = [huc_contains.assign(method="given:HUC code")]
    for t in ("junction", "waterbody", "diversion", "well", "spring", "water_right", "aquifer", "field"):
        n = nodes[t][nodes[t]["huc12"].notna()]
        cont.append(edge_frame("huc12:" + n["huc12"], n["id"], "huc12", t, method="built:node point inside the HUC12"))
        rep.add(f"huc12 contains {t}: {len(n):,} of {len(nodes[t]):,}")
    contains = concat(cont)

    # ---- write
    rep.section("Output")
    edges = {"flows_to": flows_to, "diverts_for": diverts, "irrigates": irrigates, "pumps_from": pumps, "fed_by": fed, "overlies": overlies,
             "drains_to": concat([fdr, wdr, huc_drains.assign(method="given:WBD tohuc")]), "contains": contains}
    ids = set().union(*(set(v["id"]) for v in nodes.values()))
    for k, e in edges.items():
        miss = ~(e["src"].isin(ids) & e["dst"].isin(ids))
        if miss.any():
            rep.add(f"{k}: {int(miss.sum()):,} edges dropped, end node not in the graph (outside the study area)")
            edges[k] = e[~miss]
    for t, df in nodes.items():
        df.to_parquet(out / "nodes" / f"{t}.parquet", index=False)
    for k, e in edges.items():
        e.to_parquet(out / "edges" / f"{k}.parquet", index=False)
    rep.add("nodes:" + _tbl({t: len(v) for t, v in nodes.items()}))
    rep.add("edges:" + _tbl({k: len(v) for k, v in edges.items()}))
    rep.add(f"total time {time.time() - t0:.0f} s")
    rep.write(out / "graph_report.md", [f"# Utah hydrology graph: {out.name}", "",
                                        f"HUC4s {', '.join(hu4s)}" + (f"; HUC8s {', '.join(args.huc8)}" if args.huc8 else ""),
                                        ""])
    (out / "graph_meta.json").write_text(json.dumps(
        {"huc4": hu4s, "huc8": args.huc8, "snap_m": args.snap_m, "pou_min_share": args.pou_min_share,
         "aquifer_min_share": args.aquifer_min_share, "pou_min_right_share": args.pou_min_right_share, "nodes": {t: len(v) for t, v in nodes.items()},
         "edges": {k: len(v) for k, v in edges.items()}}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
