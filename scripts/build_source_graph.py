#!/usr/bin/env python3
"""Knowledge graph of pollution sources and the water they reach, for one state (made for CA).

    python scripts/build_source_graph.py --raw /scratch/.../raw --state CA --out graph_CA
    python scripts/build_source_graph.py --raw /scratch/.../raw --state CA --huc4 1804 --year 2024 \
        --cafo-drains-to --out graph_CA_1804

Nodes (one table each in <out>/nodes/<type>.parquet; column `id` = "<type>:<key>")
  huc4, huc8, huc12   WBD hydrologic units (administration / area)
  reach               NHDPlus HR flowline: stream, river, canal, connector, artificial path, pipeline
                      (point = midpoint of the line)
  junction            where reaches meet (HY_Features nexus): confluence, split, join, or the end of
                      the network (outlet / leaves the study area); point = the shared line end
  waterbody           NHD waterbody: lake/pond, reservoir, estuary (+ swamp/marsh with --include-swamps)
  cafo                Cal-FF animal facility (state CAFO list) present in --year
  sewage              sewage treatment plant (NPDES) present in --year (raw/sources/<ST>)

Edges (one table each in <out>/edges/<type>.parquet; columns src, dst, src_type, dst_type + attributes)
  discharges_to   sewage -> reach | waterbody: nearest water within --snap-m of each outfall
                  (ECHO outfall coordinates; the plant's own point when it has none)
  flows_to        reach -> junction -> reach (NHDPlusFlow; split share f_e and Q on junction -> reach,
                  travel time on reach -> junction);
                  reach -> waterbody (enters it), waterbody -> reach (leaves it), waterbody -> waterbody
  passes_through  reach -> waterbody: the flow path (artificial path) inside the waterbody
  drains_to       waterbody -> reach: a waterbody off the network drains to the reach of its catchment;
                  huc12 -> huc12: WBD "tohuc" (the next HUC12 downstream);
                  cafo -> reach (only with --cafo-drains-to): footprint share in each reach's catchment
  contains        huc4 -> huc8 -> huc12 (code prefix); huc12 -> reach | waterbody | cafo | sewage | junction
                  (the HUC12 that holds the reach midpoint / waterbody interior point / facility point)
  outlet          huc12 -> reach: the reach where the HUC12's water leaves it (lowest HydroSeq inside)

Also writes <out>/graph_report.md (counts, checks, assumptions), <out>/graph_meta.json and
<out>/review/dropped_flows_to.parquet (lake edges left out). Map: scripts/map_source_graph.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*geographic CRS.*")

from build_graph import (AREA_CRS, Report, _stats, _tbl, build_reaches, load_catchments, lonlat,  # noqa: E402
                         overlap_weights, point_catchment, read_many_geo, study_huc4s)
from map_discharges import _dms  # noqa: E402

WATERBODY_FTYPES = {390: "LakePond", 436: "Reservoir", 493: "Estuary"}
SWAMP_FTYPE = {466: "SwampMarsh"}
TREATMENT_FCODES = {43612, 43624}             # NHD sewage-treatment / treatment ponds
SNAP_FTYPES = ("StreamRiver", "ArtificialPath", "CanalDitch", "Connector")
SEWAGE = "Sewage treatment plant"


def edge_frame(src, dst, src_type, dst_type, **attrs):
    d = pd.DataFrame({"src": list(src), "dst": list(dst)})
    d["src_type"], d["dst_type"] = src_type, dst_type
    for k, v in attrs.items():
        d[k] = list(v) if not np.isscalar(v) else v
    return d


def concat(frames):
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["src", "dst", "src_type", "dst_type"])


# ----------------------------------------------------------------------------- HUCs

def build_hucs(raw, hu4s, rep):
    rep.section("HUC areas (huc4, huc8, huc12)")
    tabs = {}
    for lvl in (4, 8, 12):
        g = read_many_geo(sorted((raw / "wbd").glob(f"*/WBDHU{lvl}.parquet")))
        key = f"huc{lvl}"
        if g is None and lvl == 4:                       # HU4 layer not downloaded: dissolve the HU8s
            g8 = read_many_geo(sorted((raw / "wbd").glob("*/WBDHU8.parquet")), columns=["huc8", "geometry"])
            g8 = g8[g8["huc8"].str[:4].isin(hu4s)].assign(huc4=lambda d: d["huc8"].str[:4])
            g = g8.dissolve("huc4").reset_index()[["huc4", "geometry"]]
            rep.add("WBDHU4 not on disk: huc4 areas made by joining their HUC8s (no names)")
        if g is None:
            raise SystemExit(f"WBDHU{lvl}.parquet not found under {raw / 'wbd'}")
        g = g[g[key].str[:4].isin(hu4s)].drop_duplicates(key).reset_index(drop=True)
        tabs[lvl] = g
    nodes, edges = {}, []
    for lvl, g in tabs.items():
        key = f"huc{lvl}"
        x, y = lonlat(g.geometry.representative_point())
        n = pd.DataFrame({"id": f"{key}:" + g[key], "code": g[key], "name": g.get("name"),
                          "area_km2": (g.to_crs(AREA_CRS).area / 1e6).round(3).values,
                          "states": g.get("states"), "lon": x, "lat": y})
        if lvl == 12:
            n["tohuc"] = g["tohuc"].values
            n["hutype"] = g.get("hutype")
        nodes[key] = n
        rep.add(f"{key}: {len(n):,}")
    for a, b in ((4, 8), (8, 12)):
        child = tabs[b][f"huc{b}"]
        parent = child.str[:a]
        ok = parent.isin(set(tabs[a][f"huc{a}"]))
        edges.append(edge_frame(f"huc{a}:" + parent[ok], f"huc{b}:" + child[ok], f"huc{a}", f"huc{b}"))
    # huc12 -> huc12 (WBD tohuc)
    h12 = tabs[12]
    codes = set(h12["huc12"])
    to = h12["tohuc"].astype(str)
    inside = to.isin(codes)
    drains = edge_frame("huc12:" + h12.loc[inside, "huc12"], "huc12:" + to[inside], "huc12", "huc12")
    special = to[~inside].value_counts()
    rep.add(f"huc12 drains_to huc12 (WBD tohuc): {len(drains):,} edges; HUC12s whose tohuc is not a HUC12 of the "
            f"study area:{_tbl(special.head(8).to_dict())}")
    poly = h12[["huc12", "geometry"]].to_crs(AREA_CRS)
    return nodes, concat(edges), drains, poly


def in_huc12(points, poly):
    """HUC12 code of each point (GeoSeries in AREA_CRS); NaN outside."""
    pts = gpd.GeoDataFrame(geometry=points.values, crs=AREA_CRS)
    j = gpd.sjoin(pts, poly, predicate="within", how="left")
    j = j[~j.index.duplicated()]
    return j["huc12"].reindex(pts.index).values


# ----------------------------------------------------------------------------- water

def build_water(raw, hu4s, include_swamps, rep):
    r, flows = build_reaches(raw, hu4s, rep)
    r = gpd.GeoDataFrame(r, geometry="geometry", crs=r.crs).to_crs(AREA_CRS)
    r["id"] = "reach:" + r["NHDPlusID"].astype("int64").astype(str)
    mid = r.geometry.interpolate(0.5, normalized=True)
    flows["src_type"], flows["dst_type"] = "reach", "reach"

    rep.section("Waterbodies")
    root = raw / "nhdplus_hr"
    wb = read_many_geo([root / h / "NHDWaterbody.parquet" for h in hu4s]).drop_duplicates("Permanent_Identifier")
    keep = {**WATERBODY_FTYPES, **(SWAMP_FTYPE if include_swamps else {})}
    w = wb[wb["FType"].isin(keep)].to_crs(AREA_CRS).reset_index(drop=True)
    w["id"] = "waterbody:" + w["Permanent_Identifier"].astype(str)
    rep.add(f"{len(w):,} waterbodies:{_tbl(w['FType'].map(keep).value_counts().to_dict())}")
    rep.add(f"of {len(wb):,} NHD waterbodies; left out:{_tbl(wb.loc[~wb['FType'].isin(keep), 'FType'].value_counts().to_dict())}"
            + ("" if include_swamps else "\n  (466 = swamp/marsh, 361 = playa, 378 = ice mass; --include-swamps adds 466)"))

    # reach <-> waterbody
    wb_of = r.set_index("id")["WBArea_Permanent_Identifier"]
    wb_of = ("waterbody:" + wb_of.dropna().astype(str))
    wb_of = wb_of[wb_of.isin(set(w["id"]))]
    through = edge_frame(wb_of.index, wb_of.values, "reach", "waterbody")
    w["on_network"] = w["id"].isin(set(wb_of.values))
    rep.add(f"passes_through (reach inside waterbody): {len(through):,} edges; {int(w['on_network'].sum()):,} "
            f"waterbodies are on the flow network, {int((~w['on_network']).sum()):,} are not")
    a = flows["src"].map(wb_of)
    b = flows["dst"].map(wb_of)
    cross = flows[(a.fillna("") != b.fillna("")) & (a.notna() | b.notna())]
    a, b = a[cross.index], b[cross.index]
    wflow = pd.DataFrame({"src": a.fillna(cross["src"]).values, "dst": b.fillna(cross["dst"]).values,
                          "src_type": np.where(a.notna(), "waterbody", "reach"),
                          "dst_type": np.where(b.notna(), "waterbody", "reach")}).drop_duplicates(["src", "dst"])
    # a channel that leaves a lake and re-enters it makes a loop once the lake is one node: drop the
    # lake shortcut edges inside any loop (strongly connected component); those reaches stay connected
    # through reach -> reach and passes_through. Inflows from upstream and outflows are never in a loop.
    import networkx as nx
    G = nx.DiGraph()
    G.add_edges_from(zip(flows["src"], flows["dst"]))
    G.add_edges_from(zip(wflow["src"], wflow["dst"]))
    comp = {}
    for k, cc in enumerate(c for c in nx.strongly_connected_components(G) if len(c) > 1):
        comp.update(dict.fromkeys(cc, k))
    loop = wflow["src"].map(comp).notna() & (wflow["src"].map(comp) == wflow["dst"].map(comp))
    rep.add(f"{int(loop.sum()):,} lake shortcut edges dropped: they close a loop (channel leaving and re-entering "
            f"the same waterbody)")
    dropped = wflow[loop.values].assign(reason="closes a loop")
    wflow = wflow[~loop.values]
    rep.add(f"flows_to with waterbodies: {len(wflow):,} edges"
            f"{_tbl({f'{a} -> {b}': n for (a, b), n in wflow.groupby(['src_type', 'dst_type']).size().items()})}")
    return r, mid, flows, w, through, wflow, dropped


# ----------------------------------------------------------------------------- junctions

def build_junctions(r, flows, h12, rep):
    """Junction nodes (HY_Features "nexus"): the points where reaches meet. Each NHDPlusFlow connection
    u -> v becomes u -> junction -> v. The downstream end of u and the upstream end of v belong to the
    same junction, and so does every other reach end connected to them (a confluence: several u, one v;
    a split: one u, several v). A reach with no downstream reach ends at a terminal junction."""
    import networkx as nx
    rep.section("Junctions (where reaches meet)")
    geom = r.set_index("id").geometry
    start = shapely.get_point(shapely.get_geometry(geom.values, 0), 0)     # NHD lines run downstream
    end = shapely.get_point(shapely.get_geometry(geom.values, -1), -1)
    sx, sy = pd.Series(shapely.get_x(start), geom.index), pd.Series(shapely.get_y(start), geom.index)
    ex, ey = pd.Series(shapely.get_x(end), geom.index), pd.Series(shapely.get_y(end), geom.index)

    U = nx.Graph()
    U.add_edges_from(zip("d|" + flows["src"], "s|" + flows["dst"]))
    mem = []
    for cc in nx.connected_components(U):
        outs = sorted(k[2:] for k in cc if k[0] == "s")
        jid = "junction:" + outs[0].split(":", 1)[1]                       # named after its first outflow reach
        mem += [(jid, k[2:], "in" if k[0] == "d" else "out") for k in cc]
    mem = pd.DataFrame(mem, columns=["jid", "reach", "side"])
    # terminal junctions: in-network reaches with no downstream reach
    rr = r.set_index("id")
    last = rr.index[rr["in_network"] & ~rr.index.isin(set(flows["src"]))]
    term = pd.DataFrame({"jid": "junction:end-" + last.str.split(":", n=1).str[1], "reach": last, "side": "in"})
    mem = pd.concat([mem, term], ignore_index=True)
    ins = mem["side"] == "in"
    mem["x"] = np.where(ins, mem["reach"].map(ex), mem["reach"].map(sx))
    mem["y"] = np.where(ins, mem["reach"].map(ey), mem["reach"].map(sy))
    j = mem.groupby("jid").agg(x=("x", "median"), y=("y", "median"),
                               n_in=("side", lambda s: int((s == "in").sum())),
                               n_out=("side", lambda s: int((s == "out").sum())))
    mem = mem.join(j[["x", "y"]], on="jid", rsuffix="_j")
    mem["d"] = np.hypot(mem["x"] - mem["x_j"], mem["y"] - mem["y_j"])
    j["spread_m"] = mem.groupby("jid")["d"].max().round(1)
    j["kind"] = np.select(
        [j.index.str.startswith("junction:end-"), (j["n_in"] > 1) & (j["n_out"] > 1), j["n_in"] > 1, j["n_out"] > 1],
        ["end", "confluence and split", "confluence", "split"], "join")
    tr = j.index.str.startswith("junction:end-")
    endr = "reach:" + j.index[tr].str.replace("junction:end-", "", regex=False)
    j.loc[tr, "kind"] = np.where(rr.loc[endr, "is_outlet"], "outlet (flow leaves the network)",
                                 np.where(rr.loc[endr, "leaves_study_area"], "leaves the study area", "end"))
    rep.add(f"{len(j):,} junctions:{_tbl(j['kind'].value_counts().to_dict())}")
    rep.add("location: the shared end point of the reaches (median if they differ); reach ends more than 5 m "
            f"from their junction point: {int((j['spread_m'] > 5).sum()):,} junctions (spread {_stats(j['spread_m'])} m)")

    # HUC12 of each junction: point in polygon; a junction on a HUC12 line (outlets) takes the HUC12 of
    # its first inflowing reach
    pt = gpd.GeoSeries(gpd.points_from_xy(j["x"], j["y"]), crs=AREA_CRS)
    j["huc12"] = in_huc12(pt, h12)
    first_in = mem[mem["side"] == "in"].groupby("jid")["reach"].first()
    miss = pd.isna(j["huc12"])
    j.loc[miss, "huc12"] = first_in.reindex(j.index[miss]).map(rr["huc12"]).values
    rep.add(f"huc12 of a junction: point in polygon; {int(miss.sum()):,} junctions on a HUC12 line take the HUC12 "
            "of their first inflowing reach")

    # edges reach -> junction -> reach
    q = rr["q_m3s"].fillna(0).clip(lower=0)
    e_in = mem[mem["side"] == "in"]
    e_out = mem[mem["side"] == "out"].copy()
    e_out["q"] = e_out["reach"].map(q)
    n_out = e_out.groupby("jid")["reach"].transform("size")
    tot = e_out.groupby("jid")["q"].transform("sum")
    e_out["f_e"] = np.where(n_out == 1, 1.0, np.where(tot > 0, e_out["q"] / tot.replace(0, np.nan), 1.0 / n_out)).round(6)
    e_out["f_method"] = np.where(n_out == 1, "single", np.where(tot > 0, "QAMA share", "equal split"))
    q_in = e_in.assign(q=e_in["reach"].map(q)).groupby("jid")["q"].sum()
    e_out["Q_w_m3s"] = e_out["jid"].map(q_in) * e_out["f_e"]
    into = edge_frame(e_in["reach"], e_in["jid"], "reach", "junction", tau_e_s=e_in["reach"].map(rr["tau_s"]).values)
    outof = edge_frame(e_out["jid"], e_out["reach"], "junction", "reach", f_e=e_out["f_e"],
                       f_method=e_out["f_method"], Q_w_m3s=e_out["Q_w_m3s"])
    rep.add(f"flows_to reach -> junction: {len(into):,}; junction -> reach: {len(outof):,} (replace the "
            f"{len(flows):,} reach -> reach edges of NHDPlusFlow; f_e = QAMA share at splits)")
    x, y = lonlat(pt)
    nodes = pd.DataFrame({"id": j.index, "kind": j["kind"].values, "n_in": j["n_in"].values, "n_out": j["n_out"].values,
                          "spread_m": j["spread_m"].values, "huc12": j["huc12"].values, "lon": x, "lat": y})
    return nodes, concat([into, outof])


# ----------------------------------------------------------------------------- sources

def build_cafos(raw, st, year, rep):
    rep.section("CAFOs")
    f = raw / "sources" / st / "source_year.parquet"
    s = pd.read_parquet(f)
    c = s[(s["source_type"] == "CAFO") & (s["year"] == year)].reset_index(drop=True)
    g = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c["lon"], c["lat"]), crs=4326).to_crs(AREA_CRS)
    g["id"] = "cafo:" + g["source_id"].astype(str)
    foot = None
    cf = raw / "ca_cafo" / "cal_ff_facilities.parquet"
    if st == "CA" and cf.exists():
        ff = gpd.read_parquet(cf, columns=["facility_id", "n_buildings", "footprint_sq_m", "county", "geometry"])
        ff["id"] = "cafo:CA-CALFF-" + ff["facility_id"].astype(str)
        ff = ff[ff["id"].isin(set(g["id"]))].to_crs(AREA_CRS)
        g = g.merge(pd.DataFrame(ff.drop(columns="geometry")), on="id", how="left")
        foot = ff[["id", "geometry"]].reset_index(drop=True)
    rep.add(f"{len(g):,} CAFOs in {year} in the state list ({f.name}):{_tbl(g['status'].value_counts().to_dict())}")
    return g, foot


def build_sewage(raw, st, year, rep):
    rep.section("Sewage treatment plants")
    s = pd.read_parquet(raw / "sources" / st / "source_year.parquet")
    p = s[(s["source_type"] == SEWAGE) & (s["year"] == year)].dropna(subset=["lat", "lon"]).reset_index(drop=True)
    g = gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p["lon"], p["lat"]), crs=4326).to_crs(AREA_CRS)
    g["id"] = "sewage:" + g["npdes_id"].astype(str)
    rep.add(f"{len(g):,} sewage treatment plants in {year} (NPDES):"
            f"{_tbl({f'{a}, {b}': n for (a, b), n in g.groupby(['status', 'discharge']).size().items()})}")
    return g


def outfall_points(raw, st, plants, max_km, rep):
    """Outfalls of the plants (AREA_CRS points). The coordinate format is chosen per state: ECHO stores
    packed degrees-minutes-seconds for some states (NC) and decimal degrees for others (CA)."""
    f = raw / "echo" / st / "NPDES_PERM_FEATURE_COORDS.parquet"
    if not f.exists():
        rep.add(f"no outfall file ({f}); every plant uses its own point")
        return None
    c = pd.read_parquet(f)
    c = c[c["EXTERNAL_PERMIT_NMBR"].isin(set(plants["npdes_id"]))].copy()
    la = pd.to_numeric(c["LATITUDE_MEASURE"], errors="coerce")
    lo = pd.to_numeric(c["LONGITUDE_MEASURE"], errors="coerce").abs()
    fac = plants.drop_duplicates("npdes_id").set_index("npdes_id")[["lat", "lon"]]
    flat, flon = c["EXTERNAL_PERMIT_NMBR"].map(fac["lat"]), c["EXTERNAL_PERMIT_NMBR"].map(fac["lon"])

    def km(a, b):
        return 111.2 * np.hypot(a - flat, (b - flon) * np.cos(np.radians(flat)))

    d_dec, d_dms = km(la, -lo), km(_dms(la), -_dms(lo))
    fmt = "decimal degrees" if d_dec.median() <= d_dms.median() else "packed DMS"
    if fmt == "decimal degrees":
        c["lat"], c["lon"], c["km"] = la, -lo, d_dec
    else:
        c["lat"], c["lon"], c["km"] = _dms(la), -_dms(lo), d_dms
    rep.add(f"outfall coordinates read as {fmt} (median distance to the plant: decimal {d_dec.median():.2f} km, "
            f"DMS {d_dms.median():.2f} km)")
    c = c.dropna(subset=["lat", "lon"])
    far = c["km"] > max_km
    rep.add(f"{len(c):,} outfalls of these plants; distance to the plant {_stats(c['km'])} km; "
            f"{int(far.sum()):,} farther than {max_km:g} km are not used (wrong or offshore)")
    c = c[~far]
    return gpd.GeoDataFrame(c[["EXTERNAL_PERMIT_NMBR", "PERM_FEATURE_NMBR", "km"]],
                            geometry=gpd.points_from_xy(c["lon"], c["lat"]), crs=4326).to_crs(AREA_CRS)


def snap_discharges(plants, outf, reaches, water, coast, snap_m, rep):
    """discharges_to: each outfall (or the plant point) -> nearest reach or waterbody within snap_m."""
    pts = []
    has = set(outf["EXTERNAL_PERMIT_NMBR"]) if outf is not None else set()
    if outf is not None and len(outf):
        o = outf.rename(columns={"EXTERNAL_PERMIT_NMBR": "npdes_id", "PERM_FEATURE_NMBR": "outfall"})
        o["from"] = "outfall"
        pts.append(o[["npdes_id", "outfall", "from", "geometry"]])
    own = plants[~plants["npdes_id"].isin(has)][["npdes_id", "geometry"]].copy()
    own["outfall"], own["from"] = "", "plant point"
    pts.append(own)
    pts = gpd.GeoDataFrame(pd.concat(pts, ignore_index=True), geometry="geometry", crs=AREA_CRS)
    rep.add(f"discharge points: {int((pts['from'] == 'outfall').sum()):,} outfalls "
            f"({pts.loc[pts['from'] == 'outfall', 'npdes_id'].nunique():,} plants) + {len(own):,} plants without "
            f"usable outfall coordinates (their own point is used)")
    net = reaches[reaches["ftype_name"].isin(SNAP_FTYPES)][["id", "WBArea_Permanent_Identifier", "geometry"]]
    jr = gpd.sjoin_nearest(pts, net, max_distance=snap_m, distance_col="d_r", how="left")
    jr = jr[~jr.index.duplicated()].reindex(pts.index)
    jw = gpd.sjoin_nearest(pts, water[["id", "geometry"]], max_distance=snap_m, distance_col="d_w", how="left")
    jw = jw[~jw.index.duplicated()].reindex(pts.index)
    wset = set(water["id"])
    dst, dtype, dist = [], [], []
    for rid, wbp, dr, wid, dw in zip(jr["id"], jr["WBArea_Permanent_Identifier"], jr["d_r"], jw["id"], jw["d_w"]):
        ap_wb = f"waterbody:{wbp}" if isinstance(wbp, str) else None
        if isinstance(wid, str) and (not isinstance(rid, str) or dw <= dr):
            dst.append(wid), dtype.append("waterbody"), dist.append(dw)
        elif isinstance(rid, str) and ap_wb in wset:          # artificial path inside a lake: the lake
            dst.append(ap_wb), dtype.append("waterbody"), dist.append(dr)
        elif isinstance(rid, str):
            dst.append(rid), dtype.append("reach"), dist.append(dr)
        else:
            dst.append(None), dtype.append(None), dist.append(np.nan)
    pts["dst"], pts["dst_type"], pts["distance_m"] = dst, dtype, np.round(dist, 1)
    pts["from_lon"], pts["from_lat"] = lonlat(pts.geometry)
    ok = pts["dst"].notna()
    e = pts[ok].sort_values("distance_m").groupby(["npdes_id", "dst"], as_index=False).agg(
        dst_type=("dst_type", "first"), distance_m=("distance_m", "min"), via=("from", "first"),
        outfalls=("outfall", lambda s: ",".join(sorted({x for x in s if x}))),
        from_lon=("from_lon", "first"), from_lat=("from_lat", "first"))
    edges = edge_frame("sewage:" + e["npdes_id"], e["dst"], "sewage", e["dst_type"],
                       distance_m=e["distance_m"], via=e["via"], outfalls=e["outfalls"],
                       from_lon=e["from_lon"], from_lat=e["from_lat"])     # the discharge point used
    linked = set(e["npdes_id"])
    miss = plants[~plants["npdes_id"].isin(linked)]
    rep.add(f"discharges_to: {len(edges):,} edges; {len(linked):,} of {plants['npdes_id'].nunique():,} plants "
            f"linked:{_tbl(edges['dst_type'].value_counts().to_dict())}")
    rep.add(f"distance discharge point -> water: {_stats(edges['distance_m'])} m")
    note = ""
    if coast is not None and len(coast) and len(miss):
        jc = gpd.sjoin_nearest(miss[["npdes_id", "geometry"]], coast[["geometry"]], max_distance=5000, how="inner")
        note = f"; {jc['npdes_id'].nunique():,} of them are within 5 km of the coastline (likely ocean outfalls)"
    rep.add(f"{len(miss):,} plants have no reach or waterbody within {snap_m:g} m (land discharge, ocean outfall, "
            f"or wrong location){note}")
    return edges, set(miss["npdes_id"])


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="the download folder")
    ap.add_argument("--state", default="CA")
    ap.add_argument("--huc4", nargs="+", help="HUC4s to include (default: every HUC4 of the state found on disk)")
    ap.add_argument("--year", type=int, help="year of the source list (default: latest in raw/sources/<ST>)")
    ap.add_argument("--snap-m", type=float, default=500, help="max distance discharge point -> water")
    ap.add_argument("--outfall-max-km", type=float, default=5, help="ignore outfalls farther than this from the plant")
    ap.add_argument("--include-swamps", action="store_true", help="also make waterbody nodes of NHD swamps/marshes")
    ap.add_argument("--cafo-drains-to", action="store_true",
                    help="add cafo -> reach drains_to edges (footprint share per catchment)")
    ap.add_argument("--out", type=Path, help="output folder (default graph_<ST>)")
    args = ap.parse_args()
    st = args.state.upper()
    out = args.out or Path(f"graph_{st}")
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "edges").mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = Report()

    src_file = args.raw / "sources" / st / "source_year.parquet"
    if not src_file.exists():
        raise SystemExit(f"{src_file} not found: run scripts/build_sources.py first")
    year = args.year or int(pd.read_parquet(src_file, columns=["year"])["year"].max())

    hu4s = study_huc4s(args.raw, st, args.huc4, rep)
    huc_nodes, huc_contains, huc_drains, h12 = build_hucs(args.raw, hu4s, rep)
    r, mid, flows, w, through, wflow, dropped = build_water(args.raw, hu4s, args.include_swamps, rep)
    catch = load_catchments(args.raw, hu4s, set(r["NHDPlusID"]), rep)

    # off-network waterbodies drain to the reach of their catchment
    off = w[~w["on_network"]]
    cid = point_catchment(gpd.GeoDataFrame(off[["id"]], geometry=off.geometry.representative_point(), crs=AREA_CRS),
                          catch[catch["has_reach"]])
    ok = cid.notna()
    wb_drains = edge_frame(off.loc[ok, "id"], "reach:" + cid[ok].astype("int64").astype(str), "waterbody", "reach")
    rep.add(f"drains_to (off-network waterbody -> reach of its catchment): {len(wb_drains):,} edges; "
            f"{int((~ok).sum()):,} off-network waterbodies lie in a catchment without a reach (sink) or outside")

    cafo, foot = build_cafos(args.raw, st, year, rep)
    plants = build_sewage(args.raw, st, year, rep)

    # keep sources inside the study HUC12s
    rep.section("Contains (huc12 -> everything inside)")
    r["huc12"] = in_huc12(mid, h12)
    w["huc12"] = in_huc12(w.geometry.representative_point(), h12)
    cafo["huc12"] = in_huc12(cafo.geometry, h12)
    plants["huc12"] = in_huc12(plants.geometry, h12)
    n_c, n_p = len(cafo), len(plants)
    cafo = cafo[pd.notna(cafo["huc12"])].reset_index(drop=True)
    plants = plants[pd.notna(plants["huc12"])].reset_index(drop=True)
    rep.add(f"sources inside the study HUC12s: {len(cafo):,} of {n_c:,} CAFOs, {len(plants):,} of {n_p:,} sewage plants")
    junc, jflows = build_junctions(r, flows, h12, rep)
    rep.section("Contains (huc12 -> everything inside), continued")
    contains = [huc_contains]
    for t, g in (("reach", r), ("waterbody", w), ("cafo", cafo), ("sewage", plants), ("junction", junc)):
        k = pd.notna(g["huc12"])
        contains.append(edge_frame("huc12:" + g.loc[k, "huc12"].astype(str), g.loc[k, "id"], "huc12", t))
        rep.add(f"huc12 contains {t}: {int(k.sum()):,} of {len(g):,}"
                + (" (by midpoint: a reach crossing a HUC12 line belongs to one HUC12 only)" if t == "reach" else ""))
    contains = concat(contains)

    # outlet reach of each HUC12: lowest HydroSeq inside it
    net = r[r["in_network"] & pd.notna(r["huc12"])]
    low = net.loc[net.groupby("huc12")["HydroSeq"].idxmin()]
    outlet = edge_frame("huc12:" + low["huc12"].astype(str), low["id"], "huc12", "reach")
    rep.add(f"outlet (huc12 -> reach where its water leaves): {len(outlet):,} of {len(huc_nodes['huc12']):,} HUC12s")

    rep.section("Sewage plants: discharges_to")
    outf = outfall_points(args.raw, st, plants, args.outfall_max_km, rep)
    coast = read_many_geo([args.raw / "nhdplus_hr" / h / "NHDFlowline.parquet" for h in hu4s],
                          columns=["ftype_name", "geometry"])
    coast = coast[coast["ftype_name"] == "Coastline"].to_crs(AREA_CRS)    # dropped from the reaches
    dis, unlinked = snap_discharges(plants, outf, r, w, coast, args.snap_m, rep)

    cafo_drains = None
    if args.cafo_drains_to:
        rep.section("CAFOs: drains_to (optional)")
        shape = foot if foot is not None else gpd.GeoDataFrame(cafo[["id"]], geometry=cafo.geometry.buffer(200), crs=AREA_CRS)
        shape = shape[shape["id"].isin(set(cafo["id"]))].reset_index(drop=True)
        shape["geometry"] = shape.geometry.make_valid()                 # some footprints self-intersect
        c_ok = catch[catch["has_reach"]].copy()
        bad = ~c_ok.geometry.is_valid
        c_ok.loc[bad, "geometry"] = c_ok.geometry[bad].make_valid()
        wts = overlap_weights(shape, c_ok)
        cafo_drains = edge_frame(wts["src"], "reach:" + wts["catchment"].astype("int64").astype(str), "cafo", "reach",
                                 weight=wts["weight"].round(6))
        tot = wts.groupby("src")["weight"].sum().reindex(cafo["id"]).fillna(0)
        rep.add(f"{len(cafo_drains):,} edges ({'Cal-FF footprints' if foot is not None else '200 m circles'}); "
                f"share of each farm reaching a reach: {_stats(tot)}; {int((tot < 0.5).sum()):,} CAFOs lie mostly in "
                "catchments without a reach (sinks)")

    # ---- write
    rep.section("Output")
    x, y = lonlat(mid)
    nodes = dict(huc_nodes)
    nodes["reach"] = pd.DataFrame({
        "id": r["id"], "nhdplusid": r["NHDPlusID"].astype("int64"), "ftype": r["ftype_name"], "fcode": r["FCode"],
        "stream_order": r["StreamOrde"], "hydroseq": r["HydroSeq"], "length_km": r["LengthKM"],
        "q_m3s": r["q_m3s"], "v_ms": r["v_ms"], "tau_s": r["tau_s"], "in_network": r["in_network"],
        "is_outlet": r["is_outlet"], "leaves_study_area": r["leaves_study_area"], "huc12": r["huc12"],
        "lon": x, "lat": y})
    x, y = lonlat(w.geometry.representative_point())
    nodes["waterbody"] = pd.DataFrame({
        "id": w["id"], "permanent_identifier": w["Permanent_Identifier"], "ftype": w["FType"].map(
            {**WATERBODY_FTYPES, **SWAMP_FTYPE}), "fcode": w["FCode"],
        "treatment_pond": w["FCode"].isin(TREATMENT_FCODES), "area_m2": (w["AreaSqKm"] * 1e6).round(0),
        "on_network": w["on_network"], "fdate": w.get("FDate"), "huc12": w["huc12"], "lon": x, "lat": y})
    nodes["junction"] = junc
    cols = [c for c in ("source_id", "status", "detail", "n_buildings", "footprint_sq_m", "county", "huc12", "lat", "lon")
            if c in cafo]
    nodes["cafo"] = pd.DataFrame(cafo[["id"] + cols]).rename(columns={"detail": "animal_type"})
    pcols = ["npdes_id", "status", "discharge", "detail", "flow_mgd", "discharges_to", "nitrogen_kg", "ammonia_kg",
             "bacteria_count", "total_waste_kg", "huc12", "lat", "lon"]
    nodes["sewage"] = pd.DataFrame(plants[["id"] + pcols]).rename(
        columns={"detail": "facility_type", "discharges_to": "receiving_water_echo"})
    nodes["sewage"]["linked_to_water"] = ~nodes["sewage"]["npdes_id"].isin(unlinked)
    edges = {
        "discharges_to": dis,
        "flows_to": concat([jflows, wflow]),
        "passes_through": through,
        "drains_to": concat([wb_drains, huc_drains, cafo_drains]),
        "contains": contains,
        "outlet": outlet,
    }
    import networkx as nx
    G = nx.DiGraph()
    G.add_edges_from(zip(edges["flows_to"]["src"], edges["flows_to"]["dst"]))
    rep.add(f"flows_to (reaches, junctions, waterbodies) has no loop: {nx.is_directed_acyclic_graph(G)}")
    for t, df in nodes.items():
        df.to_parquet(out / "nodes" / f"{t}.parquet", index=False)
    for t, df in edges.items():
        df.to_parquet(out / "edges" / f"{t}.parquet", index=False)
    dropped.to_parquet(out / "review" / "dropped_flows_to.parquet", index=False)   # for checking on the map
    rep.add("nodes:" + _tbl({t: len(df) for t, df in nodes.items()}))
    rep.add("edges:" + _tbl({f"{t} ({', '.join(sorted({f'{a}->{b}' for a, b in zip(df['src_type'], df['dst_type'])}))})":
                             len(df) for t, df in edges.items()}))
    rep.add(f"total time {time.time() - t0:.0f} s")
    header = [f"# Source graph: {st} {year}", "", f"HUC4s: {', '.join(hu4s)}. Built by scripts/build_source_graph.py.", ""]
    rep.write(out / "graph_report.md", header)
    meta = {"state": st, "year": year, "huc4": hu4s, "snap_m": args.snap_m, "outfall_max_km": args.outfall_max_km,
            "include_swamps": args.include_swamps, "cafo_drains_to": args.cafo_drains_to,
            "nodes": {t: len(df) for t, df in nodes.items()}, "edges": {t: len(df) for t, df in edges.items()}}
    (out / "graph_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
