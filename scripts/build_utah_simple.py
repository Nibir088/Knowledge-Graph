#!/usr/bin/env python3
"""Simple Utah hydrology knowledge graph: nodes are raw records, edges are given IDs or one geometric rule.

    python scripts/build_utah_simple.py --raw <raw> --huc 16020202 16020203 --out graph_UT_simple
    python scripts/build_utah_simple.py --raw <raw> --state UT --out graph_UT_state      # whole state

<raw> holds utah/ (download_utah.py), nhdplus_hr/<huc4>/ (download_nhdplus_hr.py) and wbd/<hu2>/.
--huc takes HUC code prefixes (4, 6, 8, 10 or 12 digits); the study area is every HUC12 that starts
with one of them. --state UT takes every HUC12 whose WBD `states` column lists UT (both: the intersection).

NODES (one node per raw row; every raw attribute is kept unchanged)
  HUC8            WBD WBDHU8                    id huc8:<huc8>
  HUC12           WBD WBDHU12                   id huc12:<huc12>
  Catchment       NHDPlusCatchment (+ its own stream's VAA and EROM, IncrROMA, IncrClimate; same NHDPlusID)
                                                id catchment:<NHDPlusID>
                  derived: precip_mm_yr = sum(PrecipMM01..12) / 100, temp_c_yr = mean(TempMM01..12) / 100
  Flowline        NHDFlowline (+VAA, EROMMA)    id flowline:<NHDPlusID>
  Waterbody       NHDWaterbody                  id waterbody:<Permanent_Identifier>
  Field           WRLU, one node per polygon per survey year   id field:<year>:<OBJECTID>
                  (utah/wrlu.parquet = 2025, utah/wrlu_<year>.parquet = earlier years; `year` = SURV_YEAR)
  DiversionPoint  Points of Diversion, USES has "I"   id diversion_point:<OBJECTID>
  lon / lat on every node is a point inside its shape, for maps and the Neo4j location index only.

EDGES
  1 HUC8      contains       HUC12           given  huc12 starts with huc8
  2 HUC12     contains       Catchment       built  the HUC12 holding the largest share of the catchment's area
  3 Catchment contains       Field           built  the catchment holding the largest share of the field's area
  4 Field     adjacent_to    Field           built  same year; the two polygons share part of their boundary (a line, not only a corner)
  5 Catchment drains_to      Flowline        given  same NHDPlusID
  6 Flowline  flows_to       Flowline        given  a row of NHDPlusFlow (FromNHDPID -> ToNHDPID)
  7 Flowline  passes_through Waterbody       given  WBArea_Permanent_Identifier = Permanent_Identifier
  8 Catchment contains       Waterbody       built  the catchment holding the largest share of the waterbody's area
  9 Catchment contains       DiversionPoint  built  the point lies inside the catchment polygon
 10 Field     previous_year  Field           built  from a field of one survey year to the field of the next earlier year
                                                    holding the largest share of its area; stores share_new (of this
                                                    field), share_old (of the earlier field), iou, same_shape (identical
                                                    polygon), year_new, year_old. Filter on iou for "same field".
 11 Catchment flows_to       Catchment       given  NHDPlusFlow between the two catchments' flowlines (same NHDPlusID);
                                                    where the next flowline has no catchment, followed on to the first
                                                    one that has (hops = flowlines walked, 1 = direct)
  "largest share" edges store `share` (0-1); adjacent_to stores `shared_m` (boundary length, metres).
  Every edge has `method` = given:<dataset field> or built:<rule>.

Output: <out>/nodes/<type>.parquet (GeoParquet, raw geometry), <out>/edges/<rel>.parquet,
<out>/graph_report.md, <out>/graph_meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

AREA_CRS = 5070  # equal-area metres, used only to measure shares and lengths
WRLU_DROP = ["Shape__Area", "Shape__Length", "Date_only", "Text_Multiline"]
POD_DROP = ["WebLink"]
WBD_DROP = ["tnmid", "metasourceid", "sourcedatadesc", "sourceoriginator", "sourcefeatureid", "loaddate",
            "referencegnis_ids", "shape_length", "shape_area"]


def log(msg: str) -> None:
    import resource
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[simple] {msg}  (peak {mb:,.0f} MB)", flush=True)


# ----------------------------------------------------------------------------- helpers
def with_point(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """lon/lat = a point on/inside each shape (display + Neo4j index only)."""
    p = g.geometry.to_crs(4326)
    pt = shapely.point_on_surface(p.values)
    g = g.copy()
    g["lon"], g["lat"] = shapely.get_x(pt).round(6), shapely.get_y(pt).round(6)
    return g


def metric(g: gpd.GeoDataFrame) -> np.ndarray:
    """Valid geometries in AREA_CRS for measuring (the node keeps its raw geometry)."""
    return shapely.make_valid(g.geometry.to_crs(AREA_CRS).values)


def largest_share(a_ids, a_geom, b_ids, b_geom) -> pd.DataFrame:
    """For each A, the B that holds the largest share of A's area (ties: smallest B id)."""
    tree = shapely.STRtree(b_geom)
    i, j = tree.query(a_geom, predicate="intersects")
    if not len(i):
        return pd.DataFrame(columns=["a", "b", "inter", "share"])
    inter = shapely.area(shapely.intersection(a_geom[i], b_geom[j]))
    area = shapely.area(a_geom)[i]
    df = pd.DataFrame({"a": np.asarray(a_ids)[i], "b": np.asarray(b_ids)[j], "inter": inter,
                       "share": np.where(area > 0, inter / np.maximum(area, 1e-9), 0.0)})
    df = df[df["share"] > 0].sort_values(["a", "share", "b"], ascending=[True, False, True])
    return df.drop_duplicates("a").reset_index(drop=True)


def read_table(dirs, name: str) -> pd.DataFrame:
    """An NHDPlus HR attribute table for all HUC4 folders (empty frame if the file is missing)."""
    parts = [pd.read_parquet(p / f"{name}.parquet") for p in dirs if (p / f"{name}.parquet").exists()]
    if not parts:
        log(f"WARNING: {name}.parquet missing (re-run download_nhdplus_hr.py --force)")
        return pd.DataFrame({"NHDPlusID": pd.Series(dtype="int64")})
    df = pd.concat(parts).drop(columns=["huc4"], errors="ignore").dropna(subset=["NHDPlusID"])
    return df.astype({"NHDPlusID": "int64"}).drop_duplicates("NHDPlusID")


def catchment_links(flow: pd.DataFrame, all_cats: set, area_cats) -> pd.DataFrame:
    """Catchment -> next catchment downstream. Catchments share the NHDPlusID of their flowline, so a direct
    NHDPlusFlow row is the link (hops = 1). Where the next flowline has no catchment (pipes, some canals,
    connectors), follow NHDPlusFlow on until a flowline that has one (hops = flowlines walked)."""
    down: dict[int, list[int]] = {}
    for a, b in zip(flow["FromNHDPID"].astype("int64"), flow["ToNHDPID"].astype("int64")):
        if b != 0:
            down.setdefault(a, []).append(b)
    area = set(int(c) for c in area_cats)
    rows = []
    for c in area:
        stack, seen = [(t, 1) for t in down.get(c, [])], set()
        while stack:
            n, h = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            if n in all_cats:  # first catchment downstream on this branch
                if n in area and n != c:
                    rows.append((c, n, h))
                continue
            if h < 200:
                stack.extend((t, h + 1) for t in down.get(n, []))
    return pd.DataFrame(rows, columns=["src", "dst", "hops"]).drop_duplicates(["src", "dst"])


def edges(src, dst, src_type, dst_type, method, **attrs) -> pd.DataFrame:
    df = pd.DataFrame({"src": list(src), "dst": list(dst)})
    df["src_type"], df["dst_type"], df["method"] = src_type, dst_type, method
    for k, v in attrs.items():
        df[k] = list(v)
    return df


def read_many(paths, **kw) -> gpd.GeoDataFrame:
    parts = [gpd.read_parquet(p, **kw) for p in paths if Path(p).exists()]
    if not parts:
        sys.exit(f"missing: {[str(p) for p in paths]}")
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--huc", nargs="+", default=[], help="HUC code prefixes (>= 4 digits) of the study area")
    ap.add_argument("--state", help="two-letter state: every HUC12 whose WBD `states` lists it (e.g. UT)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list-huc4", action="store_true", help="print the HUC4s of the area (for download_nhdplus_hr.py) and exit")
    ap.add_argument("--years", nargs="+", type=int,
                    help="WRLU survey years to include (default: every utah/wrlu*.parquet found)")
    args = ap.parse_args()
    t0 = time.time()
    R, out = args.raw, args.out
    if any(len(h) < 4 for h in args.huc):
        ap.error("--huc prefixes need at least 4 digits")
    if not args.huc and not args.state:
        ap.error("give --huc and/or --state")
    if args.out is None and not args.list_huc4:
        ap.error("--out is required")
    rep: list[str] = []
    N: dict[str, gpd.GeoDataFrame] = {}
    E: dict[str, list[pd.DataFrame]] = {}

    def add_edge(rel: str, df: pd.DataFrame) -> None:
        E.setdefault(rel, []).append(df)

    # ---- HUC12 / HUC8 ------------------------------------------------------------------------
    hu2s = sorted({h[:2] for h in args.huc}) if not args.state else \
        sorted(p.name for p in (R / "wbd").iterdir() if (p / "WBDHU12.parquet").exists())
    h12 = read_many([R / "wbd" / h / "WBDHU12.parquet" for h in hu2s]).drop_duplicates("huc12")
    if args.huc:
        h12 = h12[h12["huc12"].str.startswith(tuple(args.huc))]
    if args.state:
        h12 = h12[h12["states"].fillna("").str.split(",").map(lambda l: args.state.upper() in [x.strip() for x in l])]
    if h12.empty:
        sys.exit(f"no HUC12 for --huc {args.huc} --state {args.state}")
    huc4s = sorted(set(h12["huc12"].str[:4]))
    hu2s = sorted({h[:2] for h in huc4s})
    if args.list_huc4:
        print(" ".join(huc4s))
        return 0
    for d in ("nodes", "edges"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for f in list((out / "nodes").glob("*.parquet")) + list((out / "edges").glob("*.parquet")):
        f.unlink()
    miss = [h for h in huc4s if not (R / "nhdplus_hr" / h / "NHDPlusCatchment.parquet").exists()]
    if miss:
        log(f"WARNING: no NHDPlus HR for HUC4 {' '.join(miss)} (download_nhdplus_hr.py --huc4 ...); "
            "fields there get no catchment and are left out")
        rep.append(f"HUC4s without NHDPlus HR (left out): {' '.join(miss)}")
    h8 = read_many([R / "wbd" / h / "WBDHU8.parquet" for h in hu2s]).drop_duplicates("huc8")
    h8 = h8[h8["huc8"].isin(h12["huc12"].str[:8])]
    for g, key, name in ((h12, "huc12", "huc12"), (h8, "huc8", "huc8")):
        g = g.drop(columns=[c for c in WBD_DROP if c in g]).copy()
        g.insert(0, "id", name + ":" + g[key])
        N[name] = with_point(g)
    add_edge("contains", edges("huc8:" + h12["huc12"].str[:8], N["huc12"]["id"], "huc8", "huc12",
                               "given:WBD huc12 starts with huc8"))
    label = ", ".join(args.huc + ([f"state {args.state.upper()}"] if args.state else []))
    log(f"area: {len(h12)} HUC12 in {len(h8)} HUC8, {len(huc4s)} HUC4 ({label})")

    # ---- Catchment (edge 2) ------------------------------------------------------------------
    NH = [R / "nhdplus_hr" / h for h in huc4s if h not in miss]
    cat = read_many([p / "NHDPlusCatchment.parquet" for p in NH]).drop_duplicates("NHDPlusID")
    cat = cat.drop(columns=[c for c in ("huc4",) if c in cat])
    rep.append(f"catchments without an NHDPlusID (cannot be a node): {int(cat['NHDPlusID'].isna().sum())}")
    cat = cat[cat["NHDPlusID"].notna()].astype({"NHDPlusID": "int64"})
    area_geom = shapely.make_valid(h12.to_crs(AREA_CRS).union_all())
    cm = metric(cat)
    near = shapely.intersects(cm, area_geom)
    cat, cm = cat[near].reset_index(drop=True), cm[near]
    h12m = metric(h12)
    s = largest_share(cat["NHDPlusID"].values, cm, h12["huc12"].values, h12m)
    cat = cat[cat["NHDPlusID"].isin(s["a"])].reset_index(drop=True)
    cm = metric(cat)
    # attributes keyed on the same NHDPlusID: the catchment's own stream (VAA, EROM) and climate tables
    vaa = read_table(NH, "NHDPlusFlowlineVAA")
    ero = read_table(NH, "NHDPlusEROMMA")
    clim = read_table(NH, "NHDPlusIncrROMA").merge(read_table(NH, "NHDPlusIncrClimate"), on="NHDPlusID", how="outer")
    cat = cat.merge(vaa, on="NHDPlusID", how="left").merge(ero, on="NHDPlusID", how="left") \
             .merge(clim, on="NHDPlusID", how="left")
    pm, tm = [f"PrecipMM{m:02d}" for m in range(1, 13)], [f"TempMM{m:02d}" for m in range(1, 13)]
    if set(pm + tm) <= set(cat.columns):  # derived: the annual tables are empty in NHDPlus HR
        cat["precip_mm_yr"] = (cat[pm].sum(axis=1, min_count=12) / 100).round(1)
        cat["temp_c_yr"] = (cat[tm].mean(axis=1) / 100).round(2)
    rep.append(f"catchments with climate values: {int(cat['RunOffMA'].notna().sum()) if 'RunOffMA' in cat else 0:,}; "
               f"with stream values (VAA): {int(cat['StreamOrde'].notna().sum()):,}")
    cat.insert(0, "id", "catchment:" + cat["NHDPlusID"].astype(str))
    N["catchment"] = with_point(cat)
    add_edge("contains", edges("huc12:" + s["b"], "catchment:" + s["a"].astype(str), "huc12", "catchment",
                               "built:HUC12 holding the largest share of the catchment area", share=s["share"].round(4)))
    rep.append(f"catchments whose largest HUC12 is in the area: {len(cat):,} "
               f"(share < 0.9: {(s['share'] < 0.9).mean():.1%})")
    cat_ids = cat["NHDPlusID"].values

    log("flowline ...")
    # ---- Flowline (edges 5, 6) ---------------------------------------------------------------
    fl = read_many([p / "NHDFlowline.parquet" for p in NH]).drop_duplicates("NHDPlusID")
    fl = fl.merge(vaa, on="NHDPlusID", how="left").merge(ero, on="NHDPlusID", how="left")  # same id = same object
    fl = fl.drop(columns=[c for c in ("huc4",) if c in fl])
    fl = fl[fl["NHDPlusID"].notna()].astype({"NHDPlusID": "int64"})
    has_cat = fl["NHDPlusID"].isin(cat_ids)
    # flowlines without a catchment (pipes, some canals): kept if their midpoint lies in the area
    mid = shapely.line_interpolate_point(shapely.force_2d(fl.geometry.to_crs(AREA_CRS).values), 0.5, normalized=True)
    no_cat_in = ~fl["NHDPlusID"].isin(cat["NHDPlusID"]) & ~fl["NHDPlusID"].isin(
        pd.concat([pd.read_parquet(p / "NHDPlusCatchment.parquet", columns=["NHDPlusID"]) for p in NH])["NHDPlusID"]) \
        & shapely.within(mid, area_geom)
    fl = fl[has_cat | no_cat_in].reset_index(drop=True)
    fl.insert(0, "id", "flowline:" + fl["NHDPlusID"].astype(str))
    N["flowline"] = with_point(fl)
    d = fl[fl["NHDPlusID"].isin(cat_ids)]
    add_edge("drains_to", edges("catchment:" + d["NHDPlusID"].astype(str), d["id"], "catchment", "flowline",
                                "given:same NHDPlusID"))
    flow = pd.concat([pd.read_parquet(p / "NHDPlusFlow.parquet") for p in NH]).dropna(subset=["FromNHDPID", "ToNHDPID"])
    flow = flow.astype({"FromNHDPID": "int64", "ToNHDPID": "int64"})
    flow = flow[flow["FromNHDPID"].isin(fl["NHDPlusID"]) & flow["ToNHDPID"].isin(fl["NHDPlusID"])]
    flow = flow.drop_duplicates(["FromNHDPID", "ToNHDPID"])
    add_edge("flows_to", edges("flowline:" + flow["FromNHDPID"].astype(str), "flowline:" + flow["ToNHDPID"].astype(str),
                               "flowline", "flowline", "given:NHDPlusFlow"))
    rep.append(f"flowlines: {len(fl):,} ({int(no_cat_in.sum()):,} without a catchment, kept by midpoint in area)")

    # ---- Catchment flows_to Catchment (edge 11) ----------------------------------------------
    allflow = pd.concat([pd.read_parquet(p / "NHDPlusFlow.parquet") for p in NH]).dropna(subset=["FromNHDPID", "ToNHDPID"])
    allcat = pd.concat([pd.read_parquet(p / "NHDPlusCatchment.parquet", columns=["NHDPlusID"]) for p in NH])["NHDPlusID"]
    cc = catchment_links(allflow, set(allcat.dropna().astype("int64")), cat_ids)
    add_edge("flows_to", edges("catchment:" + cc["src"].astype(str), "catchment:" + cc["dst"].astype(str),
                               "catchment", "catchment",
                               np.where(cc["hops"] == 1, "given:NHDPlusFlow (same NHDPlusID as the catchments)",
                                        "given:NHDPlusFlow path through flowlines without a catchment"),
                               hops=cc["hops"]))
    rep.append(f"catchment flows_to catchment: {len(cc):,} ({int((cc['hops'] > 1).sum()):,} through flowlines without "
               f"a catchment); catchments with no downstream catchment in the area: "
               f"{len(set(cat_ids) - set(cc['src'])):,}")

    log("waterbody ...")
    # ---- Waterbody (edges 7, 8) --------------------------------------------------------------
    wb = read_many([p / "NHDWaterbody.parquet" for p in NH]).drop_duplicates("Permanent_Identifier")
    wb = wb.drop(columns=[c for c in ("huc4",) if c in wb])
    wb = wb[wb["Permanent_Identifier"].notna()]
    wbm = metric(wb)
    s = largest_share(wb["Permanent_Identifier"].values, wbm, cat_ids, cm)
    wb = wb[wb["Permanent_Identifier"].isin(s["a"])].reset_index(drop=True)
    wb.insert(0, "id", "waterbody:" + wb["Permanent_Identifier"])
    N["waterbody"] = with_point(wb)
    add_edge("contains", edges("catchment:" + s["b"].astype(str), "waterbody:" + s["a"], "catchment", "waterbody",
                               "built:catchment holding the largest share of the waterbody area", share=s["share"].round(4)))
    p = fl[fl["WBArea_Permanent_Identifier"].isin(wb["Permanent_Identifier"])]
    add_edge("passes_through", edges(p["id"], "waterbody:" + p["WBArea_Permanent_Identifier"], "flowline", "waterbody",
                                     "given:WBArea_Permanent_Identifier"))
    rep.append(f"waterbodies: {len(wb):,}; with a flowline passing through: "
               f"{wb['Permanent_Identifier'].isin(p['WBArea_Permanent_Identifier']).sum():,}")

    log("field ...")
    # ---- Field, one node per WRLU polygon per year (edges 3, 4, 10) ----------------------------
    years = {}
    for f in sorted((R / "utah").glob("wrlu*.parquet")):
        y = pd.read_parquet(f, columns=["SURV_YEAR"])["SURV_YEAR"].dropna().astype(str).mode()
        if len(y) and (args.years is None or int(y[0]) in args.years):
            years[int(y[0])] = f
    if not years:
        sys.exit("no WRLU file for the requested --years in " + str(R / "utah"))
    prev = None  # (year, ids, metric geometries, areas) of the next newer year processed
    fields = []
    for yr in sorted(years, reverse=True):
        w = gpd.read_parquet(years[yr])
        w = w.drop(columns=[c for c in WRLU_DROP if c in w])
        wm = metric(w)
        keep = shapely.intersects(wm, area_geom)
        w, wm = w[keep].reset_index(drop=True), wm[keep]
        s = largest_share(w["OBJECTID"].values, wm, cat_ids, cm)
        sel = w["OBJECTID"].isin(s["a"]).values
        w, wm = w[sel].reset_index(drop=True), wm[sel]
        w.insert(0, "id", f"field:{yr}:" + w["OBJECTID"].astype(str))
        w.insert(1, "year", yr)
        fields.append(with_point(w))
        add_edge("contains", edges("catchment:" + s["b"].astype(str), f"field:{yr}:" + s["a"].astype(str),
                                   "catchment", "field", "built:catchment holding the largest share of the field area",
                                   share=s["share"].round(4)))
        rep.append(f"fields {yr}: {len(w):,} (share in one catchment < 0.9: {(s['share'] < 0.9).mean():.1%})")
        log(f"field adjacency {yr} ...")
        tree = shapely.STRtree(wm)
        i, j = tree.query(wm, predicate="intersects")
        m = i < j
        i, j = i[m], j[m]
        bnd = shapely.boundary(wm)
        lineish, overlap = np.zeros(len(i)), np.zeros(len(i), bool)
        for k in range(0, len(i), 50_000):  # chunks keep memory flat
            a, b = i[k:k + 50_000], j[k:k + 50_000]
            lineish[k:k + 50_000] = shapely.length(shapely.intersection(bnd[a], bnd[b]))
            overlap[k:k + 50_000] = shapely.overlaps(wm[a], wm[b]) | shapely.contains(wm[a], wm[b]) | shapely.contains(wm[b], wm[a])
        ok = (lineish > 0) | overlap
        add_edge("adjacent_to", edges(w["id"].values[i[ok]], w["id"].values[j[ok]], "field", "field",
                                      "built:polygons share part of their boundary (same year)",
                                      shared_m=np.round(lineish[ok], 1)))
        deg = np.bincount(np.r_[i[ok], j[ok]], minlength=len(w))
        rep.append(f"field adjacency {yr}: {int(ok.sum()):,} pairs; median neighbours {np.median(deg):.0f}; "
                   f"fields with none {np.mean(deg == 0):.1%}")
        if prev is not None:  # edge 10: each field of the newer year -> the field of this year at the same place
            ny, nids, nm, narea = prev
            t = largest_share(np.arange(len(nids)), nm, np.arange(len(w)), wm)
            a, b = t["a"].values.astype(int), t["b"].values.astype(int)
            inter, area_old = t["inter"].values, shapely.area(wm)[b]
            same = shapely.equals(nm[a], wm[b])
            add_edge("previous_year", edges(nids[a], w["id"].values[b], "field", "field",
                                            "built:field of the earlier year holding the largest share of this field's area",
                                            share_new=np.round(t["share"].values, 4),
                                            share_old=np.round(inter / np.maximum(area_old, 1e-9), 4),
                                            iou=np.round(inter / np.maximum(narea[a] + area_old - inter, 1e-9), 4),
                                            same_shape=same, year_new=[ny] * len(a), year_old=[yr] * len(a)))
            rep.append(f"previous_year {ny} -> {yr}: {len(a):,} of {len(nids):,} fields matched; identical shape "
                       f"{same.mean():.1%}; IoU >= 0.9 {(t['inter'].values / np.maximum(narea[a] + area_old - inter, 1e-9) >= 0.9).mean():.1%}")
        prev = (yr, w["id"].values, wm, shapely.area(wm))
    N["field"] = pd.concat(fields, ignore_index=True)

    log("diversion points ...")
    # ---- DiversionPoint (edge 9) -------------------------------------------------------------
    pod = gpd.read_parquet(R / "utah" / "points_of_diversion.parquet")
    pod = pod[pod["USES"].str.contains("I", na=False)].drop(columns=[c for c in POD_DROP if c in pod])
    pm = pod.geometry.to_crs(AREA_CRS).values
    i, j = shapely.STRtree(cm).query(pm, predicate="intersects")
    hit = pd.DataFrame({"p": pod["OBJECTID"].values[i], "c": cat_ids[j]}).sort_values(["p", "c"]).drop_duplicates("p")
    pod = pod[pod["OBJECTID"].isin(hit["p"])].reset_index(drop=True)
    pod.insert(0, "id", "diversion_point:" + pod["OBJECTID"].astype(str))
    N["diversion_point"] = with_point(pod)
    add_edge("contains", edges("catchment:" + hit["c"].astype(str), "diversion_point:" + hit["p"].astype(str),
                               "catchment", "diversion_point", "built:point inside the catchment polygon"))
    rep.append(f"diversion points (USES has I): {len(pod):,}; by TYPE: "
               + ", ".join(f"{k} {v:,}" for k, v in pod["TYPE"].value_counts().items()))

    log("write ...")
    # ---- write -------------------------------------------------------------------------------
    counts = {}
    for t, g in N.items():
        g = g.to_crs(4326)
        g.to_parquet(out / "nodes" / f"{t}.parquet")
        counts[f"node {t}"] = len(g)
    for rel, parts in E.items():
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(out / "edges" / f"{rel}.parquet")
        for (a, b), n in df.groupby(["src_type", "dst_type"]).size().items():
            counts[f"edge {a} -{rel}-> {b}"] = int(n)
    secs = time.time() - t0
    (out / "graph_meta.json").write_text(json.dumps({"huc": args.huc, "state": args.state, "huc4": huc4s, "counts": counts,
                                                     "seconds": round(secs, 1)}, indent=2))
    lines = [f"# Utah simple hydrology graph ({label})", "", "| item | count |", "|---|---:|"]
    lines += [f"| {k} | {v:,} |" for k, v in counts.items()]
    lines += ["", "## Notes"] + [f"- {r}" for r in rep]
    (out / "graph_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"wrote {out} in {secs:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
