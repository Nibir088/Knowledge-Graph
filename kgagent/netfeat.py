"""Network features: one row per agricultural field-year, from the graph only (NO label of any field is read).

Groups (every feature says how it is reached in the graph; distances in EPSG:5070 metres, from the field's
representative point; "active" diversion point = STATUS not in context.INACTIVE and TYPE not "Abandonded Well")

  shape        the field polygon: log acres, perimeter, compactness = 4 pi area / perimeter^2, elongation = long /
               short side of the minimum rotated rectangle, number of parts
  adjacency    Field -adjacent_to- Field (same year), no labels: log number of neighbours, share of the perimeter
               shared with other fields
  water_right  PlaceOfUse -covers-> Field (share of the field), WaterRight -used_on-> PlaceOfUse,
               DiversionPoint -under_right-> WaterRight (active points):
               covered share, number of places of use, their source (Hydrographic Survey / ProofMap / none),
               log number of rights, earliest / latest priority year, type of right (decree, application,
               underground claim, company shares, diligence claim), uses besides irrigation (stock, domestic,
               municipal, other), water duty = sum of the right's active CFS (and ACFT) / acres of all its places
               of use (max over the field's rights, log), log number of active points by type (surface, well,
               spring, drain, rediversion)
  diversion    distance to the nearest active point of the field's own rights; to the nearest active well and the
               nearest active surface point (any right); log number of active points within 1 km
  canal        DeliveryArea -covers-> Field (share), number and log area of the delivery areas; canal length from
               the canal head to the area: shortest path over NetworkNode -flows_to-> NetworkNode (length_m), from
               the nodes a DiversionPoint -diverts_into-> to the NetworkNode -delivers_to-> DeliveryArea; the last
               line is piped; its RelativeSize
  hydro        Catchment -contains-> Field: max / min elevation, slope, stream order, log drainage area, log mean
               annual flow (QAMA), runoff, mean annual rain and temperature; distance to the nearest flowline and its
               stream order; distance to the nearest lake / reservoir and to the nearest swamp / marsh waterbody
  supply_year  the field's YEAR (water supply only, never a label): catchment water-year rain and its ratio to the
               catchment's mean over the years present, last year's ratio; the 3 nearest SNOTEL stations: mean
               April-1 snow / median, mean water-year precipitation / station mean; the 3 nearest reservoirs: mean
               March and September storage / capacity, March storage / average; the 3 nearest stream gauges:
               mean acre-feet this year / gauge mean; junior x dry = (earliest priority year - 1900) / 100 x
               (1 - snow ratio) and x (1 - rain ratio)
  season       only when <graph>/features/season_fields_<year>.parquet exist (scripts/field_season.py): the field's
               own monthly ET (OpenET, mm) and NDVI (Sentinel-2) of the SAME year, April..October; ET total, share
               of ET in the last 3 months; NDVI peak, peak month, peak - lowest, mean, last 2 months / peak,
               number of month-to-month drops > 0.15 (cuts, harvest), number of months with NDVI > 0.5.
               Satellite measurements, not labels. Note: AlphaEarth is itself learned from a year of satellite
               images, so part of this is already inside it; ET (thermal) is the newer part.
A missing value is filled with the column median and gets a 0/1 column <name>_na.
writes <out>/netfeat.parquet (id, year, features) and <out>/netfeat_groups.json (group -> columns)
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from .context import INACTIVE, SURFACE, WELL, edges, priority_year

CRS = 5070
RIGHT_TYPES = {"decree": ("Decree", "Adjudication Decree"),
               "application": ("Application To Appropriate", "Fixed-Time Application"),
               "underground_claim": ("Underground Water Claim",), "company_shares": ("Water Company Shares",),
               "diligence_claim": ("Diligence Claim",)}
POINT_TYPES = {"surface": ("Surface",), "well": ("Underground",), "spring": ("Spring",), "drain": ("Drain",),
               "rediversion": ("Rediversion", "Point to Point")}


def gnodes(graph: Path, t: str, cols, geo=True):
    p = graph / "nodes" / f"{t}.parquet"
    if not p.exists():
        return None
    names = pq.read_schema(p).names
    cols = [c for c in cols if c in names]
    if geo and "geometry" in names:
        return gpd.read_parquet(p, columns=cols + ["geometry"] if "geometry" not in cols else cols).to_crs(CRS)
    return pd.read_parquet(p, columns=cols)


def nearest(pts: gpd.GeoSeries, other: gpd.GeoDataFrame, k=1, max_m=None):
    """distance (m) to the nearest feature of `other` and its row (k=1); for k > 1: rows and distances, k columns."""
    if other is None or not len(other):
        return np.full((len(pts), k), np.nan), np.full((len(pts), k), -1)
    tree = shapely.STRtree(other.geometry.values)
    if k == 1:
        idx, dist = tree.query_nearest(pts.values, return_distance=True, all_matches=False, max_distance=max_m)
        d = np.full(len(pts), np.nan)
        r = np.full(len(pts), -1)
        d[idx[0]], r[idx[0]] = dist, idx[1]
        return d[:, None], r[:, None]
    # k nearest points: exact on point coordinates (stations are few)
    a = np.c_[shapely.get_x(pts.values), shapely.get_y(pts.values)]
    b = np.c_[shapely.get_x(shapely.centroid(other.geometry.values)), shapely.get_y(shapely.centroid(other.geometry.values))]
    k = min(k, len(b))
    D = np.empty((len(a), k))
    R = np.empty((len(a), k), int)
    for i in range(0, len(a), 20000):
        dd = np.hypot(a[i:i + 20000, None, 0] - b[None, :, 0], a[i:i + 20000, None, 1] - b[None, :, 1])
        r = np.argsort(dd, 1)[:, :k]
        R[i:i + 20000], D[i:i + 20000] = r, np.take_along_axis(dd, r, 1)
    return D, R


def shape_features(f: gpd.GeoDataFrame) -> pd.DataFrame:
    g = f.geometry
    area, per = g.area.values, g.length.values
    rect = shapely.oriented_envelope(g.values)
    c = shapely.get_coordinates(rect, return_index=True)
    xy, ix = c[0], c[1]
    first = np.r_[0, np.flatnonzero(np.diff(ix)) + 1]
    ok = (np.diff(np.r_[first, len(ix)]) >= 4)
    a = np.full(len(f), np.nan)
    b = np.full(len(f), np.nan)
    fi = first[ok]
    a[ix[fi]] = np.hypot(*(xy[fi + 1] - xy[fi]).T)
    b[ix[fi]] = np.hypot(*(xy[fi + 2] - xy[fi + 1]).T)
    return pd.DataFrame({"log_acres": np.log1p(area / 4046.8564), "perimeter_km": per / 1000,
                         "compactness": 4 * np.pi * area / np.maximum(per, 1e-9) ** 2,
                         "elongation": np.fmax(a, b) / np.maximum(np.fmin(a, b), 1e-9),
                         "parts": shapely.get_num_geometries(g.values).astype(float)}, index=f.index)


def canal_lengths(graph: Path):
    """shortest canal length (m) from a canal head (a node some diversion point diverts into) to every node."""
    lines = edges(graph, "flows_to", "network_node", "network_node", cols=("length_m", "Lining", "RelativeSize"))
    heads = set(edges(graph, "diverts_into", "diversion_point", "network_node")["dst"])
    adj = {}
    for s, d, L in zip(lines["src"], lines["dst"], lines["length_m"].fillna(0).values if "length_m" in lines else
                       np.zeros(len(lines))):
        adj.setdefault(s, []).append((d, float(L)))
    dist = {h: 0.0 for h in heads}
    pq_ = [(0.0, h) for h in heads]
    heapq.heapify(pq_)
    while pq_:
        dv, v = heapq.heappop(pq_)
        if dv > dist.get(v, np.inf):
            continue
        for w, L in adj.get(v, ()):
            nd = dv + L
            if nd < dist.get(w, np.inf):
                dist[w] = nd
                heapq.heappush(pq_, (nd, w))
    last = lines.assign(piped=lines["Lining"].fillna("").astype(str).str.contains("Pipe", case=False)
                        if "Lining" in lines else False).groupby("dst").agg(
        piped=("piped", "max"), size=("RelativeSize", "max") if "RelativeSize" in lines else ("piped", "size"))
    return pd.Series(dist), last


def build_netfeat(graph, out, log=print) -> Path:
    graph, out = Path(graph), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = gnodes(graph, "field", ["id", "year", "Landuse"])
    f = f[f["Landuse"] == "Agricultural"].drop(columns="Landuse").reset_index(drop=True)
    f["geometry"] = shapely.make_valid(f.geometry.values)
    pts = gpd.GeoSeries(shapely.point_on_surface(f.geometry.values), crs=CRS)
    N = len(f)
    row = pd.Series(np.arange(N), index=f["id"].values)
    years = f["year"].values
    X, groups = {}, {}
    log(f"[netfeat] {N:,} agricultural field-years")

    def add(group, name, v):
        X[name] = np.asarray(v, float)
        groups.setdefault(group, []).append(name)

    # ---- shape
    for c, v in shape_features(f).items():
        add("shape", c, v.values)
    # ---- adjacency (no labels)
    a = edges(graph, "adjacent_to", "field", "field", cols=("shared_m",))
    a = a[a["src"].isin(row.index) & a["dst"].isin(row.index)]
    s, d = row.loc[a["src"]].values, row.loc[a["dst"]].values
    sm = a["shared_m"].fillna(0).values if "shared_m" in a else np.zeros(len(a))
    nn = np.bincount(np.r_[s, d], minlength=N)
    shared = np.bincount(np.r_[s, d], weights=np.r_[sm, sm], minlength=N)
    add("adjacency", "log_neighbours", np.log1p(nn))
    add("adjacency", "shared_perimeter", np.clip(shared / np.maximum(f.geometry.length.values, 1), 0, 1))
    log("[netfeat] shape, adjacency")

    # ---- water rights through places of use
    cov = edges(graph, "covers", "place_of_use", "field", cols=("share",))
    cov = cov[cov["dst"].isin(row.index)].rename(columns={"src": "pou", "dst": "id"})
    pou = gnodes(graph, "place_of_use", ["id", "SOURCE", "ACRES", "WRNUMS"], geo=False).rename(columns={"id": "pou"})
    src = pou["SOURCE"].fillna("").astype(str) if "SOURCE" in pou else pd.Series("", index=pou.index)
    pou["src_hydro"] = src.str.contains("Hydr", case=False)
    pou["src_proof"] = src.str.contains("Proof", case=False)
    pou["src_none"] = src.str.strip().eq("")
    fp = cov.merge(pou, on="pou", how="left")
    r = row.loc[fp["id"]].values
    g = fp.assign(r=r).groupby("r").agg(share=("share", "max"), n=("pou", "nunique"), hydro=("src_hydro", "max"),
                                        proof=("src_proof", "max"), none=("src_none", "max"))
    for name, col in (("pou_share", "share"), ("pou_n", "n"), ("pou_src_hydro", "hydro"), ("pou_src_proof", "proof"),
                      ("pou_src_none", "none")):
        v = np.zeros(N)
        v[g.index.values] = g[col].astype(float).values
        add("water_right", name if name != "pou_n" else "log_pou_n", v if name != "pou_n" else np.log1p(v))

    uo = edges(graph, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
    dp = gnodes(graph, "diversion_point", ["id", "STATUS", "TYPE", "TYPE_OF_RIGHT", "USES", "PRIORITY", "CFS", "ACFT"])
    dp["active"] = ~dp["STATUS"].fillna("").isin(INACTIVE) & (dp["TYPE"] != "Abandonded Well")
    dp["prio"] = dp["PRIORITY"].map(priority_year)
    ur = edges(graph, "under_right", "diversion_point", "water_right").rename(columns={"src": "point", "dst": "right"})
    rp = ur.merge(dp.drop(columns="geometry").rename(columns={"id": "point"}), on="point")
    act = rp[rp["active"]]
    uses = act["USES"].fillna("").astype(str)
    rights = act.assign(**{f"t_{k}": act["TYPE_OF_RIGHT"].isin(v) for k, v in RIGHT_TYPES.items()},
                        **{f"p_{k}": act["TYPE"].isin(v) for k, v in POINT_TYPES.items()},
                        u_stock=uses.str.contains("S"), u_dom=uses.str.contains("D"), u_mun=uses.str.contains("M"),
                        u_other=uses.str.contains("O"),
                        cfs=act["CFS"].clip(lower=0), acft=act["ACFT"].clip(lower=0)).groupby("right").agg(
        prio=("prio", "min"), cfs=("cfs", "sum"), acft=("acft", "sum"),
        **{f"t_{k}": (f"t_{k}", "max") for k in RIGHT_TYPES}, **{f"p_{k}": (f"p_{k}", "sum") for k in POINT_TYPES},
        u_stock=("u_stock", "max"), u_dom=("u_dom", "max"), u_mun=("u_mun", "max"), u_other=("u_other", "max"))
    acres = uo.merge(pou[["pou", "ACRES"]], on="pou", how="left").groupby("right")["ACRES"].sum() \
        if "ACRES" in pou else pd.Series(dtype=float)
    rights["duty_cfs"] = rights["cfs"] / acres.reindex(rights.index).replace(0, np.nan)
    rights["duty_acft"] = rights["acft"] / acres.reindex(rights.index).replace(0, np.nan)
    fr = cov[["pou", "id"]].merge(uo, on="pou").merge(rights, left_on="right", right_index=True)
    fr["r"] = row.loc[fr["id"]].values
    agg = {"n_rights": ("right", "nunique"), "prio_min": ("prio", "min"), "prio_max": ("prio", "max"),
           "duty_cfs": ("duty_cfs", "max"), "duty_acft": ("duty_acft", "max"),
           **{f"t_{k}": (f"t_{k}", "max") for k in RIGHT_TYPES}, **{f"p_{k}": (f"p_{k}", "sum") for k in POINT_TYPES},
           **{u: (u, "max") for u in ("u_stock", "u_dom", "u_mun", "u_other")}}
    G = fr.groupby("r").agg(**agg)
    full = G.reindex(np.arange(N))
    add("water_right", "log_n_rights", np.log1p(full["n_rights"].fillna(0)))
    add("water_right", "prio_min_year", full["prio_min"])                     # NaN -> median + _na flag
    add("water_right", "prio_max_year", full["prio_max"])
    add("water_right", "log_duty_cfs_per_acre", np.log1p(full["duty_cfs"] * 1000))
    add("water_right", "log_duty_acft_per_acre", np.log1p(full["duty_acft"]))
    for k in RIGHT_TYPES:
        add("water_right", f"right_{k}", full[f"t_{k}"].fillna(False).astype(float))
    for k in POINT_TYPES:
        add("water_right", f"log_points_{k}", np.log1p(full[f"p_{k}"].fillna(0)))
    for u in ("u_stock", "u_dom", "u_mun", "u_other"):
        add("water_right", f"use_{u[2:]}", full[u].fillna(False).astype(float))
    log(f"[netfeat] water rights: {G.shape[0]:,} field-years reach an active right")

    # ---- diversion distances
    adp = dp[dp["active"]].reset_index(drop=True)
    own = fr[["r", "right"]].drop_duplicates().merge(ur, on="right")
    own = own[own["point"].isin(set(adp["id"]))]
    pg = adp.set_index("id").geometry
    dmin = np.full(N, np.nan)
    if len(own):
        dd = shapely.distance(pts.values[own["r"].values], pg.loc[own["point"]].values)
        dmin_s = pd.Series(dd).groupby(own["r"].values).min()
        dmin[dmin_s.index.values] = dmin_s.values
    add("diversion", "log_km_own_point", np.log1p(dmin / 1000))
    for k, types in (("well", POINT_TYPES["well"]), ("surface", POINT_TYPES["surface"])):
        D, _ = nearest(pts, adp[adp["TYPE"].isin(types)])
        add("diversion", f"log_km_nearest_{k}", np.log1p(D[:, 0] / 1000))
    tree = shapely.STRtree(adp.geometry.values)
    q = tree.query(pts.values, predicate="dwithin", distance=1000)
    add("diversion", "log_points_1km", np.log1p(np.bincount(q[0], minlength=N)))
    log("[netfeat] diversion distances")

    # ---- canals
    dcov = edges(graph, "covers", "delivery_area", "field", cols=("share",))
    dcov = dcov[dcov["dst"].isin(row.index)]
    da = gnodes(graph, "delivery_area", ["id"])
    da_km2 = pd.Series(da.geometry.area.values / 1e6, index=da["id"].values) if da is not None else pd.Series(dtype=float)
    dist, last = canal_lengths(graph)
    dl = edges(graph, "delivers_to", "network_node", "delivery_area").rename(columns={"src": "node", "dst": "area"})
    dl = dl.assign(km=dl["node"].map(dist) / 1000, piped=dl["node"].map(last["piped"]).astype(float),
                   size=dl["node"].map(last["size"]).astype(float))
    per_area = dl.groupby("area").agg(km=("km", "min"), piped=("piped", "max"), size=("size", "max"))
    dc = dcov.assign(r=row.loc[dcov["dst"]].values, km2=dcov["src"].map(da_km2)).merge(
        per_area, left_on="src", right_index=True, how="left")
    C = dc.groupby("r").agg(share=("share", "max"), n=("src", "nunique"), km2=("km2", "max"), km=("km", "min"),
                            piped=("piped", "max"), size=("size", "max")).reindex(np.arange(N))
    add("canal", "delivery_share", C["share"].fillna(0))
    add("canal", "log_delivery_n", np.log1p(C["n"].fillna(0)))
    add("canal", "log_delivery_km2", np.log1p(C["km2"].fillna(0)))
    add("canal", "log_canal_km", np.log1p(C["km"]))
    add("canal", "last_line_piped", C["piped"])
    add("canal", "log_last_line_size", np.log1p(C["size"].clip(lower=0)))
    log("[netfeat] canals")

    # ---- hydrography
    cf = edges(graph, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
    cat_id = f["id"].map(cf).values
    ccols = ["id", "MaxElevSmo", "MinElevSmo", "Slope", "StreamOrde", "TotDASqKm", "QAMA", "RunOffMA", "precip_mm_yr",
             "temp_c_yr"]
    cat = gnodes(graph, "catchment", ccols + [f"ppt_wy_mm_{y}" for y in range(2000, 2031)], geo=False).set_index("id")
    cc = cat.reindex(cat_id)
    for c, name, tf in (("MaxElevSmo", "max_elev_m", lambda v: v / 100), ("MinElevSmo", "min_elev_m", lambda v: v / 100),
                        ("Slope", "slope", lambda v: v.clip(lower=0)), ("StreamOrde", "stream_order", lambda v: v),
                        ("TotDASqKm", "log_drainage_km2", lambda v: np.log1p(v.clip(lower=0))),
                        ("QAMA", "log_mean_flow_cfs", lambda v: np.log1p(v.clip(lower=0))),
                        ("RunOffMA", "runoff_mm", lambda v: v), ("precip_mm_yr", "rain_mm_yr", lambda v: v),
                        ("temp_c_yr", "temp_c_yr", lambda v: v)):
        if c in cc:
            add("hydro", name, tf(cc[c]).values)
    fl = gnodes(graph, "flowline", ["id", "StreamOrde"])
    D, R = nearest(pts, fl)
    add("hydro", "log_km_flowline", np.log1p(D[:, 0] / 1000))
    order = np.full(N, np.nan)
    if fl is not None and "StreamOrde" in fl:
        ok = R[:, 0] >= 0
        order[ok] = fl["StreamOrde"].values[R[ok, 0]]
    add("hydro", "nearest_flowline_order", order)
    wb = gnodes(graph, "waterbody", ["id", "ftype_name"])
    if wb is not None:
        for k, types in (("lake", ("LakePond", "Reservoir")), ("marsh", ("SwampMarsh",))):
            D, _ = nearest(pts, wb[wb["ftype_name"].isin(types)])
            add("hydro", f"log_km_{k}", np.log1p(D[:, 0] / 1000))
    log("[netfeat] hydrography")

    # ---- this year's water supply
    wy = [c for c in cat.columns if c.startswith("ppt_wy_mm_")]
    rain, rain_prev = np.full(N, np.nan), np.full(N, np.nan)
    if wy:
        mean = cat[wy].mean(1)
        for y in np.unique(years):
            m = years == y
            for col, tgt in ((f"ppt_wy_mm_{y}", rain), (f"ppt_wy_mm_{y - 1}", rain_prev)):
                if col in cat:
                    tgt[m] = (cat[col] / mean).reindex(cat_id[m]).values
        add("supply_year", "rain_wy_ratio", rain)
        add("supply_year", "rain_wy_ratio_prev", rain_prev)
    snow = np.full(N, np.nan)
    st = gnodes(graph, "snotel_station", ["id", "swe_apr1_median_in"] +
                [f"{k}_{y}" for k in ("swe_apr1_in", "prec_wy_in") for y in range(2000, 2031)])
    if st is not None and len(st):
        D, R = nearest(pts, st, k=3)
        pw = [c for c in st.columns if c.startswith("prec_wy_in_")]
        pmean = st[pw].mean(1).values if pw else None
        prec = np.full(N, np.nan)
        for y in np.unique(years):
            m = years == y
            if f"swe_apr1_in_{y}" in st and "swe_apr1_median_in" in st:
                v = (st[f"swe_apr1_in_{y}"] / st["swe_apr1_median_in"].replace(0, np.nan)).values
                snow[m] = np.nanmean(v[R[m]], 1)
            if f"prec_wy_in_{y}" in st and pmean is not None:
                v = st[f"prec_wy_in_{y}"].values / np.where(pmean > 0, pmean, np.nan)
                prec[m] = np.nanmean(v[R[m]], 1)
        add("supply_year", "snow_apr1_ratio", snow)
        add("supply_year", "snotel_prec_ratio", prec)
        add("supply_year", "log_km_snotel", np.log1p(D[:, 0] / 1000))
    rs = gnodes(graph, "reservoir_station", ["id", "capacity", "storage_mar_avg_acft"] +
                [f"storage_{s}_acft_{y}" for s in ("mar", "sep") for y in range(2000, 2031)])
    if rs is not None and len(rs):
        D, R = nearest(pts, rs, k=3)
        out_ = {k: np.full(N, np.nan) for k in ("mar_full", "sep_full", "mar_vs_avg")}
        cap = rs["capacity"].replace(0, np.nan).values if "capacity" in rs else np.full(len(rs), np.nan)
        for y in np.unique(years):
            m = years == y
            for k, col, den in (("mar_full", f"storage_mar_acft_{y}", cap), ("sep_full", f"storage_sep_acft_{y}", cap),
                                ("mar_vs_avg", f"storage_mar_acft_{y}",
                                 rs["storage_mar_avg_acft"].replace(0, np.nan).values if "storage_mar_avg_acft" in rs
                                 else np.full(len(rs), np.nan))):
                if col in rs:
                    out_[k][m] = np.nanmean((rs[col].values / den)[R[m]], 1)
        for k, v in out_.items():
            add("supply_year", f"reservoir_{k}", v)
    gg = gnodes(graph, "stream_gauge", ["id"] + [f"acre_ft_{y}" for y in range(2000, 2031)])
    if gg is not None and len(gg):
        D, R = nearest(pts, gg, k=3)
        af = [c for c in gg.columns if c.startswith("acre_ft_")]
        gm = gg[af].mean(1).replace(0, np.nan).values
        flow = np.full(N, np.nan)
        for y in np.unique(years):
            m = years == y
            if f"acre_ft_{y}" in gg:
                flow[m] = np.nanmean((gg[f"acre_ft_{y}"].values / gm)[R[m]], 1)
        add("supply_year", "gauge_flow_ratio", flow)
    junior = (X["prio_min_year"] - 1900) / 100
    add("supply_year", "junior_x_low_snow", junior * (1 - np.nan_to_num(snow, nan=1.0)))
    add("supply_year", "junior_x_low_rain", junior * (1 - np.nan_to_num(rain, nan=1.0)))
    log("[netfeat] supply of the year")

    # ---- season of the field (scripts/field_season.py: monthly OpenET ET and Sentinel-2 NDVI, same year)
    sp = sorted((graph / "features").glob("season_fields_*.parquet"))
    if sp:
        S = pd.concat([pd.read_parquet(p) for p in sp], ignore_index=True).drop_duplicates("field").set_index("field")
        S = S.reindex(f["id"].values)
        et = sorted(c for c in S.columns if c.startswith("et_m"))
        nd = sorted(c for c in S.columns if c.startswith("ndvi_m"))
        for c in et + nd:
            add("season", c, S[c].values)
        if et:
            E = S[et].values.astype(float)
            add("season", "et_total", np.where(np.isnan(E).all(1), np.nan, np.nansum(E, 1)))
            add("season", "et_late_share", np.nansum(E[:, -3:], 1) / np.where(np.nansum(E, 1) > 0, np.nansum(E, 1), np.nan))
        if nd:
            V = S[nd].values.astype(float)
            ok = ~np.isnan(V).all(1)
            peak = np.full(N, np.nan)
            peak[ok] = np.nanmax(V[ok], 1)
            month = np.full(N, np.nan)
            month[ok] = np.array([int(c[-2:]) for c in nd])[np.nanargmax(V[ok], 1)]
            low = np.full(N, np.nan)
            low[ok] = np.nanmin(V[ok], 1)
            add("season", "ndvi_peak", peak)
            add("season", "ndvi_peak_month", month)
            add("season", "ndvi_amplitude", peak - low)
            add("season", "ndvi_mean", np.where(ok, np.nanmean(np.where(ok[:, None], V, 0), 1), np.nan))
            add("season", "ndvi_late_vs_peak", np.nanmean(V[:, -2:], 1) / np.where(peak > 0, peak, np.nan))
            dv = np.diff(V, axis=1)
            add("season", "ndvi_drops", np.where(ok, (dv < -0.15).sum(1), np.nan))   # cuts / harvest / dry-down
            add("season", "ndvi_months_green", np.where(ok, (V > 0.5).sum(1), np.nan))
        log(f"[netfeat] season: {len(et)} ET months, {len(nd)} NDVI months, "
            f"{int(S[et + nd].notna().any(axis=1).sum()):,} of {N:,} field-years have a value")
    else:
        log("[netfeat] season: no <graph>/features/season_fields_*.parquet (run scripts/field_season.py), group skipped")

    # ---- missing values: median + flag
    T = pd.DataFrame(X)
    for c in list(T.columns):
        v = T[c].replace([np.inf, -np.inf], np.nan)
        if v.isna().any():
            g_ = next(k for k, cols in groups.items() if c in cols)
            T[f"{c}_na"] = v.isna().astype(float)
            groups[g_].append(f"{c}_na")
            v = v.fillna(v.median() if v.notna().any() else 0.0)
        T[c] = v.astype(np.float32)
    T.insert(0, "year", years)
    T.insert(0, "id", f["id"].values)
    p = out / "netfeat.parquet"
    T.to_parquet(p, index=False)
    (out / "netfeat_groups.json").write_text(json.dumps(groups, indent=1))
    log(f"[netfeat] {p}: {T.shape[1] - 2} features in {len(groups)} groups: " +
        ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    return p
