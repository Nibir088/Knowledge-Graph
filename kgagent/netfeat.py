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
  climate      Catchment yearly attributes (from the graph): water-year and growing-season precipitation,
               growing-season mean temperature and reference ET (attach_yearly.py): the catchment's normal (mean over
               the years present) and, for the field's year and the 2 years before (lag 0 / 1 / 2), the ratio to the
               normal (temperature: difference in deg C)
  season       the field's own monthly ET (OpenET, mm) and NDVI (Sentinel-2), April..October of the SAME year, read
               from the Field nodes (attach_yearly.py; else <graph>/features/season_fields_*.parquet): ET total, share
               in the last 3 months; NDVI peak, peak month, peak - lowest, mean, last 2 months / peak, drops > 0.15
               (cuts, harvest), months > 0.5; and the same field in EARLIER years (previous_year edges): ET total and
               NDVI peak last year and their mean over all earlier years. Satellite measurements, not labels.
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

    # ---- climate of the place and of the year (Catchment yearly attributes; attach_yearly.py adds the gs ones)
    yrs = range(2000, 2031)
    stems = {"ppt_wy": "ppt_wy_mm", "ppt_gs": "ppt_gs_mm", "tmean_gs": "tmean_gs_c", "eto_gs": "eto_gs_mm"}
    clim = gnodes(graph, "catchment", ["id"] + [f"{s_}_{y}" for s_ in stems.values() for y in yrs], geo=False)
    if clim is not None:
        clim = clim.set_index("id")
        for short, stem in stems.items():
            cols = [c for c in clim.columns if c.startswith(stem + "_")]
            if not cols:
                continue
            normal = clim[cols].mean(1)
            add("climate", f"{short}_normal", normal.reindex(cat_id).values)
            for lag in (0, 1, 2):
                v = np.full(N, np.nan)
                for y in np.unique(years):
                    m = years == y
                    col = f"{stem}_{y - lag}"
                    if col in clim:
                        x = clim[col].reindex(cat_id[m])
                        nm = normal.reindex(cat_id[m]).values
                        v[m] = (x.values - nm) if stem == "tmean_gs_c" else x.values / np.where(nm > 0, nm, np.nan)
                add("climate", f"{short}_{'anom' if stem == 'tmean_gs_c' else 'ratio'}_lag{lag}", v)
        log("[netfeat] climate: " + ", ".join(c for c in groups.get("climate", [])))

    # ---- season of the field: its own monthly ET (OpenET) and NDVI (Sentinel-2), this year and EARLIER years of the
    # same field (previous_year edges). Read from the Field nodes (attach_yearly.py); else from
    # <graph>/features/season_fields_*.parquet (field_season.py)
    fcols = [c for c in pq.read_schema(graph / "nodes" / "field.parquet").names if c.startswith(("et_m", "ndvi_m"))]
    if fcols:
        S = pd.read_parquet(graph / "nodes" / "field.parquet", columns=["id"] + fcols).drop_duplicates("id").set_index("id")
        src = "Field nodes"
    else:
        sp = sorted((graph / "features").glob("season_fields_*.parquet"))
        S = (pd.concat([pd.read_parquet(p_) for p_ in sp], ignore_index=True).drop_duplicates("field").set_index("field")
             if sp else None)
        src = "features/season_fields_*.parquet"
    if S is not None:
        et = sorted(c for c in S.columns if c.startswith("et_m"))
        nd = sorted(c for c in S.columns if c.startswith("ndvi_m"))
        summ = pd.DataFrame(index=S.index)
        if et:
            E = S[et].values.astype(float)
            summ["et_total"] = np.where(np.isnan(E).all(1), np.nan, np.nansum(E, 1))
            tot = np.nansum(E, 1)
            summ["et_late_share"] = np.nansum(E[:, -3:], 1) / np.where(tot > 0, tot, np.nan)
        if nd:
            V = S[nd].values.astype(float)
            ok = ~np.isnan(V).all(1)
            Vf = np.where(np.isnan(V), -np.inf, V)
            peak = np.where(ok, Vf.max(1), np.nan)
            low = np.where(ok, np.where(np.isnan(V), np.inf, V).min(1), np.nan)
            summ["ndvi_peak"] = peak
            summ["ndvi_peak_month"] = np.where(ok, np.array([int(c[-2:]) for c in nd])[Vf.argmax(1)], np.nan)
            summ["ndvi_amplitude"] = peak - low
            summ["ndvi_mean"] = np.where(ok, np.nanmean(np.where(np.isnan(V), np.nan, V), 1), np.nan)
            summ["ndvi_late_vs_peak"] = np.nanmean(V[:, -2:], 1) / np.where(peak > 0, peak, np.nan)
            summ["ndvi_drops"] = np.where(ok, (np.diff(V, axis=1) < -0.15).sum(1), np.nan)   # cuts, harvest, dry-down
            summ["ndvi_months_green"] = np.where(ok, (V > 0.5).sum(1), np.nan)
        cur = S.reindex(f["id"].values)
        for c in et + nd:
            add("season", c, cur[c].values)
        for c in summ.columns:
            add("season", c, summ[c].reindex(f["id"].values).values)
        # the same field in earlier years
        prev = edges(graph, "previous_year", "field", "field").drop_duplicates("src").set_index("src")["dst"]
        chain = pd.Series(f["id"].values)
        hist = {c: [] for c in ("et_total", "ndvi_peak") if c in summ}
        for lag in range(1, 31):
            chain = chain.map(prev)
            if chain.notna().sum() == 0:
                break
            for c in hist:
                hist[c].append(summ[c].reindex(chain.values).values)
        for c, vals in hist.items():
            if vals:
                add("season", f"{c}_lag1", vals[0])
                with np.errstate(all="ignore"):
                    add("season", f"{c}_earlier_mean", np.nanmean(np.vstack(vals), 0))
        log(f"[netfeat] season ({src}): {len(et)} ET months, {len(nd)} NDVI months, this year for "
            f"{int(cur[et + nd].notna().any(axis=1).sum()):,} of {N:,} field-years; earlier years: {len(hist.get('et_total', []))}")
    else:
        log("[netfeat] season: no et_m / ndvi_m on Field nodes and no features/season_fields_*.parquet, group skipped")

    # ---- missing values: median + flag
    out_cols = {"id": f["id"].values, "year": years}
    flags = {}
    for c in list(X):
        v = pd.Series(X[c]).replace([np.inf, -np.inf], np.nan)
        if v.isna().any():
            g_ = next(k for k, cols in groups.items() if c in cols)
            flags[f"{c}_na"] = v.isna().astype(np.float32).values
            groups[g_].append(f"{c}_na")
            v = v.fillna(v.median() if v.notna().any() else 0.0)
        out_cols[c] = v.astype(np.float32).values
    T = pd.DataFrame({**out_cols, **flags})       # built at once (no fragmented frame)
    p = out / "netfeat.parquet"
    T.to_parquet(p, index=False)
    (out / "netfeat_groups.json").write_text(json.dumps(groups, indent=1))
    log(f"[netfeat] {p}: {T.shape[1] - 2} features in {len(groups)} groups: " +
        ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    return p
