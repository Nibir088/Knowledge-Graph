#!/usr/bin/env python3
"""Yearly water supply for Utah: precipitation grids, SNOTEL snow, reservoir storage, USGS streamflow.

    python scripts/download_water_supply.py precip    --out $R/supply --ee-project <your-gcp-project>
    python scripts/download_water_supply.py climate   --out $R/supply --ee-project <your-gcp-project>
    python scripts/download_water_supply.py snotel    --out $R/supply
    python scripts/download_water_supply.py reservoir --out $R/supply
    python scripts/download_water_supply.py usgs      --out $R/supply
    python scripts/download_water_supply.py all       --out $R/supply --ee-project <project>
    --years 2021 2022 2023 2024 2025 (default). A "water year" y runs from 1 Oct y-1 to 30 Sep y.

build_utah_simple.py reads <out> when it is <raw>/supply and attaches it to the graph.

SOURCES AND OUTPUT (<out>/...)
  precip     Earth Engine, gridMET daily precipitation (IDAHO_EPSCOR/GRIDMET, band pr, mm, ~4 km).
             --dataset daymet: Daymet V4 (NASA/ORNL/DAYMET_V4, prcp, mm, 1 km). One GeoTIFF per year on the
             dataset's own grid over Utah (no resampling):
               precip/<dataset>_cal_<y>.tif   sum of 1 Jan - 31 Dec y
               precip/<dataset>_wy_<y>.tif    sum of 1 Oct y-1 - 30 Sep y
             precip/<dataset>_days.json: number of images in each sum (365/366 = complete year).
  climate    Earth Engine, gridMET daily (IDAHO_EPSCOR/GRIDMET, ~4 km), growing season 1 Apr - 30 Sep of year y:
               climate/gridmet_tmean_gs_<y>.tif   mean daily mean temperature, (tmmx + tmmn) / 2, deg C
               climate/gridmet_eto_gs_<y>.tif     sum of grass reference evapotranspiration (eto), mm
               climate/gridmet_ppt_gs_<y>.tif     sum of precipitation (pr), mm
             climate/gridmet_days.json: number of daily images in each (183 = complete season).
             Same grid as precip. Attached to the graph by scripts/attach_yearly.py (Catchment).
  snotel     NRCS AWDB REST API, SNOTEL stations in Utah (network SNTL), daily snow water equivalent (WTEQ,
             inches) and accumulated precipitation (PREC, inches):
               snotel_stations.parquet  raw station metadata (stationTriplet, name, elevation ft, lat/lon, huc)
               snotel_yearly.parquet    stationTriplet, water_year, swe_apr1_in, swe_apr1_median_in (1991-2020
                                        median for 1 Apr), swe_peak_in, swe_peak_date, prec_wy_in (PREC on 30
                                        Sep = water-year precipitation), n_days
  reservoir  NRCS AWDB REST API, Utah reservoirs (network BOR), monthly storage (RESC, acre-feet; NRCS
             monthly reservoir values are end-of-month) with the 1991-2020 average for the month:
               reservoir_stations.parquet  raw metadata + capacity, usableCapacity (acre-feet)
               reservoir_yearly.parquet    stationTriplet, water_year, storage_mar_acft (end of March = 1 Apr),
                                           storage_mar_avg_acft, storage_sep_acft (end of September),
                                           storage_sep_avg_acft
  usgs       USGS Water Data API (api.waterdata.usgs.gov, OGC API): every Utah stream gauge with daily mean
             discharge (parameter 00060, statistic 00003) in the years asked:
               usgs_gauges.parquet   monitoring location metadata (drainage_area in square miles) + begin/end
               usgs_yearly.parquet   monitoring_location_id, water_year, mean_cfs, acre_ft, n_days
             Set API_USGS_PAT (free key from api.waterdata.usgs.gov) for higher rate limits.
Runs resume: files already written are skipped (delete one to fetch it again).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

AWDB = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
USGS = "https://api.waterdata.usgs.gov/ogcapi/v0"
UTAH_BBOX = (-114.10, 36.95, -109.00, 42.05)  # lon/lat, a little wider than the state
PRECIP = {"gridmet": ("IDAHO_EPSCOR/GRIDMET", "pr"), "daymet": ("NASA/ORNL/DAYMET_V4", "prcp")}


def log(msg: str) -> None:
    print(f"[supply {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_json(url: str, params=None, tries: int = 6, headers=None):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=300)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network / rate limit: back off
            if k == tries - 1:
                raise
            wait = min(300, 10 * 2 ** k)
            log(f"retry {k + 1}/{tries - 1} in {wait}s: {str(e)[:200]}")
            time.sleep(wait)


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# --------------------------------------------------------------------------------------------- precipitation
def run_precip(args) -> None:
    import ee
    import pyproj

    coll, band = PRECIP[args.dataset]
    d = args.out / "precip"
    d.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.ee_project, opt_url="https://earthengine-highvolume.googleapis.com")
    col = ee.ImageCollection(coll).select(band)
    proj = col.first().projection().getInfo()  # the dataset's own grid
    crs, (a, b, c, dd, e, f) = proj.get("crs") or proj.get("wkt"), proj["transform"]
    tr = pyproj.Transformer.from_crs(4326, pyproj.CRS.from_user_input(crs), always_xy=True)
    lon = np.linspace(UTAH_BBOX[0], UTAH_BBOX[2], 50)
    lat = np.linspace(UTAH_BBOX[1], UTAH_BBOX[3], 50)
    X, Y = tr.transform(*np.meshgrid(lon, lat))
    c0, c1 = int(np.floor((X.min() - c) / a)) - 1, int(np.ceil((X.max() - c) / a)) + 1
    r0, r1 = int(np.floor((Y.max() - f) / e)) - 1, int(np.ceil((Y.min() - f) / e)) + 1
    grid = {"dimensions": {"width": c1 - c0, "height": r1 - r0},
            "affineTransform": {"scaleX": a, "shearX": b, "translateX": c + c0 * a,
                                "shearY": dd, "scaleY": e, "translateY": f + r0 * e}}
    grid["crsCode" if crs.upper().startswith("EPSG:") else "crsWkt"] = crs
    log(f"precip {coll}: grid {c1 - c0} x {r1 - r0} pixels, crs {crs[:40]}")
    days_path = d / f"{args.dataset}_days.json"
    days = json.loads(days_path.read_text()) if days_path.exists() else {}
    for y in args.years:
        for period, start, end in (("cal", f"{y}-01-01", f"{y + 1}-01-01"), ("wy", f"{y - 1}-10-01", f"{y}-10-01")):
            p = d / f"{args.dataset}_{period}_{y}.tif"
            if p.exists():
                continue
            sel = col.filterDate(start, end)
            n = int(sel.size().getInfo())
            if n == 0:
                log(f"precip {period} {y}: no images yet")
                continue
            req = {"expression": sel.sum().toFloat().rename("ppt_mm"), "fileFormat": "GEO_TIFF", "grid": grid}
            data = None
            for k in range(6):
                try:
                    data = ee.data.computePixels(req)
                    break
                except Exception as ex:  # quota / transient
                    if k == 5:
                        raise
                    log(f"retry {k + 1}/5 ({period} {y}): {str(ex)[:200]}")
                    time.sleep(min(120, 5 * 2 ** k))
            p.write_bytes(data)
            days[f"{period}_{y}"] = n
            days_path.write_text(json.dumps(days, indent=1, sort_keys=True))
            log(f"precip {period} {y}: {n} images -> {p.name}")


# --------------------------------------------------------------------------------------------- climate
def run_climate(args) -> None:
    """growing-season (Apr-Sep) temperature, reference ET and precipitation per year from gridMET."""
    import ee
    import pyproj

    d = args.out / "climate"
    d.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.ee_project, opt_url="https://earthengine-highvolume.googleapis.com")
    col = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET")
    proj = col.first().select("pr").projection().getInfo()
    crs, (a, b, c, dd, e, f) = proj.get("crs") or proj.get("wkt"), proj["transform"]
    tr = pyproj.Transformer.from_crs(4326, pyproj.CRS.from_user_input(crs), always_xy=True)
    X, Y = tr.transform(*np.meshgrid(np.linspace(UTAH_BBOX[0], UTAH_BBOX[2], 50), np.linspace(UTAH_BBOX[1], UTAH_BBOX[3], 50)))
    c0, c1 = int(np.floor((X.min() - c) / a)) - 1, int(np.ceil((X.max() - c) / a)) + 1
    r0, r1 = int(np.floor((Y.max() - f) / e)) - 1, int(np.ceil((Y.min() - f) / e)) + 1
    grid = {"dimensions": {"width": c1 - c0, "height": r1 - r0},
            "affineTransform": {"scaleX": a, "shearX": b, "translateX": c + c0 * a,
                                "shearY": dd, "scaleY": e, "translateY": f + r0 * e}}
    grid["crsCode" if crs.upper().startswith("EPSG:") else "crsWkt"] = crs
    days_path = d / "gridmet_days.json"
    days = json.loads(days_path.read_text()) if days_path.exists() else {}
    for y in args.years:
        sel = col.filterDate(f"{y}-04-01", f"{y}-10-01")
        n = int(sel.size().getInfo())
        if n == 0:
            log(f"climate {y}: no images yet")
            continue
        exprs = {"tmean_gs": sel.map(lambda im: im.select("tmmx").add(im.select("tmmn")).divide(2).subtract(273.15)).mean(),
                 "eto_gs": sel.select("eto").sum(), "ppt_gs": sel.select("pr").sum()}
        for var, img in exprs.items():
            p = d / f"gridmet_{var}_{y}.tif"
            if p.exists():
                continue
            req = {"expression": img.toFloat().rename(var), "fileFormat": "GEO_TIFF", "grid": grid}
            for k in range(6):
                try:
                    data = ee.data.computePixels(req)
                    break
                except Exception as ex:  # quota / transient
                    if k == 5:
                        raise
                    log(f"retry {k + 1}/5 ({var} {y}): {str(ex)[:200]}")
                    time.sleep(min(120, 5 * 2 ** k))
            p.write_bytes(data)
            log(f"climate {var} {y}: {n} days -> {p.name}")
        days[str(y)] = n
        days_path.write_text(json.dumps(days, indent=1, sort_keys=True))


# --------------------------------------------------------------------------------------------- NRCS AWDB
def awdb_stations(network: str, reservoir: bool = False) -> pd.DataFrame:
    js = get_json(f"{AWDB}/stations", {"stationTriplets": f"*:UT:{network}", "returnForecastPointMetadata": "false",
                                       "returnReservoirMetadata": str(reservoir).lower(),
                                       "returnStationElements": "false"})
    df = pd.json_normalize(js)
    df.columns = [c.replace("reservoirMetadata.", "") for c in df.columns]
    for c in df.columns:  # lists (associatedHucs) -> text, so parquet keeps them simply
        if df[c].map(lambda v: isinstance(v, list)).any():
            df[c] = df[c].map(lambda v: ",".join(map(str, v)) if isinstance(v, list) else v)
    return df


def awdb_values(triplets, element: str, duration: str, begin: str, end: str, central: str | None = None):
    rows = []
    for part in chunks(list(triplets), 20):
        params = {"stationTriplets": ",".join(part), "elements": element, "duration": duration,
                  "beginDate": begin, "endDate": end}
        if central:
            params["centralTendencyType"] = central
        for st in get_json(f"{AWDB}/data", params):
            for el in st.get("data", []):
                for v in el.get("values", []):
                    rows.append({"stationTriplet": st["stationTriplet"], **v})
    return pd.DataFrame(rows)


def save_stations(df: pd.DataFrame, path: Path) -> gpd.GeoDataFrame:
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs=4326)
    g.to_parquet(path, index=False)
    log(f"{path.name}: {len(g):,} stations")
    return g


def run_snotel(args) -> None:
    out = args.out / "snotel_yearly.parquet"
    if out.exists():
        log(f"have {out}")
        return
    st = save_stations(awdb_stations("SNTL"), args.out / "snotel_stations.parquet")
    trip = st["stationTriplet"].tolist()
    y0, y1 = min(args.years), max(args.years)
    swe = awdb_values(trip, "WTEQ", "DAILY", f"{y0 - 1}-10-01", f"{y1}-09-30")
    prec = awdb_values(trip, "PREC", "DAILY", f"{y0 - 1}-10-01", f"{y1}-09-30")
    rows = []
    for y in args.years:
        med = awdb_values(trip, "WTEQ", "DAILY", f"{y}-04-01", f"{y}-04-01", central="MEDIAN")
        med = med.set_index("stationTriplet") if len(med) else pd.DataFrame()
        for t in trip:
            s = swe[(swe["stationTriplet"] == t) & swe["date"].between(f"{y - 1}-10-01", f"{y}-09-30 23:59")] \
                if len(swe) else pd.DataFrame(columns=["date", "value"])
            s = s.dropna(subset=["value"])
            p = prec[(prec["stationTriplet"] == t) & prec["date"].str.startswith(f"{y}-09-30")] if len(prec) else []
            a1 = s[s["date"].str.startswith(f"{y}-04-01")]["value"]
            pk = s.loc[s["value"].idxmax()] if len(s) else None
            rows.append({"stationTriplet": t, "water_year": y,
                         "swe_apr1_in": a1.iloc[0] if len(a1) else np.nan,
                         "swe_apr1_median_in": med.loc[t, "median"] if t in med.index and "median" in med else np.nan,
                         "swe_peak_in": pk["value"] if pk is not None else np.nan,
                         "swe_peak_date": pk["date"][:10] if pk is not None else None,
                         "prec_wy_in": p["value"].iloc[0] if len(p) and pd.notna(p["value"].iloc[0]) else np.nan,
                         "n_days": len(s)})
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    log(f"{out.name}: {len(df):,} station-years; with 1 Apr SWE {df['swe_apr1_in'].notna().sum():,}")


def run_reservoir(args) -> None:
    out = args.out / "reservoir_yearly.parquet"
    if out.exists():
        log(f"have {out}")
        return
    st = save_stations(awdb_stations("BOR", reservoir=True), args.out / "reservoir_stations.parquet")
    y0, y1 = min(args.years), max(args.years)
    v = awdb_values(st["stationTriplet"], "RESC", "MONTHLY", f"{y0 - 1}-10-01", f"{y1}-09-30", central="AVERAGE")
    rows = []
    for t in st["stationTriplet"]:
        s = v[v["stationTriplet"] == t] if len(v) else pd.DataFrame(columns=["year", "month", "value", "average"])
        for y in args.years:
            m3, m9 = s[(s["year"] == y) & (s["month"] == 3)], s[(s["year"] == y) & (s["month"] == 9)]
            val = lambda d, k: d[k].iloc[0] if len(d) and k in d and pd.notna(d[k].iloc[0]) else np.nan
            rows.append({"stationTriplet": t, "water_year": y,
                         "storage_mar_acft": val(m3, "value"), "storage_mar_avg_acft": val(m3, "average"),
                         "storage_sep_acft": val(m9, "value"), "storage_sep_avg_acft": val(m9, "average")})
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    log(f"{out.name}: {len(df):,} reservoir-years; with March storage {df['storage_mar_acft'].notna().sum():,}")


# --------------------------------------------------------------------------------------------- USGS
def usgs_items(collection: str, params: dict) -> list[dict]:
    hdr = {"X-Api-Key": os.environ["API_USGS_PAT"]} if os.environ.get("API_USGS_PAT") else None
    url, p, out = f"{USGS}/collections/{collection}/items", {"f": "json", "limit": 10000, **params}, []
    while url:
        js = get_json(url, p, headers=hdr)
        out += [{**f["properties"], **({"lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1]}
                                        if f.get("geometry") else {})} for f in js.get("features", [])]
        url = next((l["href"] for l in js.get("links", []) if l.get("rel") == "next"), None)
        p = None  # the next link carries the query
    return out


def run_usgs(args) -> None:
    out = args.out / "usgs_yearly.parquet"
    if out.exists():
        log(f"have {out}")
        return
    y0, y1 = min(args.years), max(args.years)
    ts = pd.DataFrame(usgs_items("time-series-metadata", {"state_name": "Utah", "parameter_code": "00060",
                                                          "statistic_id": "00003"}))
    ts = ts[(ts["end"].str[:10] >= f"{y0 - 1}-10-01") & (ts["begin"].str[:10] <= f"{y1}-09-30")]
    ts = ts.sort_values("primary").drop_duplicates("monitoring_location_id")
    sites = sorted(ts["monitoring_location_id"])
    log(f"usgs: {len(sites):,} Utah gauges with daily discharge in water years {y0}-{y1}")
    loc = []
    for part in chunks(sites, 50):
        loc += usgs_items("monitoring-locations", {"id": ",".join(part)})
    loc = pd.DataFrame(loc).rename(columns={"id": "monitoring_location_id"})
    loc = loc.merge(ts[["monitoring_location_id", "begin", "end"]], on="monitoring_location_id", how="left")
    g = gpd.GeoDataFrame(loc, geometry=gpd.points_from_xy(loc["lon"], loc["lat"]), crs=4326)
    g.to_parquet(args.out / "usgs_gauges.parquet", index=False)
    rows = []
    for k, part in enumerate(chunks(sites, 10)):
        dv = pd.DataFrame(usgs_items("daily", {"monitoring_location_id": ",".join(part), "parameter_code": "00060",
                                               "statistic_id": "00003", "time": f"{y0 - 1}-10-01/{y1}-09-30",
                                               "skipGeometry": "true",
                                               "properties": "monitoring_location_id,time,value"}))
        if len(dv):
            dv["value"] = pd.to_numeric(dv["value"], errors="coerce")
            t = pd.to_datetime(dv["time"])
            dv["water_year"] = t.dt.year + (t.dt.month >= 10)
            rows.append(dv.dropna(subset=["value"]).groupby(["monitoring_location_id", "water_year"])["value"]
                        .agg(mean_cfs="mean", n_days="size").reset_index())
        log(f"usgs daily: {min((k + 1) * 10, len(sites)):,}/{len(sites):,} gauges")
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["monitoring_location_id", "water_year", "mean_cfs", "n_days"])
    df = df[df["water_year"].isin(args.years)]
    days = df["water_year"].map(lambda y: (date(y, 10, 1) - date(y - 1, 10, 1)).days)
    df["acre_ft"] = (df["mean_cfs"] * days * 86400 / 43560).round(0)  # ft3/s * s / (ft2 per acre)
    df["mean_cfs"] = df["mean_cfs"].round(2)
    df.to_parquet(out, index=False)
    log(f"{out.name}: {len(df):,} gauge-years; complete (>= 360 days) {(df['n_days'] >= 360).sum():,}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["precip", "climate", "snotel", "reservoir", "usgs", "all"])
    ap.add_argument("--out", type=Path, required=True, help="e.g. $R/supply")
    ap.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023, 2024, 2025])
    ap.add_argument("--ee-project", help="precip: Google Cloud project registered for Earth Engine")
    ap.add_argument("--dataset", choices=sorted(PRECIP), default="gridmet", help="precip grid (default gridmet)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = ["precip", "climate", "snotel", "reservoir", "usgs"] if args.source == "all" else [args.source]
    if ("precip" in todo or "climate" in todo) and not args.ee_project:
        ap.error("precip and climate need --ee-project")
    t0 = time.time()
    for s in todo:
        {"precip": run_precip, "climate": run_climate, "snotel": run_snotel, "reservoir": run_reservoir, "usgs": run_usgs}[s](args)
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
