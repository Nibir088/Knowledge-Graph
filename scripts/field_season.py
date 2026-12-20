#!/usr/bin/env python3
"""Season signals per field-year from Earth Engine: monthly evapotranspiration (OpenET) and greenness (NDVI).

    python scripts/field_season.py --graph graph_UT_state --ee-project <your-gcp-project> --check
    python scripts/field_season.py --graph graph_UT_state --ee-project <your-gcp-project>
    --plan prints the batches only (no Earth Engine), --huc12 <prefixes> for a small area, --years to pick years.

WHAT IS MEASURED (one row per agricultural field-year, months --months, default April..October)
  et_mMM    OpenET ensemble, monthly evapotranspiration of the field in month MM (mm), collection --et-collection,
            band --et-band (30 m). Mean over the field polygon.
  ndvi_mMM  Sentinel-2 surface reflectance (--s2-collection), NDVI = (B8 - B4) / (B8 + B4), clouds removed with
            Cloud Score+ (--cs-collection, band cs_cdf >= --cs-min), median of the month's clear images per pixel,
            then the mean over the field polygon (10 m).
  A value is empty when the month has no image or no clear pixel over the field.
  Same year as the field. No crop / irrigation / fallow label is used anywhere.

HOW
  Fields: nodes/field.parquet, Landuse = Agricultural (--landuse). Sorted by location (10 km cells) and sent in
  batches of --batch polygons (simplified to --simplify-m metres) to Earth Engine reduceRegions (mean, weighted by
  the part of each pixel inside the polygon, so fields smaller than a pixel still get a value). One request per
  batch, --workers in parallel, retried on errors. A finished batch is a file, so a stopped run continues.

  --check prints, for the first year, what each collection holds (number of images, band names, first and last
  date) and the values of 5 fields, then stops. Run it first: the collection names and bands above were not
  verified when this script was written.

OUTPUT (<graph>/features/ unless --out)
  season/year=<y>/b<batch>_<k>.parquet     field, et_m04..et_m10, ndvi_m04..ndvi_m10
  season_fields_<y>.parquet                one row per field-year of that year with the same columns (merged)

Needs: pip install earthengine-api; earthengine authenticate; a Cloud project registered for Earth Engine.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_pixels import load_fields, retry  # noqa: E402

UTM = 32612


def log(msg: str) -> None:
    print(f"[season {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def batches(fields, size: int):
    """Fields of one year in location order (10 km cells, row by row), cut into batches of `size`."""
    p = fields.to_crs(UTM).geometry.representative_point()
    cx, cy = (p.x // 10_000).astype(int), (p.y // 10_000).astype(int)
    order = np.lexsort((p.x.values, cx.values, cy.values))
    f = fields.iloc[order].reset_index(drop=True)
    return [f.iloc[i:i + size] for i in range(0, len(f), size)]


def season_image(ee, year: int, months, a):
    """One image with bands et_mMM and ndvi_mMM for the months of `year`."""
    bands = []
    et = ee.ImageCollection(a.et_collection).select(a.et_band)
    s2 = ee.ImageCollection(a.s2_collection)
    cs = ee.ImageCollection(a.cs_collection)
    for m in months:
        start = ee.Date.fromYMD(year, m, 1)
        end = start.advance(1, "month")
        e = et.filterDate(start, end).mean().rename(f"et_m{m:02d}")
        n = (s2.filterDate(start, end).linkCollection(cs, ["cs_cdf"])
             .map(lambda im: im.updateMask(im.select("cs_cdf").gte(a.cs_min))
                  .normalizedDifference(["B8", "B4"]).rename("ndvi"))
             .median().rename(f"ndvi_m{m:02d}"))
        bands += [e, n]
    return ee.Image.cat(bands)


def to_ee(ee, batch, simplify_m: float):
    orig = batch.to_crs(4326).geometry.values
    g = batch.to_crs(UTM).geometry.simplify(simplify_m).to_crs(4326)
    feats = []
    for fid, geom, raw in zip(batch["id"].values, g.values, orig):
        if raw is None or raw.is_empty:
            continue
        ok = None
        for cand in (geom, raw):                # simplified first, then the original polygon
            pg = polygonal(cand)
            if pg is None:
                continue
            try:
                ok = ee.Geometry(shapely.geometry.mapping(pg), geodesic=False)
                break
            except Exception:
                continue
        if ok is None:                          # broken or tiny polygon: the pixel under its representative point
            pt = raw.representative_point()
            ok = ee.Geometry.Point([pt.x, pt.y])
        feats.append(ee.Feature(ok, {"field": fid}))
    return ee.FeatureCollection(feats)


def polygonal(geom):
    """A valid (Multi)Polygon with 1e-6 degree precision, or None (empty, a line or a point after simplifying)."""
    if geom is None or geom.is_empty:
        return None
    g = shapely.set_precision(shapely.make_valid(geom), 1e-6)
    if g.is_empty:
        return None
    if g.geom_type == "GeometryCollection":
        parts = [x for x in g.geoms if x.geom_type in ("Polygon", "MultiPolygon") and not x.is_empty]
        g = shapely.unary_union(parts) if parts else None
    if g is None or g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or not g.is_valid:
        return None
    return g


def reduce_batch(ee, img, batch, a, cols) -> pd.DataFrame:
    fc = to_ee(ee, batch, a.simplify_m)
    r = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10, crs=f"EPSG:{UTM}", tileScale=a.tile_scale)
    info = retry(lambda: r.select(["field"] + cols, None, False).getInfo(), what="reduceRegions")
    rows = [f["properties"] for f in info["features"]]
    d = pd.DataFrame(rows, columns=["field"] + cols)
    return d.astype({c: "float32" for c in cols})


def check(ee, a, year, fields, months, cols):
    for name, coll, band in (("OpenET", a.et_collection, a.et_band), ("Sentinel-2", a.s2_collection, "B8"),
                             ("Cloud Score+", a.cs_collection, "cs_cdf")):
        c = ee.ImageCollection(coll).filterDate(f"{year}-{months[0]:02d}-01", f"{year}-{months[-1]:02d}-28")
        if name != "OpenET":
            c = c.filterBounds(ee.Geometry.Point([-111.9, 40.5]))
        n = retry(lambda: c.size().getInfo(), what=name)
        log(f"{name} {coll}: {n} images in {year} months {months[0]}-{months[-1]}")
        if n:
            first = c.sort("system:time_start").first()
            bands = retry(lambda: first.bandNames().getInfo(), what=name)
            dates = retry(lambda: [ee.Date(c.aggregate_min("system:time_start")).format("YYYY-MM-dd").getInfo(),
                                   ee.Date(c.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()],
                          what=name)
            log(f"   bands {bands}; first {dates[0]}, last {dates[1]}; '{band}' present: {band in bands}")
    d = reduce_batch(ee, season_image(ee, year, months, a), fields.head(5), a, cols)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(d.round(3).to_string(index=False))


def merge_year(out: Path, year: int, fields, cols):
    parts = sorted((out / "season" / f"year={year}").glob("*.parquet"))
    d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame(columns=["field"] + cols)
    s = pd.DataFrame({"field": fields["id"].values}).merge(d.drop_duplicates("field"), on="field", how="left")
    s.to_parquet(out / f"season_fields_{year}.parquet", index=False)
    et = [c for c in cols if c.startswith("et_")]
    nd = [c for c in cols if c.startswith("ndvi_")]
    log(f"{year}: {len(s):,} fields; no ET at all {int(s[et].isna().all(axis=1).sum()):,}, no NDVI at all "
        f"{int(s[nd].isna().all(axis=1).sum()):,}; median season ET {np.nanmedian(s[et].sum(axis=1, min_count=1)):.0f} mm, "
        f"median peak NDVI {np.nanmedian(s[nd].max(axis=1)):.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="output folder (default <graph>/features)")
    ap.add_argument("--years", nargs="+", type=int, help="field years (default: all in the graph)")
    ap.add_argument("--landuse", nargs="+", default=["Agricultural"])
    ap.add_argument("--huc12", nargs="+", help="only fields in HUC12s starting with these codes (tests)")
    ap.add_argument("--months", nargs="+", type=int, default=list(range(4, 11)), help="months (default 4..10)")
    ap.add_argument("--batch", type=int, default=500, help="fields per request (default 500)")
    ap.add_argument("--simplify-m", type=float, default=5.0, help="polygon simplification in metres (default 5)")
    ap.add_argument("--tile-scale", type=float, default=2.0, help="Earth Engine tileScale (raise on memory errors)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="at most this many batches per year (tests)")
    ap.add_argument("--plan", action="store_true", help="print the batches and exit (no Earth Engine)")
    ap.add_argument("--check", action="store_true", help="print what the collections hold and 5 fields, then exit")
    ap.add_argument("--ee-project")
    ap.add_argument("--et-collection", default="OpenET/ENSEMBLE/CONUS/GRIDMET/MONTHLY/v2_0")
    ap.add_argument("--et-band", default="et_ensemble_mad")
    ap.add_argument("--s2-collection", default="COPERNICUS/S2_SR_HARMONIZED")
    ap.add_argument("--cs-collection", default="GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    ap.add_argument("--cs-min", type=float, default=0.6, help="Cloud Score+ cs_cdf threshold (clear >= this)")
    a = ap.parse_args()
    if not a.plan and not a.ee_project:
        ap.error("needs --ee-project (or --plan)")
    out = a.out or a.graph / "features"
    months = sorted(a.months)
    cols = [f"et_m{m:02d}" for m in months] + [f"ndvi_m{m:02d}" for m in months]
    fields = load_fields(a.graph, a.years, a.landuse, a.huc12)
    years = sorted(fields["year"].unique().tolist())
    log(f"{len(fields):,} fields in years {years}; months {months}")
    plan = {y: batches(fields[fields["year"] == y], a.batch) for y in years}
    for y, bs in plan.items():
        log(f"{y}: {sum(len(b) for b in bs):,} fields in {len(bs)} batches of up to {a.batch}")
    if a.plan:
        return 0

    import ee
    ee.Initialize(project=a.ee_project, opt_url="https://earthengine-highvolume.googleapis.com")
    if a.check:
        check(ee, a, years[0], plan[years[0]][0], months, cols)
        return 0
    t0, lock = time.time(), threading.Lock()
    for y in years:
        d = out / "season" / f"year={y}"
        d.mkdir(parents=True, exist_ok=True)
        img = season_image(ee, y, months, a)
        todo = [(k, b) for k, b in enumerate(plan[y]) if not (d / f"b{a.batch}_{k:05d}.parquet").exists()]
        if a.limit:
            todo = todo[:a.limit]
        log(f"{y}: {len(todo)} batches to fetch ({len(plan[y]) - len(todo)} done before)")
        done = [0]

        def job(k, b):
            r = reduce_batch(ee, img, b, a, cols)
            tmp = d / f"b{a.batch}_{k:05d}.parquet.tmp"
            r.to_parquet(tmp, index=False)
            tmp.rename(d / f"b{a.batch}_{k:05d}.parquet")
            with lock:
                done[0] += 1
                if done[0] % 20 == 0 or done[0] == len(todo):
                    log(f"{y}: {done[0]}/{len(todo)} batches ({time.time() - t0:.0f} s)")

        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(job, k, b) for k, b in todo]
            for fu in as_completed(futs):
                fu.result()
        merge_year(out, y, fields[fields["year"] == y], cols)
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
