#!/usr/bin/env python3
"""Attach yearly values to an EXISTING graph (no rebuild): growing-season climate per Catchment and the field's own
season signals per Field.

    python scripts/attach_yearly.py --graph graph_UT_state --supply $R/supply
    python scripts/attach_yearly.py --graph graph_UT_state --season graph_UT_state/features

Catchment (from <supply>/climate/gridmet_<var>_<y>.tif, download_water_supply.py climate):
  tmean_gs_c_<y>   mean daily mean temperature, 1 Apr - 30 Sep, deg C
  eto_gs_mm_<y>    grass reference evapotranspiration, 1 Apr - 30 Sep, mm (the weather's water demand)
  ppt_gs_mm_<y>    precipitation, 1 Apr - 30 Sep, mm
  area-weighted mean of the grid cells over the catchment polygon (exact cell overlap), as ppt_mm_<y> in the build.
  A season with fewer than 183 daily images (gridmet_days.json) is left out.
Field (from <season>/season_fields_<y>.parquet, field_season.py):
  et_m04..et_m10   the field's own actual evapotranspiration per month (OpenET, mm), same year as the field
  ndvi_m04..ndvi_m10  the field's NDVI per month (Sentinel-2)
Columns already present are replaced. graph_report.md gets a short note.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

AREA_CRS = 5070
NAMES = {"tmean_gs": "tmean_gs_c", "eto_gs": "eto_gs_mm", "ppt_gs": "ppt_gs_mm"}


def log(msg):
    print(f"[attach {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def catchment_means(cat: gpd.GeoDataFrame, tifs) -> pd.DataFrame:
    """area-weighted mean of each raster over each catchment polygon."""
    import rasterio
    from rasterio.windows import Window
    cm = cat.geometry.to_crs(AREA_CRS).values
    with rasterio.open(tifs[0][0]) as r:
        T, crs, H, W = r.transform, r.crs, r.height, r.width
    x0, y0, x1, y1 = gpd.GeoSeries(cm, crs=AREA_CRS).to_crs(crs).total_bounds
    c0, r0 = [int(np.floor(v)) for v in ~T * (x0, y1)]
    c1, r1 = [int(np.ceil(v)) for v in ~T * (x1, y0)]
    c0, r0, c1, r1 = max(c0 - 1, 0), max(r0 - 1, 0), min(c1 + 1, W), min(r1 + 1, H)
    rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    corners = [T * (cc + dx, rr + dy) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
    rings = np.stack([np.stack([np.asarray(c[0]), np.asarray(c[1])], -1) for c in corners], 1)
    pix = gpd.GeoSeries(shapely.polygons(rings), crs=crs).to_crs(AREA_CRS).values
    i, j = shapely.STRtree(pix).query(cm, predicate="intersects")
    w = shapely.area(shapely.intersection(cm[i], pix[j]))
    out = pd.DataFrame(index=cat.index)
    for path, col in tifs:
        with rasterio.open(path) as r:
            v = r.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), masked=True).astype("float64")
        v = v.filled(np.nan).ravel()[j]
        ok = np.isfinite(v)
        num = np.bincount(i[ok], weights=w[ok] * v[ok], minlength=len(cm))
        den = np.bincount(i[ok], weights=w[ok], minlength=len(cm))
        out[col] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan).round(2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--supply", type=Path, help="folder with climate/gridmet_*.tif (download_water_supply.py climate)")
    ap.add_argument("--season", type=Path, help="folder with season_fields_<y>.parquet (field_season.py)")
    a = ap.parse_args()
    notes = []
    if a.supply:
        d = a.supply / "climate"
        days = json.loads((d / "gridmet_days.json").read_text()) if (d / "gridmet_days.json").exists() else {}
        tifs = []
        for p in sorted(d.glob("gridmet_*_gs_*.tif")):
            var, y = p.stem[len("gridmet_"):].rsplit("_", 1)
            if days.get(y, 183) < 183:
                log(f"{p.name}: season incomplete ({days[y]} days), left out")
                continue
            tifs.append((p, f"{NAMES[var]}_{y}"))
        if tifs:
            cp = a.graph / "nodes" / "catchment.parquet"
            cat = gpd.read_parquet(cp)
            m = catchment_means(cat, tifs)
            for c in m:
                cat[c] = m[c].values
            cat.to_parquet(cp)
            cols = list(m.columns)
            notes.append(f"Catchment + {', '.join(cols)} (gridMET growing season, area-weighted; attach_yearly.py)")
            log(f"catchment: {len(cols)} columns, catchments with a value {m[cols[0]].notna().mean():.1%}")
        else:
            log(f"no gridmet_*_gs_*.tif in {d}")
    if a.season:
        parts = sorted(a.season.glob("season_fields_*.parquet"))
        if parts:
            S = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).drop_duplicates("field").set_index("field")
            fp = a.graph / "nodes" / "field.parquet"
            f = gpd.read_parquet(fp)
            for c in S.columns:
                f[c] = f["id"].map(S[c]).astype("float32")
            f.to_parquet(fp)
            notes.append(f"Field + {', '.join(S.columns)} (field_season.py: OpenET monthly ET, Sentinel-2 NDVI; attach_yearly.py)")
            log(f"field: {len(S.columns)} columns, field-years with a value {f['id'].isin(S.index).mean():.1%}")
        else:
            log(f"no season_fields_*.parquet in {a.season}")
    if notes:
        rp = a.graph / "graph_report.md"
        old = rp.read_text() if rp.exists() else ""
        rp.write_text(old + "\n## attach_yearly.py\n" + "\n".join(f"- {n}" for n in notes) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
