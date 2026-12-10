#!/usr/bin/env python3
"""Every-pixel features for the agricultural fields of a Utah graph: AlphaEarth, TESSERA and NAIP.

    python scripts/field_pixels.py aef     --graph graph_UT_state --ee-project <your-gcp-project>
    python scripts/field_pixels.py tessera --graph graph_UT_state
    python scripts/field_pixels.py naip    --graph graph_UT_state
    add --plan to any of them to print what would be fetched (no download), --huc12 <prefixes> for a small area,
    --years to pick survey years (default: every year in the graph).

Fields: nodes/field.parquet of a build_utah_simple.py graph, Landuse = Agricultural (change with --landuse).
A pixel belongs to a field when the pixel centre lies inside the field polygon (fields smaller than one
pixel can get none; the summary file counts them).

SOURCES
  aef      AlphaEarth Foundations, Earth Engine GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL: 64 values (A00..A63)
           per 10 m pixel, one image per year. Read with ee.data.computePixels on the high-volume endpoint
           in square blocks on the dataset's own UTM 12N 10 m grid (EPSG:32612; fields west of 114 W lie
           in UTM 11 and are resampled to that grid, nearest neighbour). Field year = embedding year.
           Needs: pip install earthengine-api; earthengine authenticate; a Cloud project registered for EE.
  tessera  TESSERA v1.1 complete global run ("dclimate"), read from its Zarr store with geotessera
           GeoTesseraZarr (the NPY tiles cover only a small test run). 128 values (T000..T127) per 10 m
           pixel on the native UTM grid, read per 0.1-degree cell and year. Only pixels whose centre lies in
           the cell are kept, so neighbouring cells never give the same ground twice. Water (NaN scale) and
           no-data pixels are dropped. tessera_tiles.parquet lists each cell: ok / no data in store / error.
           Nothing is downloaded to disk unless --raw-dir is given (then it is the Zarr chunk cache).
           Needs: pip install "geotessera>=0.11" (Python >= 3.12).
  naip     NAIP 0.6 m aerial imagery (Microsoft Planetary Computer, collection naip, Utah items). One
           GeoTIFF per field: its bounding box + --buffer-m metres, 5 bands uint8 = R, G, B, NIR, mask
           (255 = pixel centre inside the field). Utah was flown in 2021 and 2024 (--naip-years).
           --match exact (default) pairs a field year with the same NAIP year only; --match nearest gives
           every field year the nearest NAIP year (ties -> the later one).
           Needs: pip install pystac-client planetary-computer.

OUTPUT (<graph>/features/ unless --out)
  aef/year=<y>/block_<col>_<row>.parquet        field, x, y, epsg, A00..A63      (one row per pixel)
  tessera/year=<y>/tile_<lon>_<lat>.parquet     field, x, y, epsg, T000..T127
  <source>_fields_<y>.parquet                   field, n_pixels (0 = no pixel centre inside the field)
  naip/<naip_year>/<survey_year>/<OBJECTID // 1000>/<OBJECTID>.tif  and  naip/index_<naip_year>.parquet
  x, y = pixel centre in the CRS given by epsg (metres). `field` is the graph node id (field:<year>:<OBJECTID>).
  Read a source as one table: pyarrow.dataset.dataset("<graph>/features/aef", partitioning="hive").
Runs resume: blocks, tiles and chips already written are skipped.
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine

AEF_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
AEF_BANDS = [f"A{i:02d}" for i in range(64)]
AEF_EPSG = 32612
AEF_RES = 10.0
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def log(msg: str) -> None:
    print(f"[pixels {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def retry(fn, tries: int = 6, what: str = ""):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # network / quota errors: back off and retry
            if k == tries - 1:
                raise
            wait = min(120, 5 * 2 ** k)
            log(f"retry {k + 1}/{tries - 1} in {wait}s ({what}): {str(e)[:200]}")
            time.sleep(wait)


# --------------------------------------------------------------------------------------------- fields
def load_fields(graph: Path, years, landuse, huc12) -> gpd.GeoDataFrame:
    f = gpd.read_parquet(graph / "nodes" / "field.parquet", columns=["id", "year", "OBJECTID", "Landuse", "geometry"])
    if years:
        f = f[f["year"].isin(years)]
    if landuse:
        f = f[f["Landuse"].isin(landuse)]
    if huc12:
        con = pd.read_parquet(graph / "edges" / "contains.parquet", columns=["src", "dst", "src_type", "dst_type"])
        h = con[(con["src_type"] == "huc12") & con["src"].str[6:].str.startswith(tuple(huc12))]
        cf = con[(con["src_type"] == "catchment") & (con["dst_type"] == "field") & con["src"].isin(h["dst"])]
        f = f[f["id"].isin(cf["dst"])]
    f = f[f.geometry.notna() & ~f.geometry.is_empty].reset_index(drop=True)
    f["geometry"] = shapely.make_valid(f.geometry.values)
    return f


def pixel_table(fields_local: gpd.GeoDataFrame, values: np.ndarray, valid: np.ndarray, transform: Affine,
                epsg: int, names: list[str], dtype: str, keep=None) -> pa.Table:
    """Pixels whose centre lies in a field: field id, centre x/y, epsg and the band values.
    values: (H, W, B); valid: (H, W) bool; keep: optional f(x, y) -> bool mask over candidate pixels."""
    H, W = valid.shape
    lab = np.zeros((H, W), dtype="int32")
    if len(fields_local):
        lab = rasterize(((g, i + 1) for i, g in enumerate(fields_local.geometry.values)), out_shape=(H, W),
                        transform=transform, fill=0, dtype="int32", all_touched=False)
    r, c = np.nonzero((lab > 0) & valid)
    x = transform.c + (c + 0.5) * transform.a + (r + 0.5) * transform.b
    y = transform.f + (c + 0.5) * transform.d + (r + 0.5) * transform.e
    if keep is not None and len(r):
        k = keep(x, y)
        r, c, x, y = r[k], c[k], x[k], y[k]
    ids = fields_local["id"].values[lab[r, c] - 1] if len(r) else np.array([], dtype=object)
    cols = {"field": pa.array(ids, type=pa.string()).dictionary_encode(), "x": pa.array(x, pa.float64()),
            "y": pa.array(y, pa.float64()), "epsg": pa.array(np.full(len(r), epsg, dtype="int32"))}
    v = values[r, c, :].astype(dtype)
    for j, n in enumerate(names):
        cols[n] = pa.array(v[:, j])
    return pa.table(cols)


def write_summary(out_dir: Path, source: str, fields: gpd.GeoDataFrame, years) -> None:
    for y in years:
        d = out_dir / source / f"year={y}"
        parts = sorted(d.glob("*.parquet"))
        cnt = pd.Series(dtype="int64")
        if parts:
            ids = pd.concat([pq.read_table(p, columns=["field"]).to_pandas() for p in parts])["field"].astype(str)
            cnt = ids.value_counts()
        s = pd.DataFrame({"field": fields.loc[fields["year"] == y, "id"].values})
        s["n_pixels"] = s["field"].map(cnt).fillna(0).astype("int64")
        s.to_parquet(out_dir / f"{source}_fields_{y}.parquet", index=False)
        log(f"{source} {y}: {len(s):,} fields, {int(s['n_pixels'].sum()):,} pixels, "
            f"{int((s['n_pixels'] == 0).sum()):,} fields with no pixel")


# --------------------------------------------------------------------------------------------- AlphaEarth
def aef_blocks(fields_utm: gpd.GeoDataFrame, size_m: float, x_off: float, y_off: float) -> list[tuple[int, int]]:
    """Square blocks (col, row) of size_m on the 10 m grid that touch at least one field."""
    b = fields_utm.geometry.bounds.values
    c0 = np.floor((b[:, 0] - x_off) / size_m).astype(int)
    c1 = np.floor((b[:, 2] - x_off) / size_m).astype(int)
    r0 = np.floor((b[:, 1] - y_off) / size_m).astype(int)
    r1 = np.floor((b[:, 3] - y_off) / size_m).astype(int)
    cells = set()
    for a, bb, c, d in zip(c0, c1, r0, r1):
        for i in range(a, bb + 1):
            for j in range(c, d + 1):
                cells.add((i, j))
    boxes = [shapely.box(x_off + i * size_m, y_off + j * size_m, x_off + (i + 1) * size_m, y_off + (j + 1) * size_m)
             for i, j in cells]
    tree = shapely.STRtree(fields_utm.geometry.values)
    hit = np.unique(tree.query(boxes, predicate="intersects")[0])
    return sorted(list(cells)[k] for k in hit)


def run_aef(args, fields: gpd.GeoDataFrame, out_dir: Path) -> None:
    years = sorted(int(y) for y in fields["year"].unique())
    fu = fields.to_crs(AEF_EPSG)
    n = args.block_px
    size = n * AEF_RES
    if args.plan:
        for y in years:
            blocks = aef_blocks(fu[fu["year"] == y], size, 0.0, 0.0)
            log(f"aef {y}: {int((fu['year'] == y).sum()):,} fields, {len(blocks):,} blocks of {n}x{n} px "
                f"({size / 1000:.2f} km); about {len(blocks) * n * n * 257 / 1e9:.1f} GB requested")
        return
    import ee
    ee.Initialize(project=args.ee_project, opt_url="https://earthengine-highvolume.googleapis.com")
    col = ee.ImageCollection(AEF_COLLECTION)
    # align the request grid with the dataset's own 10 m UTM 12N grid
    cx, cy = fields.to_crs(4326).union_all().centroid.coords[0]
    proj = retry(lambda: col.filterBounds(ee.Geometry.Point([cx, cy])).first().select(0).projection().getInfo(),
                 what="aef projection")
    t = proj.get("transform", [AEF_RES, 0, 0, 0, -AEF_RES, 0])
    x_off, y_off = float(t[2]) % AEF_RES, float(t[5]) % AEF_RES
    log(f"aef native grid: {proj.get('crs')} offset ({x_off}, {y_off}); requests in EPSG:{AEF_EPSG}")
    for y in years:
        fy = fu[fu["year"] == y].reset_index(drop=True)
        tree = shapely.STRtree(fy.geometry.values)
        blocks = aef_blocks(fy, size, x_off, y_off)
        d = out_dir / "aef" / f"year={y}"
        d.mkdir(parents=True, exist_ok=True)
        todo = [(i, j) for i, j in blocks if not (d / f"block_{i}_{j}.parquet").exists()]
        if args.limit:
            todo = todo[:args.limit]
        log(f"aef {y}: {len(fy):,} fields, {len(blocks):,} blocks, {len(todo):,} to fetch")
        emb = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").mosaic()
        img = emb.select(AEF_BANDS).unmask(0).toFloat().addBands(
            emb.select("A00").mask().unmask(0).gt(0).rename("valid").toByte())

        def one(ij):
            i, j = ij
            x0, y1 = x_off + i * size, y_off + (j + 1) * size
            req = {"expression": img, "fileFormat": "NUMPY_NDARRAY",
                   "grid": {"dimensions": {"width": n, "height": n},
                            "affineTransform": {"scaleX": AEF_RES, "shearX": 0, "translateX": x0,
                                                "shearY": 0, "scaleY": -AEF_RES, "translateY": y1},
                            "crsCode": f"EPSG:{AEF_EPSG}"}}
            arr = retry(lambda: ee.data.computePixels(req), what=f"aef {y} block {i},{j}")
            values = np.stack([arr[b] for b in AEF_BANDS], axis=-1)
            valid = arr["valid"] > 0
            box = shapely.box(x0, y1 - size, x0 + size, y1)
            local = fy.iloc[tree.query(box, predicate="intersects")]
            tab = pixel_table(local, values, valid, Affine(AEF_RES, 0, x0, 0, -AEF_RES, y1), AEF_EPSG,
                              AEF_BANDS, args.dtype)
            pq.write_table(tab, d / f"block_{i}_{j}.parquet", compression="zstd")
            return tab.num_rows

        done = px = 0
        with ThreadPoolExecutor(args.workers) as ex:
            for fut in as_completed([ex.submit(one, b) for b in todo]):
                px += fut.result()
                done += 1
                if done % 200 == 0 or done == len(todo):
                    log(f"aef {y}: {done:,}/{len(todo):,} blocks, {px:,} pixels")
    write_summary(out_dir, "aef", fields, years)


# --------------------------------------------------------------------------------------------- TESSERA
def tile_centres(fields_ll: gpd.GeoDataFrame) -> set[tuple[float, float]]:
    """0.1-degree tile centres (lon, lat) touching the fields."""
    b = fields_ll.geometry.bounds.values
    out = set()
    for x0, y0, x1, y1 in b:
        for i in range(math.floor(x0 * 10), math.floor(x1 * 10) + 1):
            for j in range(math.floor(y0 * 10), math.floor(y1 * 10) + 1):
                out.add((round(i / 10 + 0.05, 2), round(j / 10 + 0.05, 2)))
    return out


class _Dequant:
    """values[r, c, :] for pixel_table: int8 embeddings times the per-pixel scale, only for the pixels asked."""
    def __init__(self, emb, scales):
        self.emb, self.scales = emb, scales

    def __getitem__(self, idx):
        r, c, _ = idx
        return self.emb[r, c, :].astype("float32") * self.scales[r, c, None]


def run_tessera(args, fields: gpd.GeoDataFrame, out_dir: Path) -> None:
    years = sorted(int(y) for y in fields["year"].unique())
    fl = fields.to_crs(4326)
    need = {y: tile_centres(fl[fl["year"] == y]) for y in years}
    if args.plan:
        for y in years:
            log(f"tessera {y}: {int((fl['year'] == y).sum()):,} fields, {len(need[y]):,} tiles "
                f"(about {len(need[y]) * 0.12:.0f} GB read, nothing kept but the field pixels)")
        return
    from geotessera.store import GeoTesseraZarr
    from pyproj import CRS, Transformer

    gz = GeoTesseraZarr(cache_dir=args.raw_dir) if args.raw_dir else GeoTesseraZarr()
    log(f"tessera store {gz.url}: years {gz.years}")
    for z in sorted({int(math.floor((lon + 180) / 6)) + 1 for y in years for lon, _ in need[y]}):
        gz.open_zone(zone=z)  # open once, before the threads share it
    idx_path = out_dir / "tessera_tiles.parquet"
    old = pd.read_parquet(idx_path) if idx_path.exists() else pd.DataFrame(
        columns=["year", "tile_lon", "tile_lat", "status", "n_pixels"])
    rows = []
    for y in years:
        fy = fl[fl["year"] == y].reset_index(drop=True)
        tiles = sorted(need[y])
        if y not in gz.years:
            log(f"tessera {y}: year not in the store ({gz.years}); {len(fy):,} fields skipped")
            rows += [(y, lo, la, "year not published", 0) for lo, la in tiles]
            continue
        tree = shapely.STRtree(fy.geometry.values)
        d = out_dir / "tessera" / f"year={y}"
        d.mkdir(parents=True, exist_ok=True)
        todo = [t for t in tiles if not (d / f"tile_{t[0]:.2f}_{t[1]:.2f}.parquet").exists()]
        if args.limit:
            todo = todo[:args.limit]
        log(f"tessera {y}: {len(fy):,} fields, {len(tiles):,} tiles, {len(todo):,} to read")

        def one(t):
            lon, lat = t
            emb, scales, transform, crs = retry(
                lambda: gz.read_region_quantized((lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05), y),
                what=f"tessera {y} {lon},{lat}")
            cell = shapely.box(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)
            crs = CRS.from_user_input(crs)
            local = fy.iloc[tree.query(cell, predicate="intersects")].to_crs(crs)
            back = Transformer.from_crs(crs, 4326, always_xy=True)

            def keep(x, yy):  # pixel centre inside this tile's own 0.1-degree cell
                lo, la = back.transform(x, yy)
                return (lo >= lon - 0.05) & (lo < lon + 0.05) & (la >= lat - 0.05) & (la < lat + 0.05)

            valid = np.isfinite(scales) & (emb != 0).any(axis=-1)  # NaN scale = water, inf = no data
            names = [f"T{i:03d}" for i in range(emb.shape[-1])]
            tab = pixel_table(local, _Dequant(emb, scales), valid, transform, crs.to_epsg() or 0, names,
                              args.dtype, keep=keep)
            pq.write_table(tab, d / f"tile_{lon:.2f}_{lat:.2f}.parquet", compression="zstd")
            return tab.num_rows, ("ok" if valid.any() else "no data in store")

        done = px = 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(one, t): t for t in todo}
            for fut in as_completed(futs):
                lo, la = futs[fut]
                try:
                    n, status = fut.result()
                except Exception as e:  # not written, so the next run tries it again
                    n, status = 0, f"error: {str(e)[:200]}"
                    log(f"tessera {y} {lo},{la}: {status}")
                rows.append((y, lo, la, status, n))
                px += n
                done += 1
                if done % 50 == 0 or done == len(todo):
                    log(f"tessera {y}: {done:,}/{len(todo):,} tiles, {px:,} pixels")
    new = pd.DataFrame(rows, columns=["year", "tile_lon", "tile_lat", "status", "n_pixels"])
    pd.concat([old, new]).drop_duplicates(["year", "tile_lon", "tile_lat"], keep="last").to_parquet(
        idx_path, index=False)
    write_summary(out_dir, "tessera", fields, [y for y in years if y in gz.years])


# --------------------------------------------------------------------------------------------- NAIP
def naip_pairs(field_years, naip_years, match: str) -> dict[int, int]:
    """survey year -> NAIP year."""
    out = {}
    for y in field_years:
        if match == "exact":
            if y in naip_years:
                out[y] = y
        else:
            out[y] = min(naip_years, key=lambda n: (abs(n - y), -n))
    return out


def naip_chip(dsets: list, geom_by_crs, buffer_m: float):
    """Read the field's bounding box (+ buffer) from the NAIP item(s) that cover it; return (array 5xHxW, profile)."""
    from rasterio.merge import merge
    from rasterio.windows import from_bounds

    ds0 = dsets[0]
    g = geom_by_crs(ds0.crs)
    x0, y0, x1, y1 = g.bounds
    x0, y0, x1, y1 = x0 - buffer_m, y0 - buffer_m, x1 + buffer_m, y1 + buffer_m
    if len(dsets) == 1:
        win = from_bounds(x0, y0, x1, y1, ds0.transform).round_offsets().round_lengths()
        data = ds0.read(indexes=[1, 2, 3, 4], window=win, boundless=True, fill_value=0)
        tr = ds0.window_transform(win)
    else:
        data, tr = merge(dsets, bounds=(x0, y0, x1, y1), indexes=[1, 2, 3, 4], nodata=0)
    h, w = data.shape[1:]
    mask = rasterize([(g, 255)], out_shape=(h, w), transform=tr, fill=0, dtype="uint8", all_touched=False)
    prof = dict(driver="GTiff", width=w, height=h, count=5, dtype="uint8", crs=ds0.crs, transform=tr,
                compress="deflate", predictor=2, nodata=None)
    if w >= 256 and h >= 256:
        prof.update(tiled=True, blockxsize=256, blockysize=256)
    return np.concatenate([data.astype("uint8"), mask[None]], axis=0), prof


def run_naip(args, fields: gpd.GeoDataFrame, out_dir: Path) -> None:
    pairs = naip_pairs(sorted(int(y) for y in fields["year"].unique()), args.naip_years, args.match)
    if not pairs:
        sys.exit(f"no field year matches NAIP years {args.naip_years} with --match {args.match}")
    fl = fields.to_crs(4326)
    if args.plan:
        for ny in sorted(set(pairs.values())):
            ys = [y for y, n in pairs.items() if n == ny]
            sel = fl[fl["year"].isin(ys)]
            km2 = fields[fields["year"].isin(ys)].to_crs(5070).area.sum() / 1e6
            log(f"naip {ny}: survey years {ys}, {len(sel):,} fields, {km2:,.0f} km2 "
                f"(about {km2 * 2.78e6 * 5 / 1e9 * 1.5:.0f} GB of 5-band chips before compression)")
        return
    import planetary_computer
    import pystac_client
    import rasterio
    from shapely.geometry import shape

    cat = pystac_client.Client.open(PC_STAC)
    local = threading.local()

    def open_href(href):
        cache = getattr(local, "cache", None)
        if cache is None:
            cache = local.cache = {}
        if href not in cache or time.time() - cache[href][1] > 1800:  # SAS tokens expire: re-sign
            if href in cache:
                cache[href][0].close()
            if len(cache) > 8:
                old = min(cache, key=lambda k: cache[k][1])
                cache.pop(old)[0].close()
            cache[href] = (retry(lambda: rasterio.open(planetary_computer.sign(href)), what="naip open"), time.time())
        return cache[href][0]

    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
               CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
    for ny in sorted(set(pairs.values())):
        ys = [y for y, n in pairs.items() if n == ny]
        sel = fl[fl["year"].isin(ys)].reset_index(drop=True)
        items = retry(lambda: list(cat.search(collections=["naip"], bbox=list(sel.total_bounds),
                                              datetime=f"{ny}-01-01/{ny}-12-31").items()), what="naip search")
        items = [it for it in items if str(it.properties.get("naip:state", "ut")).lower() == "ut"]
        if not items:
            log(f"naip {ny}: no items found in Planetary Computer; skipped")
            continue
        foot = gpd.GeoDataFrame({"href": [it.assets["image"].href for it in items],
                                 "item": [it.id for it in items],
                                 "epsg": [it.properties.get("proj:epsg") for it in items]},
                                geometry=[shape(it.geometry) for it in items], crs=4326)
        tree = shapely.STRtree(foot.geometry.values)
        fi, ii = tree.query(sel.geometry.values, predicate="intersects")
        ov = pd.DataFrame({"f": fi, "i": ii})
        ov["a"] = shapely.area(shapely.intersection(sel.geometry.values[fi], foot.geometry.values[ii]))
        home = ov.sort_values("a", ascending=False).drop_duplicates("f").set_index("f")["i"]
        d = out_dir / "naip" / str(ny)
        log(f"naip {ny}: {len(items):,} items, {len(sel):,} fields of years {ys} "
            f"({len(sel) - len(home):,} outside every item)")
        by_item = {}
        for f, i in home.items():
            by_item.setdefault(int(i), []).append(int(f))
        if args.limit:
            by_item = dict(list(by_item.items())[:args.limit])

        def one(i):
            rows = []
            with rasterio.Env(**env):
                for f in by_item[i]:
                    r = sel.iloc[f]
                    path = d / str(r["year"]) / str(int(r["OBJECTID"]) // 1000) / f"{int(r['OBJECTID'])}.tif"
                    rec = {"field": r["id"], "year": int(r["year"]), "naip_year": ny, "item": foot.at[i, "item"],
                           "path": str(path.relative_to(out_dir))}
                    if path.exists():
                        rows.append(rec | {"status": "exists"})
                        continue
                    cover = ov.loc[ov["f"] == f, "i"].tolist()
                    hrefs = [foot.at[i, "href"]] + [foot.at[k, "href"] for k in cover
                                                    if k != i and foot.at[k, "epsg"] == foot.at[i, "epsg"]]
                    try:
                        dsets = [open_href(h) for h in hrefs]
                        arr, prof = naip_chip(dsets, lambda crs: gpd.GeoSeries([r.geometry], crs=4326).to_crs(crs).iloc[0],
                                              args.buffer_m)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with rasterio.open(path, "w", **prof) as dst:
                            dst.write(arr)
                        rows.append(rec | {"status": "ok", "n_items": len(hrefs), "width": prof["width"],
                                           "height": prof["height"], "field_px": int((arr[4] > 0).sum())})
                    except Exception as e:
                        rows.append(rec | {"status": f"error: {str(e)[:200]}"})
            return rows

        out_rows, done = [], 0
        with ThreadPoolExecutor(args.workers) as ex:
            for fut in as_completed([ex.submit(one, i) for i in by_item]):
                out_rows += fut.result()
                done += 1
                if done % 25 == 0 or done == len(by_item):
                    log(f"naip {ny}: {done:,}/{len(by_item):,} items, {len(out_rows):,} fields")
        out_rows += [{"field": sel.at[f, "id"], "year": int(sel.at[f, "year"]), "naip_year": ny,
                      "status": "no NAIP item"} for f in sorted(set(range(len(sel))) - set(home.index))]
        idx = pd.DataFrame(out_rows)
        p = out_dir / "naip" / f"index_{ny}.parquet"
        if p.exists():  # keep rows of earlier runs for fields not touched now
            old = pd.read_parquet(p)
            idx = pd.concat([old[~old["field"].isin(idx["field"])], idx], ignore_index=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        idx.to_parquet(p, index=False)
        log(f"naip {ny}: index {p} ({idx['status'].str.split(':').str[0].value_counts().to_dict()})")


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["aef", "tessera", "naip"])
    ap.add_argument("--graph", type=Path, required=True, help="graph folder from build_utah_simple.py")
    ap.add_argument("--out", type=Path, help="output folder (default <graph>/features)")
    ap.add_argument("--years", nargs="+", type=int, help="field survey years (default: all in the graph)")
    ap.add_argument("--landuse", nargs="+", default=["Agricultural"], help="WRLU Landuse values to keep")
    ap.add_argument("--huc12", nargs="+", help="only fields in HUC12s starting with these codes (for tests)")
    ap.add_argument("--plan", action="store_true", help="print what would be fetched and exit")
    ap.add_argument("--limit", type=int, help="fetch at most this many blocks / tiles / NAIP items per year (tests)")
    ap.add_argument("--workers", type=int, default=8, help="parallel requests (default 8)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"], help="embedding value type")
    ap.add_argument("--ee-project", help="aef: Google Cloud project registered for Earth Engine")
    ap.add_argument("--block-px", type=int, default=384, help="aef: block size in pixels (384 -> 38 MB per request)")
    ap.add_argument("--raw-dir", help="tessera: optional Zarr chunk cache folder")
    ap.add_argument("--naip-years", nargs="+", type=int, default=[2021, 2024], help="naip: flown years")
    ap.add_argument("--match", choices=["exact", "nearest"], default="exact", help="naip: field year -> NAIP year")
    ap.add_argument("--buffer-m", type=float, default=10.0, help="naip: metres added around the field box")
    args = ap.parse_args()
    if args.source == "aef" and not args.plan and not args.ee_project:
        ap.error("aef needs --ee-project")
    out_dir = args.out or args.graph / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fields = load_fields(args.graph, args.years, args.landuse, args.huc12)
    log(f"{len(fields):,} fields ({', '.join(args.landuse)}) in years "
        f"{sorted(fields['year'].unique().tolist())}")
    if fields.empty:
        return 1
    {"aef": run_aef, "tessera": run_tessera, "naip": run_naip}[args.source](args, fields, out_dir)
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
