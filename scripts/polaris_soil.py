#!/usr/bin/env python3
"""POLARIS soil properties (Chaney et al. 2016, 2019) for every field polygon of a Utah graph.

    python scripts/polaris_soil.py --graph graph_UT_state --check          # one tile: is the server and format right?
    python scripts/polaris_soil.py --graph graph_UT_state --workers 6      # all tiles, per-field values
    python scripts/polaris_soil.py --graph graph_UT_state --attach         # also put the soil columns on the field nodes

POLARIS: 30 m (1 arc-second) maps of soil properties for the contiguous US, from SSURGO with machine learning, at six
depths and with a distribution per pixel (mean, mode, p5, p50, p95). Tiles of 1 x 1 degree, GeoTIFF, EPSG:4326, at
  <base-url>/<property>/<stat>/<depth>/lat<S><N>_lon<W><E>.tif        e.g. clay/mean/0_5/lat4041_lon-112-111.tif
Properties used (--props): sand, clay (%), om (organic matter, log10 %), ph, ksat (saturated hydraulic conductivity,
log10 cm/hr), bd (bulk density, g/cm3), theta_s, theta_r (saturated and residual water content, m3/m3).
Depths (--depths): 0_5 5_15 15_30 (cm). Stats (--stats): mean p5 p95.

Per field: the mean of the pixels inside the polygon (rasterized per tile and year; sums and counts are added across
tiles, so a field on a tile edge is whole); a field smaller than one pixel takes the pixel at its representative point.
Log10 properties are averaged in log space, then turned into cm/hr and %.

Outputs in <graph>/features:
  soil/tile_<name>.parquet         per tile (resume: a done tile is skipped)
  soil_fields_layers.parquet       field, one column per property, stat and depth (POLARIS units)
  soil_fields.parquet              field and the 0-30 cm summary used by the models and the agent:
      soil_sand_pct, soil_clay_pct, soil_om_pct, soil_ph, soil_ksat_cmhr, soil_bd, soil_theta_s, soil_theta_r,
      soil_water_storage (theta_s - theta_r, m3/m3), soil_texture (USDA class), and for each property with p5 / p95:
      <name>_p5, <name>_p95 (depth-weighted; the uncertainty range)
--attach adds the soil_fields.parquet columns to <graph>/nodes/field.parquet (soil does not change between years,
each field-year polygon gets its own values).
Needs: rasterio, geopandas (requirements.txt). Downloads stream one tile's layers at a time; --keep-tiles keeps them.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "http://hydrology.cee.duke.edu/POLARIS/PROPERTIES/v1.0"
PROPS = ["sand", "clay", "om", "ph", "ksat", "bd", "theta_s", "theta_r"]
LOG10 = {"om", "ksat"}                                  # stored as log10 in POLARIS
DEPTHS = ["0_5", "5_15", "15_30"]
STATS = ["mean", "p5", "p95"]
NAME = {"sand": "soil_sand_pct", "clay": "soil_clay_pct", "om": "soil_om_pct", "ph": "soil_ph",
        "ksat": "soil_ksat_cmhr", "bd": "soil_bd", "theta_s": "soil_theta_s", "theta_r": "soil_theta_r"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def tile_name(lat, lon):
    return f"lat{lat}{lat + 1}_lon{lon}{lon + 1}"


def url(base, prop, stat, depth, name):
    return f"{base.rstrip('/')}/{prop}/{stat}/{depth}/{name}.tif"


def fetch(base, prop, stat, depth, name, raw: Path):
    """Local path of the tile, downloading it if needed (base can also be a local folder)."""
    if not base.startswith(("http://", "https://")):
        p = Path(base) / prop / stat / depth / f"{name}.tif"
        return p if p.exists() else None
    p = raw / prop / stat / depth / f"{name}.tif"
    if p.exists() and p.stat().st_size > 0:
        return p
    import requests
    p.parent.mkdir(parents=True, exist_ok=True)
    u = url(base, prop, stat, depth, name)
    for t in range(4):
        try:
            with requests.get(u, stream=True, timeout=300) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                tmp = p.with_suffix(".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                tmp.rename(p)
                return p
        except Exception as e:
            if t == 3:
                log(f"  failed {u}: {type(e).__name__}: {e}")
                return None
            time.sleep(5 * (t + 1))


def load_fields(graph: Path, years):
    import geopandas as gpd
    f = gpd.read_parquet(graph / "nodes" / "field.parquet", columns=["id", "year", "geometry"])
    if years:
        f = f[f.year.isin(years)]
    f = f[f.geometry.notna() & ~f.geometry.is_empty].to_crs(4326).reset_index(drop=True)
    pt = f.geometry.representative_point()
    f["px"], f["py"] = pt.x.to_numpy(), pt.y.to_numpy()
    return f


def tiles_for(f):
    b = f.geometry.bounds
    cells = set()
    for x0, y0, x1, y1 in zip(b.minx, b.miny, b.maxx, b.maxy):
        for la in range(math.floor(y0), math.floor(y1) + 1):
            for lo in range(math.floor(x0), math.floor(x1) + 1):
                cells.add((la, lo))
    return sorted(cells)


def layers(a):
    return [(p, s, d) for p in a.props for s in a.stats for d in a.depths]


def do_tile(a, f, la, lo, out: Path):
    """Sums, pixel counts and representative-point values of every layer for the fields touching this tile."""
    import rasterio
    from rasterio.features import rasterize
    name = tile_name(la, lo)
    L = layers(a)
    with ThreadPoolExecutor(a.workers) as ex:
        paths = list(ex.map(lambda x: fetch(a.base_url, *x, name, a.raw_dir), L))
    if not any(paths):
        log(f"{name}: no tiles on the server (outside POLARIS?)")
        pd.DataFrame(columns=["field"]).to_parquet(out, index=False)
        return
    first = next(p for p in paths if p)
    with rasterio.open(first) as src:
        T, H, W = src.transform, src.height, src.width
        x0, y1 = T.c, T.f
        x1, y0 = x0 + T.a * W, y1 + T.e * H
    sub = f.cx[x0:x1, y0:y1]
    if sub.empty:
        pd.DataFrame(columns=["field"]).to_parquet(out, index=False)
        return
    res = {"field": sub.id.to_numpy()}
    lab = np.zeros((H, W), np.int32)
    idx = np.arange(1, len(sub) + 1)
    # one label raster per year: polygons of one year do not overlap
    labs = []
    for _, g in sub.groupby("year"):
        pos = idx[np.searchsorted(sub.index.to_numpy(), g.index.to_numpy())]
        labs.append(rasterize(zip(g.geometry, pos), out_shape=(H, W), transform=T, fill=0, dtype="int32"))
    inside = (sub.px >= x0) & (sub.px < x1) & (sub.py >= y0) & (sub.py < y1)
    col = np.clip(((sub.px - x0) / T.a).astype(int), 0, W - 1).to_numpy()
    row = np.clip(((sub.py - y1) / T.e).astype(int), 0, H - 1).to_numpy()
    for (p, s, d), path in zip(L, paths):
        key = f"{p}_{s}_{d}"
        if path is None:
            continue
        with rasterio.open(path) as src:
            v = src.read(1).astype(np.float64)
            nod = src.nodata
        ok = np.isfinite(v) & ((v != nod) if nod is not None else True) & (v > -9000)
        sums = np.zeros(len(sub) + 1)
        cnt = np.zeros(len(sub) + 1)
        for lab in labs:
            m = ok & (lab > 0)
            sums += np.bincount(lab[m], weights=v[m], minlength=len(sub) + 1)
            cnt += np.bincount(lab[m], minlength=len(sub) + 1)
        ptv = np.where(inside.to_numpy() & ok[row, col], v[row, col], np.nan)
        res[f"{key}__sum"], res[f"{key}__n"], res[f"{key}__pt"] = sums[1:], cnt[1:], ptv
    pd.DataFrame(res).to_parquet(out, index=False)
    if not a.keep_tiles and a.base_url.startswith("http"):
        for path in paths:
            if path:
                path.unlink(missing_ok=True)
    log(f"{name}: {len(sub):,} fields")


def texture(sand, clay):
    """USDA texture class from sand and clay (%)."""
    out = np.full(len(sand), None, dtype=object)
    for i, (sa, cl) in enumerate(zip(sand, clay)):
        if not (np.isfinite(sa) and np.isfinite(cl)):
            continue
        si = 100 - sa - cl
        if si + 1.5 * cl < 15:
            t = "sand"
        elif si + 2 * cl < 30:
            t = "loamy sand"
        elif cl >= 40 and si >= 40:
            t = "silty clay"
        elif cl >= 40 and sa <= 45:
            t = "clay"
        elif cl >= 35 and sa > 45:
            t = "sandy clay"
        elif cl >= 27 and sa <= 20:
            t = "silty clay loam"
        elif cl >= 27 and sa <= 45:
            t = "clay loam"
        elif cl >= 20 and si < 28 and sa > 45:
            t = "sandy clay loam"
        elif si >= 80 and cl < 12:
            t = "silt"
        elif si >= 50:
            t = "silt loam"
        elif cl >= 7 and si >= 28 and sa <= 52:
            t = "loam"
        else:
            t = "sandy loam"
        out[i] = t
    return out


def merge(a, soil_dir: Path, feat: Path):
    parts = [pd.read_parquet(p) for p in sorted(soil_dir.glob("tile_*.parquet"))]
    parts = [p for p in parts if len(p)]
    if not parts:
        sys.exit("no tile results to merge")
    D = pd.concat(parts, ignore_index=True)
    sums = [c for c in D.columns if c.endswith(("__sum", "__n"))]
    pts = [c for c in D.columns if c.endswith("__pt")]
    G = D.groupby("field")[sums].sum().join(D.groupby("field")[pts].first())
    out = pd.DataFrame(index=G.index)
    for p, s, d in layers(a):
        k = f"{p}_{s}_{d}"
        if f"{k}__sum" not in G:
            continue
        m = np.where(G[f"{k}__n"] > 0, G[f"{k}__sum"] / G[f"{k}__n"].where(G[f"{k}__n"] > 0), G[f"{k}__pt"])
        out[k] = m
    out.reset_index().to_parquet(feat / "soil_fields_layers.parquet", index=False)
    # 0-30 cm summary, depth-weighted
    thick = {"0_5": 5, "5_15": 10, "15_30": 15, "30_60": 30, "60_100": 40, "100_200": 100}
    S = pd.DataFrame(index=out.index)
    for p in a.props:
        for s in a.stats:
            cols = [(f"{p}_{s}_{d}", thick[d]) for d in a.depths if f"{p}_{s}_{d}" in out]
            if not cols:
                continue
            V = np.stack([out[c].to_numpy() for c, _ in cols], 1)
            w = np.array([t for _, t in cols], float)
            ok = np.isfinite(V)
            val = np.nansum(np.where(ok, V, 0) * w, 1) / np.where(ok.any(1), (ok * w).sum(1), np.nan)
            if p in LOG10:
                val = 10 ** val
            S[NAME[p] + ("" if s == "mean" else f"_{s}")] = val
    if {"soil_theta_s", "soil_theta_r"} <= set(S):
        S["soil_water_storage"] = S.soil_theta_s - S.soil_theta_r
    if {"soil_sand_pct", "soil_clay_pct"} <= set(S):
        S["soil_texture"] = texture(S.soil_sand_pct.to_numpy(), S.soil_clay_pct.to_numpy())
    S = S.round(4).reset_index()
    S.to_parquet(feat / "soil_fields.parquet", index=False)
    num = [c for c in S.columns if c not in ("field", "soil_texture")]
    log(f"soil_fields.parquet: {len(S):,} fields, {S[num[0]].notna().mean():.1%} with values; "
        + ", ".join(f"{c} median {np.nanmedian(S[c]):.2f}" for c in num[:6]))
    if "soil_texture" in S:
        log("texture: " + ", ".join(f"{k} {v:.0%}" for k, v in S.soil_texture.value_counts(normalize=True).head(6).items()))
    return S


def attach(graph: Path, S: pd.DataFrame):
    import geopandas as gpd
    fp = graph / "nodes" / "field.parquet"
    f = gpd.read_parquet(fp)
    S = S.set_index("field")
    for c in S.columns:
        f[c] = f["id"].map(S[c])
        if c != "soil_texture":
            f[c] = f[c].astype("float32")
    f.to_parquet(fp)
    log(f"field.parquet: + {len(S.columns)} soil columns, field-years with a value {f['id'].isin(S.index).mean():.1%}")


def check(a, f):
    import rasterio
    la, lo = math.floor(np.median(f.py)), math.floor(np.median(f.px))
    name = tile_name(la, lo)
    for p, s, d in [("clay", "mean", "0_5"), ("ksat", "p95", "15_30")]:
        log(f"check {url(a.base_url, p, s, d, name)}")
        path = fetch(a.base_url, p, s, d, name, a.raw_dir)
        if path is None:
            sys.exit("could not get the tile: check --base-url (open it in a browser and look at the folder names)")
        with rasterio.open(path) as src:
            v = src.read(1)
            ok = np.isfinite(v) & (v > -9000)
            log(f"  ok: {src.width} x {src.height}, {src.crs}, pixel {src.transform.a:.6f} deg, nodata {src.nodata}, "
                f"{path.stat().st_size / 1e6:.1f} MB; values {np.nanmin(v[ok]):.2f} .. {np.nanmax(v[ok]):.2f} "
                f"(median {np.nanmedian(v[ok]):.2f})")
    n = len(tiles_for(f))
    log(f"{len(f):,} field polygons on {n} tiles; a full run downloads {n * len(layers(a))} files "
        f"({len(a.props)} properties x {len(a.stats)} stats x {len(a.depths)} depths per tile)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--years", type=int, nargs="*", help="field years (default: all in the graph)")
    ap.add_argument("--props", nargs="+", default=PROPS, choices=PROPS)
    ap.add_argument("--depths", nargs="+", default=DEPTHS, choices=["0_5", "5_15", "15_30", "30_60", "60_100", "100_200"])
    ap.add_argument("--stats", nargs="+", default=STATS, choices=["mean", "mode", "p5", "p50", "p95"])
    ap.add_argument("--base-url", default=BASE, help="POLARIS properties root (or a local folder with the same layout)")
    ap.add_argument("--raw-dir", type=Path, help="where tiles are downloaded (default <graph>/raw_polaris)")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads")
    ap.add_argument("--keep-tiles", action="store_true")
    ap.add_argument("--check", action="store_true", help="download one tile of two layers and stop")
    ap.add_argument("--attach", action="store_true", help="add the soil columns to nodes/field.parquet")
    a = ap.parse_args()
    if "mean" not in a.stats:
        a.stats = ["mean"] + a.stats
    a.raw_dir = a.raw_dir or a.graph / "raw_polaris"
    feat = a.graph / "features"
    soil_dir = feat / "soil"
    soil_dir.mkdir(parents=True, exist_ok=True)
    f = load_fields(a.graph, a.years)
    log(f"{len(f):,} field polygons ({', '.join(f'{y}: {c:,}' for y, c in f.year.value_counts().sort_index().items())})")
    if a.check:
        return check(a, f)
    cells = tiles_for(f)
    log(f"{len(cells)} tiles of 1 x 1 degree, {len(layers(a))} layers each")
    for i, (la, lo) in enumerate(cells, 1):
        out = soil_dir / f"tile_{tile_name(la, lo)}.parquet"
        if out.exists():
            continue
        log(f"tile {i}/{len(cells)} {tile_name(la, lo)}")
        do_tile(a, f, la, lo, out)
    S = merge(a, soil_dir, feat)
    if a.attach:
        attach(a.graph, S)


if __name__ == "__main__":
    main()
