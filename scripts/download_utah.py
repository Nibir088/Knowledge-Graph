#!/usr/bin/env python3
"""Download the Utah water layers for the Utah hydrology graph (scripts/build_utah_graph.py).

All layers come from the State of Utah ArcGIS Online server (services.arcgis.com/ZzrwjTRez6FJiOq4):

  wrlu                 Water Related Land Use (Utah Division of Water Resources), one polygon per field /
                       land-use area: crop (Description), CropGroup, IRR_Method, LU_Group, Acres, Basin ...
  points_of_diversion  Points of Diversion (Utah Division of Water Rights): one row per water right and
                       point; TYPE = Underground (well), Surface, Spring, ...; WRNUM, CFS, ACFT, USES, STATUS
  place_of_use         Place of Use, irrigation (Division of Water Rights): polygons with WRNUMS
  aquifers             Aquifer Areas (Utah Geological Survey): valley-fill aquifers
  network_nodes        Water Right Distribution Network: nodes (NodeType, NodeName, NodeId)
  network_lines        ... lines between nodes (FromNode, ToNode, FlowlineType, NHDId)
  network_fields       ... polygons served by the network (NodeId, DistributionSystem)
  network_paths        ... table: which water right uses which network path (wrnum, SystemId)
  wrlu_2017 ... wrlu_2024  earlier WRLU years, same columns (only when named in --layers)

    python scripts/download_utah.py --out raw/utah
    python scripts/download_utah.py --out raw/utah --bbox -112.3 39.7 -111.0 41.0 --layers wrlu place_of_use
    python scripts/download_utah.py --out raw/utah --layers wrlu_2024 wrlu_2023 wrlu_2022 wrlu_2021

Writes <out>/<layer>.parquet (GeoParquet, EPSG:4326; network_paths has no geometry) and
<out>/download_meta.json (source URL, row count and date of each layer). --bbox keeps features that
intersect the box (lon/lat), for a pilot area. Existing files are skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

BASE = "https://services.arcgis.com/ZzrwjTRez6FJiOq4/ArcGIS/rest/services"
LAYERS = {   # name -> (service, layer id or None = first layer of the service)
    "wrlu": ("WaterRelatedLandUse_2025", 27),
    # earlier WRLU years (same columns); not downloaded unless named in --layers
    "wrlu_2024": ("WRLU_2024_Publish", None),
    "wrlu_2023": ("WaterRelatedLandUse_2023", None),
    "wrlu_2022": ("WaterRelatedLandUse_2022", None),
    "wrlu_2021": ("Water_Related_Land_Use_(2021)", None),
    "wrlu_2020": ("Water_Related_Land_Use_(2020)", None),
    "wrlu_2019": ("WaterRelatedLandUse_2019", None),
    "wrlu_2018": ("Water_Related_Land_Use_Statewide_2018", None),
    "wrlu_2017": ("Water_Related_Land_Use_Statewide_2017_1", None),
    "points_of_diversion": ("Utah_Points_of_Diversion", 0),
    "place_of_use": ("Utah_Place_of_Use_Irrigation", 0),
    "aquifers": ("Aquifer_Areas", None),
    "network_nodes": ("Utah_Water_Right_Distribution_Network", 0),
    "network_lines": ("Utah_Water_Right_Distribution_Network", 1),
    "network_fields": ("Utah_Water_Right_Distribution_Network", 2),
    "network_paths": ("Utah_Water_Right_Distribution_Network", 4),
}


def log(msg):
    print(msg, flush=True)


def get(session, url, params=None, tries=5):
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=180)
            r.raise_for_status()
            d = r.json()
            if isinstance(d, dict) and "error" in d:
                raise RuntimeError(d["error"])
            return d
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            log(f"  retry {k + 1} after {e}")
            time.sleep(5 * (k + 1))


def layer_url(session, service, layer):
    root = f"{BASE}/{service}/FeatureServer"
    if layer is None:
        layer = get(session, root, {"f": "json"})["layers"][0]["id"]
    return f"{root}/{layer}"


def download_layer(session, url, bbox=None, where="1=1"):
    meta = get(session, url, {"f": "json"})
    oid = meta.get("objectIdField") or "OBJECTID"
    page = int(meta.get("maxRecordCount") or 1000)
    spatial = bool(meta.get("geometryType"))
    base = {"where": where, "outFields": "*", "orderByFields": oid, "resultRecordCount": page}
    if spatial:
        base.update({"outSR": 4326, "f": "geojson"})
        if bbox:
            base.update({"geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope",
                         "inSR": 4326, "spatialRel": "esriSpatialRelIntersects"})
    else:
        base.update({"f": "json"})
    try:
        count = get(session, f"{url}/query", {k: v for k, v in base.items()
                                              if k not in ("orderByFields", "resultRecordCount", "outSR")}
                    | {"returnCountOnly": "true", "f": "json"}, tries=2).get("count")
    except Exception:  # noqa: BLE001  some services refuse a count with a bbox; paging still works
        count = None
    log(f"  {count if count is not None else '?'} features, {page} per request")
    frames, off = [], 0
    while True:
        d = get(session, f"{url}/query", base | {"resultOffset": off})
        feats = d.get("features", [])
        if not feats:
            break
        if spatial:
            frames.append(gpd.GeoDataFrame.from_features(feats, crs=4326))
        else:
            frames.append(pd.DataFrame([f["attributes"] for f in feats]))
        off += len(feats)
        if off % (page * 20) == 0:
            log(f"  {off:,} / {count or '?'}")
        if not (d.get("exceededTransferLimit") or d.get("properties", {}).get("exceededTransferLimit")) \
                and len(feats) < page:
            break
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if spatial and len(df):
        df = gpd.GeoDataFrame(df, geometry="geometry", crs=4326)
    return df, count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("raw/utah"))
    ap.add_argument("--layers", nargs="+", default=[k for k in LAYERS if not k.startswith("wrlu_")],
                    choices=list(LAYERS), help="default: all but the earlier WRLU years (wrlu_2017 ... wrlu_2024)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    ap.add_argument("--wrlu-service", default=None,
                    help="another WRLU year, as 'Service/FeatureServer/<layer>' (default: 2025 statewide)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta_f = args.out / "download_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    s = requests.Session()
    for name in args.layers:
        out = args.out / f"{name}.parquet"
        if out.exists() and not args.force:
            log(f"[utah] {name}: exists, skipped")
            continue
        if name == "wrlu" and args.wrlu_service:
            url = f"{BASE}/{args.wrlu_service}"
        else:
            url = layer_url(s, *LAYERS[name])
        log(f"[utah] {name}: {url}")
        t = time.time()
        df, count = download_layer(s, url, bbox=args.bbox)
        if len(df) < (count or 0):
            log(f"  WARNING: got {len(df):,} of {count:,}")
        df.to_parquet(out, index=False)
        meta[name] = {"url": url, "rows": len(df), "server_count": count, "bbox": args.bbox,
                      "downloaded": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        meta_f.write_text(json.dumps(meta, indent=2))
        log(f"  wrote {out} ({len(df):,} rows, {time.time() - t:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
