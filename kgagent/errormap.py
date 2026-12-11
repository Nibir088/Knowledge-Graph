"""Map of the AlphaEarth prediction errors: are they clustered in space?

    python -m kgagent map --work graph_UT_state/splits/huc8/agent --task crop --source oof --year 2023 --huc8 16020204

Every field-year of the chosen region and year is drawn with its own polygon on a satellite base map:
green = predicted class is the true class, red = wrong. Hover: field id, true class, predicted class, confidence,
second choice. Grey outline = agricultural field without a prediction in this source (another split).
Only agricultural field-years are drawn.

--source oof   training field-years, out-of-fold AlphaEarth prediction (<work>/oof_<task>.parquet)
--source test  test field-years, AlphaEarth prediction of the kgclassify model (<pred>/pred_<task>.parquet)
Region (one of): --huc8 CODE (8 digits) | --county NAME | --basin NAME. Fields outside the region are not drawn.
Writes <work>/map_<task>_<source>_<year>_<region>.html (open it in a browser).
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from .context import edges

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
GREEN, RED, GREY = "#22c55e", "#ef4444", "#9ca3af"


def predictions(work: Path, task: str, source: str) -> pd.DataFrame:
    st = json.loads((work / "settings.json").read_text())
    if source == "oof":
        d = pd.read_parquet(work / f"oof_{task}.parquet")
    else:
        d = pd.read_parquet(Path(st["pred"]) / f"pred_{task}.parquet")
        d = d[d["split"] == "test"]
    pcols = [c for c in d.columns if c.startswith("p_")]
    P = d[pcols].to_numpy(float)
    o = np.argsort(-P, 1)
    cls = np.array([c[2:] for c in pcols], dtype=object)
    return pd.DataFrame({"id": d["id"].values, "true": d["label"].values, "pred": cls[o[:, 0]],
                         "conf": P[np.arange(len(P)), o[:, 0]], "second": cls[o[:, 1]],
                         "p_second": P[np.arange(len(P)), o[:, 1]]}), Path(st["graph"])


def region_fields(graph: Path, year: int, huc8=None, county=None, basin=None) -> gpd.GeoDataFrame:
    p = graph / "nodes" / "field.parquet"
    cols = ["id", "year", "geometry", "Landuse", "County", "Basin", "Acres"]
    f = gpd.read_parquet(p, columns=[c for c in cols if c in pq.read_schema(p).names])
    f = f[(f["year"] == year) & (f["Landuse"] == "Agricultural")]
    if county:
        f = f[f["County"].astype(str).str.lower() == county.lower()]
    if basin:
        f = f[f["Basin"].astype(str).str.lower() == basin.lower()]
    if huc8:
        cf = edges(graph, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
        hc = edges(graph, "contains", "huc12", "catchment").drop_duplicates("dst").set_index("dst")["src"]
        h12 = f["id"].map(cf).map(hc)
        f = f[h12.astype(str).str[6:14] == str(huc8)]          # "huc12:" + 12 digits; HUC8 = first 8 digits
    return f


def run_map(work, task, source, year, huc8=None, county=None, basin=None, out=None, log=print):
    import folium

    work = Path(work)
    if sum(x is not None for x in (huc8, county, basin)) != 1:
        raise SystemExit("map: give exactly one of --huc8, --county, --basin")
    pred, graph = predictions(work, task, source)
    f = region_fields(graph, year, huc8, county, basin)
    if not len(f):
        raise SystemExit("map: no field of that region and year")
    f = f.merge(pred, on="id", how="left")
    has = f["pred"].notna()
    same = (f["pred"].astype(object).fillna("") == f["true"].astype(object).fillna("")).values
    f["status"] = np.where(~has, "no prediction (other split)", np.where(same, "correct", "error"))
    f = f.to_crs(4326)
    f = f.set_geometry(shapely.set_precision(shapely.force_2d(f.geometry.values), 1e-6))
    for c in ("true", "pred", "second"):
        f[c] = f[c].fillna("")
    f["confidence"] = f["conf"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "")
    f["second choice"] = [f"{s} ({p:.2f})" if s else "" for s, p in zip(f["second"], f["p_second"])]
    f = f.rename(columns={"true": "actual", "pred": "predicted"})
    n, ne = int(has.sum()), int((f["status"] == "error").sum())
    log(f"[map] {len(f):,} fields drawn; {n:,} with a {source} prediction; error rate {ne / max(n, 1):.1%}")

    c = f.geometry.union_all().centroid if hasattr(f.geometry, "union_all") else f.geometry.unary_union.centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=12, tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=20).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets (OSM)", show=False).add_to(m)
    keep = ["id", "status", "actual", "predicted", "confidence", "second choice", "Acres", "geometry"]
    for status, col in (("correct", GREEN), ("error", RED), ("no prediction (other split)", GREY)):
        g = f[f["status"] == status]
        if not len(g):
            continue
        g = g[[k for k in keep if k in g.columns]]
        fill = 0.0 if col == GREY else 0.45
        fg = folium.FeatureGroup(name=f"{status} ({len(g):,})", show=True)
        folium.GeoJson(g.to_json(), style_function=lambda _, col=col, fill=fill: {
            "color": col, "weight": 1.2, "fillColor": col, "fillOpacity": fill},
            tooltip=folium.GeoJsonTooltip(fields=[k for k in keep if k not in ("geometry",) and k in g.columns],
                                          sticky=True)).add_to(fg)
        fg.add_to(m)
    region = huc8 or county or basin
    title = (f"<div style='position:fixed;top:10px;left:50px;z-index:9999;background:white;padding:6px 10px;"
             f"border:1px solid #999;font:13px sans-serif'><b>{task}</b> &middot; {source} &middot; {year} &middot; "
             f"{region}<br><span style='color:{GREEN}'>&#9632;</span> correct {n - ne:,} &nbsp; "
             f"<span style='color:{RED}'>&#9632;</span> error {ne:,} ({ne / max(n, 1):.1%})</div>")
    m.get_root().html.add_child(folium.Element(title))
    folium.LayerControl(collapsed=False).add_to(m)
    out = Path(out) if out else work / f"map_{task}_{source}_{year}_{str(region).replace(' ', '_')}.html"
    m.save(str(out))
    log(f"[map] {out}")
