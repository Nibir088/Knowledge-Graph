"""Map of the AlphaEarth prediction errors with the field's shape and its network: are the errors clustered?

    python -m kgagent map --work graph_UT_state/splits/huc8/agent --source oof --year 2023 --huc8 16020204

Prediction shown: the BASE AlphaEarth prediction (no network, no agent).
  --source oof   training field-years, out-of-fold AlphaEarth prediction (<work>/oof_<task>.parquet)
  --source test  test field-years, AlphaEarth prediction of the kgclassify model (<pred>/pred_<task>.parquet)
Region (one of): --huc8 CODE (8 digits) | --county NAME | --basin NAME; one --year. Only agricultural field-years.
Tasks: crop, irrigation and fallow by default (--task to choose); each task has its own field layers and its own
catchment / HUC12 error-rate layers; the hover shows every task.

Layers (each can be switched on / off; hover for details)
  fields            per task: green = predicted class is the true class, red = wrong; grey outline = no prediction
                    in this source (another split). Hover, per task: actual -> predicted (confidence) OK / WRONG and
                    the second choice; size and shape;
                    catchment (with its mean annual rain and max elevation in m), HUC12, place(s) of use and their water
                    rights, delivery area.
  catchments        NHDPlus catchments of the region's fields, shaded by the error rate of their fields (white 0% ->
                    red 100%; outline only when fewer than 3 predicted fields). Hover: rain, temperature, elevation,
                    slope, stream order, number of fields and errors.
  HUC12             the same for HUC12s.
  places of use     water-right place-of-use polygons covering the fields (hover: water rights, type, acres)
  delivery areas    canal delivery areas covering the fields (hover: distribution system)
  diversion points  points of diversion in the region's catchments (hover: water right, type, status, priority,
                    uses, source); orange = active, grey = not active
  streams           NHDPlus flowlines of the region's catchments (hover: name, stream order)
Field shape (computed in EPSG:5070, metres): acres, perimeter, compactness = 4 pi area / perimeter^2 (1 = circle,
near 0 = thin or irregular), elongation = long / short side of the minimum rotated rectangle, parts = polygon parts.
The box at the top left gives the error rate per task: overall, by field size and by compactness.
Writes <work>/map_<source>_<year>_<region>.html (open it in a browser).
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from .context import INACTIVE, edges

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
GREEN, RED, GREY = "#22c55e", "#ef4444", "#9ca3af"
AREA_CRS = 5070
SIZE_BINS = [0, 2, 5, 10, 20, 40, 80, np.inf]
COMPACT_BINS = [0, 0.3, 0.5, 0.65, 0.75, 1.01]


def read_nodes(graph: Path, t: str, cols, ids=None) -> gpd.GeoDataFrame:
    p = graph / "nodes" / f"{t}.parquet"
    if not p.exists():
        return None
    names = pq.read_schema(p).names
    g = gpd.read_parquet(p, columns=[c for c in cols if c in names])
    return g[g["id"].isin(ids)] if ids is not None else g


def predictions(work: Path, task: str, source: str):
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
    r = np.arange(len(P))
    return pd.DataFrame({"id": d["id"].values, "true": d["label"].values, "pred": cls[o[:, 0]],
                         "conf": P[r, o[:, 0]], "second": cls[o[:, 1]], "p_second": P[r, o[:, 1]]}), Path(st["graph"])


def shape_metrics(g: gpd.GeoDataFrame) -> pd.DataFrame:
    m = g.geometry.to_crs(AREA_CRS)
    area, per = m.area.values, m.length.values
    rect = shapely.oriented_envelope(m.values)
    xy = [np.asarray(r.exterior.coords) if r.geom_type == "Polygon" else None for r in rect]
    elong = []
    for c in xy:
        if c is None or len(c) < 4:
            elong.append(np.nan)
            continue
        a, b = np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))
        elong.append(max(a, b) / max(min(a, b), 1e-9))
    return pd.DataFrame({"acres_calc": area / 4046.8564, "perimeter_m": per,
                         "compactness": 4 * np.pi * area / np.maximum(per, 1e-9) ** 2, "elongation": elong,
                         "parts": shapely.get_num_geometries(m.values)}, index=g.index)


def to_map(g: gpd.GeoDataFrame, tol_m=0.0) -> gpd.GeoDataFrame:
    g = g.copy()
    if tol_m:
        g = g.set_geometry(g.geometry.to_crs(AREA_CRS).simplify(tol_m)).to_crs(4326)
    else:
        g = g.to_crs(4326)
    g = g.set_geometry(shapely.set_precision(shapely.force_2d(g.geometry.values), 1e-6))
    g = g[~g.geometry.is_empty]
    for c in g.columns:
        if c != "geometry":
            g[c] = g[c].map(lambda v: (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}")
                            if isinstance(v, (float, np.floating)) and pd.notna(v) else
                            ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)))
    return g


def shade(rate):
    """white (0) -> red (1)."""
    r = 0 if pd.isna(rate) else float(rate)
    return f"#{255:02x}{int(255 * (1 - r)):02x}{int(255 * (1 - r)):02x}"


def add_layer(m, g, name, style, fields, show=False, marker=None):
    import folium
    if g is None or not len(g):
        return
    fg = folium.FeatureGroup(name=f"{name} ({len(g):,})", show=show)
    kw = {"marker": marker} if marker is not None else {}
    folium.GeoJson(g.to_json(), style_function=style, **kw,
                   tooltip=folium.GeoJsonTooltip(fields=[f for f in fields if f in g.columns], sticky=True)).add_to(fg)
    fg.add_to(m)


TASK_ORDER = ["crop", "irrigation", "fallow"]


def run_map(work, tasks, source, year, huc8=None, county=None, basin=None, out=None, log=print):
    import folium

    work = Path(work)
    if sum(x is not None for x in (huc8, county, basin)) != 1:
        raise SystemExit("map: give exactly one of --huc8, --county, --basin")
    tasks = [t for t in TASK_ORDER if t in tasks] + [t for t in tasks if t not in TASK_ORDER]
    preds = {}
    for t in tasks:
        preds[t], graph = predictions(work, t, source)

    # ---- fields of the region and year
    f = read_nodes(graph, "field", ["id", "year", "geometry", "Landuse", "County", "Basin", "Acres", "Description"])
    f = f[(f["year"] == year) & (f["Landuse"] == "Agricultural")]
    cf = edges(graph, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
    hc = edges(graph, "contains", "huc12", "catchment").drop_duplicates("dst").set_index("dst")["src"]
    f["catchment"] = f["id"].map(cf)
    f["huc12_id"] = f["catchment"].map(hc)
    if county:
        f = f[f["County"].astype(str).str.lower() == county.lower()]
    if basin:
        f = f[f["Basin"].astype(str).str.lower() == basin.lower()]
    if huc8:
        f = f[f["huc12_id"].astype(str).str[6:14] == str(huc8)]          # "huc12:" + 12 digits
    if not len(f):
        raise SystemExit("map: no agricultural field of that region and year")
    f = f.reset_index(drop=True)
    has_any = np.zeros(len(f), bool)
    for t in tasks:
        d = f[["id"]].merge(preds[t], on="id", how="left")
        has = d["pred"].notna().values
        same = (d["pred"].astype(object).fillna("") == d["true"].astype(object).fillna("")).values
        f[f"{t}_status"] = np.where(~has, "", np.where(same, "correct", "error"))
        f[f"{t}_err"] = np.where(has, ~same, np.nan)
        f[t] = [("" if not h else f"{a} -> {p} ({c:.2f}) {'OK' if ok else 'WRONG'}; 2nd {s2} ({c2:.2f})")
                for h, a, p, c, ok, s2, c2 in zip(has, d["true"], d["pred"], d["conf"], same, d["second"], d["p_second"])]
        has_any |= has
    f = pd.concat([f, shape_metrics(f)], axis=1)

    # ---- network around the fields
    pou_cov = edges(graph, "covers", "place_of_use", "field")
    pou_cov = pou_cov[pou_cov["dst"].isin(f["id"])]
    pou = read_nodes(graph, "place_of_use", ["id", "geometry", "WRNUMS", "POU_TYPE", "ACRES", "SOURCE"],
                     set(pou_cov["src"]))
    wr_of = pou.set_index("id")["WRNUMS"].astype(str) if pou is not None and "WRNUMS" in pou else pd.Series(dtype=str)
    pf = pou_cov.assign(wr=pou_cov["src"].map(wr_of)).groupby("dst").agg(
        place_of_use=("src", lambda s: ", ".join(sorted(set(map(str, s))))[:200]),
        water_rights=("wr", lambda s: ", ".join(sorted(set(", ".join(s.dropna()).split(", ")) - {""}))[:200]))
    da_cov = edges(graph, "covers", "delivery_area", "field")
    da_cov = da_cov[da_cov["dst"].isin(f["id"])]
    da = read_nodes(graph, "delivery_area", ["id", "geometry", "DistributionSystem"], set(da_cov["src"]))
    da_name = da.set_index("id")["DistributionSystem"].astype(str) if da is not None and "DistributionSystem" in da \
        else pd.Series(dtype=str)
    df_ = da_cov.assign(n=da_cov["src"].map(da_name).fillna(da_cov["src"])).groupby("dst")["n"].agg(
        lambda s: ", ".join(sorted(set(s)))[:200]).rename("delivery_area")
    f = f.merge(pf, left_on="id", right_index=True, how="left").merge(df_, left_on="id", right_index=True, how="left")

    cat_cols = ["id", "geometry", "NHDPlusID", "AreaSqKm", "precip_mm_yr", "temp_c_yr", "MaxElevSmo", "Slope",
                "StreamOrde"]
    cat = read_nodes(graph, "catchment", cat_cols, set(f["catchment"].dropna()))
    h12 = read_nodes(graph, "huc12", ["id", "geometry", "name", "huc12", "areaacres"], set(f["huc12_id"].dropna()))
    if cat is not None:
        f = f.merge(cat.drop(columns="geometry").add_prefix("c_"), left_on="catchment", right_on="c_id", how="left")
    if h12 is not None:
        f["huc12"] = f["huc12_id"].map(pd.Series(h12["name"].astype(str).values + " (" + h12["id"].str[6:].values + ")",
                                                 index=h12["id"].values))
    cd = edges(graph, "contains", "catchment", "diversion_point")
    dp_ids = set(cd.loc[cd["src"].isin(set(f["catchment"].dropna())), "dst"])
    dp = read_nodes(graph, "diversion_point", ["id", "geometry", "WRNUM", "TYPE", "STATUS", "PRIORITY", "USES",
                                                "SOURCE", "CFS", "ACFT"], dp_ids)
    fl = None
    if cat is not None and "NHDPlusID" in cat:
        fl = read_nodes(graph, "flowline", ["id", "geometry", "NHDPlusID", "GNIS_Name", "StreamOrde", "ftype_name"])
        fl = fl[fl["NHDPlusID"].isin(set(cat["NHDPlusID"]))] if fl is not None else None
    rates = {t: {k: int((f[f"{t}_status"] == k).sum()) for k in ("correct", "error")} for t in tasks}
    log(f"[map] {len(f):,} fields; " + "; ".join(f"{t}: {r['error']:,} / {r['correct'] + r['error']:,} wrong"
                                                  for t, r in rates.items()) +
        f"; {0 if cat is None else len(cat):,} catchments, {0 if pou is None else len(pou):,} places of use, "
        f"{0 if dp is None else len(dp):,} diversion points")

    # ---- summary: error rate by size and compactness, one column per task
    def by(col, bins, fmt):
        cut = pd.cut(f[col], bins, right=False)
        rows = []
        for iv in cut.cat.categories:
            sel = (cut == iv).values
            if not sel.any():
                continue
            cells = []
            for t in tasks:
                e = f.loc[sel, f"{t}_err"].dropna()
                cells.append(f"<td>{e.mean():.0%} <span style='color:#777'>({len(e):,})</span></td>" if len(e) else "<td></td>")
            rows.append(f"<tr><td>{fmt(iv)}</td>{''.join(cells)}</tr>")
        return "".join(rows)

    head_row = "".join(f"<th>{t}</th>" for t in tasks)
    total_row = "".join(f"<td><b>{r['error'] / max(r['correct'] + r['error'], 1):.0%}</b> "
                        f"<span style='color:#777'>({r['correct'] + r['error']:,})</span></td>" for r in rates.values())
    size_rows = by("acres_calc", SIZE_BINS, lambda iv: f"{iv.left:g}-{iv.right:g} ac" if np.isfinite(iv.right)
                   else f"&ge;{iv.left:g} ac")
    comp_rows = by("compactness", COMPACT_BINS, lambda iv: f"{iv.left:.2f}-{min(iv.right, 1):.2f}")

    # ---- map
    if "c_MaxElevSmo" in f:
        f["c_MaxElevSmo"] = f["c_MaxElevSmo"] / 100                   # NHDPlus: centimetres -> metres
    cols = ["id", *tasks, *[f"{t}_status" for t in tasks], "acres_calc", "perimeter_m", "compactness", "elongation",
            "parts", "Description", "catchment", "c_precip_mm_yr", "c_MaxElevSmo", "huc12", "place_of_use",
            "water_rights", "delivery_area", "geometry"]
    fm = to_map(gpd.GeoDataFrame(f[[k for k in cols if k in f.columns]], geometry="geometry", crs=f.crs).rename(
        columns={"acres_calc": "acres", "c_precip_mm_yr": "rain_mm_yr", "c_MaxElevSmo": "max_elev_m"}), tol_m=0.5)
    c = shapely.centroid(shapely.union_all(f.to_crs(4326).geometry.values))
    m = folium.Map(location=[c.y, c.x], zoom_start=12, tiles=None, control_scale=True, prefer_canvas=True)
    folium.TileLayer(tiles=ESRI, attr="Esri World Imagery", name="Satellite (Esri)", max_zoom=20).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets (OSM)", show=False).add_to(m)

    # network layers first (below the fields): error rate per catchment / HUC12, one layer per task
    for g, key, name, flds in ((h12, "huc12_id", "HUC12", ["name", "huc12", "fields", "predicted", "errors", "error_rate"]),
                               (cat, "catchment", "catchments", ["id", "fields", "predicted", "errors", "error_rate",
                                                                 "precip_mm_yr", "temp_c_yr", "MaxElevSmo", "Slope",
                                                                 "StreamOrde", "AreaSqKm"])):
        if g is None:
            continue
        for t in tasks:
            st = f.groupby(key).agg(fields=("id", "size"), predicted=(f"{t}_err", "count"), errors=(f"{t}_err", "sum"))
            st = st.reindex(g["id"])
            rnum = np.where(st["predicted"].fillna(0).values >= 3, st["errors"].values / np.maximum(
                st["predicted"].fillna(0).values, 1), np.nan)
            rate = pd.Series(rnum, index=g["id"].values)
            gg = g.assign(fields=st["fields"].values, predicted=st["predicted"].values, errors=st["errors"].values,
                          error_rate=[f"{r:.0%}" if pd.notna(r) else "" for r in rnum])
            style = (lambda x, rate=rate: {"color": "#111827", "weight": 1,
                                           "fillColor": shade(rate.get(x["properties"]["id"])),
                                           "fillOpacity": 0.0 if pd.isna(rate.get(x["properties"]["id"])) else 0.45})
            add_layer(m, to_map(gg.drop(columns=[c for c in ("NHDPlusID",) if c in gg]), tol_m=5),
                      f"{name}: {t} error rate", style, flds)
    add_layer(m, to_map(pou, tol_m=2) if pou is not None else None, "places of use",
              lambda _: {"color": "#3b82f6", "weight": 1.5, "fillOpacity": 0.05}, ["id", "WRNUMS", "POU_TYPE", "ACRES",
                                                                                    "SOURCE"])
    add_layer(m, to_map(da, tol_m=5) if da is not None else None, "delivery areas",
              lambda _: {"color": "#a855f7", "weight": 2, "fillOpacity": 0.05, "dashArray": "6 4"},
              ["id", "DistributionSystem"])
    add_layer(m, to_map(fl, tol_m=5) if fl is not None else None, "streams",
              lambda _: {"color": "#38bdf8", "weight": 2}, ["GNIS_Name", "StreamOrde", "ftype_name"])
    if dp is not None and len(dp):
        active = ~dp["STATUS"].fillna("").isin(INACTIVE)
        for sel, name, col in ((active, "diversion points: active", "#f97316"),
                               (~active, "diversion points: not active", "#6b7280")):
            add_layer(m, to_map(dp[sel]), name, lambda _, col=col: {"color": "#111827", "weight": 1,
                                                                    "fillColor": col, "fillOpacity": 0.9},
                      ["WRNUM", "TYPE", "STATUS", "PRIORITY", "USES", "SOURCE", "CFS", "ACFT"],
                      marker=folium.CircleMarker(radius=4))

    fields_hover = ["id", *tasks, "Description", "acres", "perimeter_m", "compactness", "elongation", "parts",
                    "catchment", "rain_mm_yr", "max_elev_m", "huc12", "place_of_use", "water_rights", "delivery_area"]
    add_layer(m, fm[~has_any], "fields: no prediction (other split)",
              lambda _: {"color": GREY, "weight": 1.2, "fillOpacity": 0.0}, fields_hover, show=True)
    for i, t in enumerate(tasks):
        for status, col in (("correct", GREEN), ("error", RED)):
            add_layer(m, fm[fm[f"{t}_status"] == status], f"fields: {t} {status}",
                      lambda _, col=col: {"color": col, "weight": 1.2, "fillColor": col, "fillOpacity": 0.45},
                      fields_hover, show=(i == 0))

    region = huc8 or county or basin
    box = (f"<div style='position:fixed;top:10px;left:50px;z-index:9999;background:white;padding:6px 10px;"
           f"border:1px solid #999;font:12px sans-serif;max-height:85vh;overflow:auto'>"
           f"<b>base AlphaEarth</b> &middot; {source} &middot; {year} &middot; {region}<br>"
           f"<span style='color:{GREEN}'>&#9632;</span> correct &nbsp; <span style='color:{RED}'>&#9632;</span> error "
           f"&nbsp; (switch tasks in the layer list; only {tasks[0]} is on at start)"
           f"<table style='margin-top:4px'><tr><th>error rate</th>{head_row}</tr><tr><td>all fields</td>{total_row}</tr>"
           f"<tr><th colspan='{len(tasks) + 1}' style='text-align:left'>by size</th></tr>{size_rows}"
           f"<tr><th colspan='{len(tasks) + 1}' style='text-align:left'>by compactness</th></tr>{comp_rows}</table>"
           f"<div style='color:#555'>(n) = fields with a prediction; compactness 1 = circle, near 0 = thin / irregular"
           f"</div></div>")
    m.get_root().html.add_child(folium.Element(box))
    folium.LayerControl(collapsed=False).add_to(m)
    out = Path(out) if out else work / f"map_{source}_{year}_{str(region).replace(' ', '_')}.html"
    m.save(str(out))
    log(f"[map] {out}")
