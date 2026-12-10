"""Write a graph folder (nodes/*.parquet, edges/*.parquet) as Neo4j bulk-import files.

    python scripts/export_neo4j.py --graph graph_NC_0303

writes <graph>/neo4j/:
  nodes/<type>.csv.gz      one file per node type; label = type (reach -> Reach, huc12 -> HUC12, ...)
  rels/<relation>.csv.gz   one file per edge table; relationship type = RELATION (flows_to -> FLOWS_TO)
  import.sh                runs `neo4j-admin database import full` (database must be stopped)
  schema.cypher            unique id constraints and point indexes, run once after the first start
  queries.cypher           example queries

Every node keeps its `id` (e.g. "reach:55000300012345") and gets `location` (a WGS-84 point from
lon/lat) next to lon and lat. Edges keep every attribute of the edge table except src_type/dst_type
(those are the node labels). List values become Neo4j arrays (delimiter ';'). Edges whose start or end
node is not in the node tables are dropped and counted in the report.
"""
from __future__ import annotations

import argparse
import shlex
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"huc4": "HUC4", "huc8": "HUC8", "huc10": "HUC10", "huc12": "HUC12", "cafo": "CAFO",
          "sewage": "SewagePlant", "water_right": "WaterRight", "waterbody": "Waterbody", "snotel_station": "SNOTELStation", "reach": "Reach", "junction": "Junction"}
ARRAY_DELIM = ";"


def label(stem: str) -> str:
    return LABELS.get(stem, "".join(w.capitalize() for w in stem.split("_")))


def neo4j_columns(df: pd.DataFrame, id_col: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Convert a table to strings for CSV and build the typed header (name:type)."""
    out, head = pd.DataFrame(index=df.index), []
    for c in df.columns:
        s = df[c]
        if c == id_col:
            out[c], t = s.astype(str), "ID"
        elif pd.api.types.is_bool_dtype(s):
            out[c], t = s.map({True: "true", False: "false"}), "boolean"
        elif pd.api.types.is_integer_dtype(s):
            out[c], t = s.astype("Int64").astype(str).replace("<NA>", ""), "long"
        elif pd.api.types.is_float_dtype(s):
            out[c], t = s.map(lambda v: "" if pd.isna(v) else repr(float(v))), "double"
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c], t = s.dt.strftime("%Y-%m-%dT%H:%M:%S").fillna(""), "string"
        else:
            nn = s.dropna()
            is_list = len(nn) and isinstance(nn.iloc[0], (list, tuple, np.ndarray))
            if is_list:
                out[c] = s.map(lambda v: ARRAY_DELIM.join(str(x) for x in v) if isinstance(v, (list, tuple, np.ndarray)) else "")
                t = "string[]"
            else:
                bools = set(nn.unique()) <= {True, False} and len(nn) > 0
                if bools:
                    out[c], t = s.map({True: "true", False: "false"}).fillna(""), "boolean"
                else:
                    out[c] = s.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
                    out[c] = out[c].str.replace(r"[\r\n]+", " ", regex=True)
                    t = "string"
        head.append(f"{c}:{t}" if t != "ID" else f"{c}:ID")
    return out, head


def write_csv(df: pd.DataFrame, head: list[str], path: Path) -> None:
    df = df.copy()
    df.columns = head
    df.to_csv(path, index=False, compression="gzip")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", type=Path, required=True, help="graph folder with nodes/ and edges/")
    ap.add_argument("--out", type=Path, help="output folder (default <graph>/neo4j)")
    args = ap.parse_args()
    out = args.out or args.graph / "neo4j"
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "rels").mkdir(parents=True, exist_ok=True)

    ids, node_args, labels, report = set(), [], [], []
    for f in sorted((args.graph / "nodes").glob("*.parquet")):
        df = pd.read_parquet(f)
        df = df.drop(columns=[c for c in ("geometry",) if c in df])
        df = df[~df["id"].duplicated()]
        lab = label(f.stem)
        conv, head = neo4j_columns(df, id_col="id")
        if {"lon", "lat"} <= set(df.columns):
            ok = df["lon"].notna() & df["lat"].notna()
            conv["location"] = np.where(ok, "{longitude:" + df["lon"].astype(str) + ",latitude:" + df["lat"].astype(str) + "}", "")
            head.append("location:point{crs:WGS-84}")
        write_csv(conv, head, out / "nodes" / f"{f.stem}.csv.gz")
        ids |= set(df["id"])
        node_args.append(f"--nodes={lab}=nodes/{f.stem}.csv.gz")
        labels.append(lab)
        report.append(f"node  {lab:<12} {len(df):>10,}")

    rel_args = []
    for f in sorted((args.graph / "edges").glob("*.parquet")):
        df = pd.read_parquet(f)
        n0 = len(df)
        df = df[df["src"].isin(ids) & df["dst"].isin(ids)]
        df = df.drop(columns=[c for c in ("src_type", "dst_type", "geometry") if c in df])
        df = df[["src", "dst"] + [c for c in df.columns if c not in ("src", "dst")]]
        conv, head = neo4j_columns(df)
        head[0], head[1] = ":START_ID", ":END_ID"
        write_csv(conv, head, out / "rels" / f"{f.stem}.csv.gz")
        rel_args.append(f"--relationships={f.stem.upper()}=rels/{f.stem}.csv.gz")
        report.append(f"rel   {f.stem.upper():<12} {len(df):>10,}" + (f"  ({n0 - len(df):,} dropped: end node not in the graph)" if n0 > len(df) else ""))

    cmd = ["\"$NEO4J_HOME/bin/neo4j-admin\" database import full \"${1:-neo4j}\"", "--overwrite-destination",
           f"--array-delimiter={shlex.quote(ARRAY_DELIM)}", "--ignore-empty-strings=true"] + node_args + rel_args
    (out / "import.sh").write_text(
        "#!/usr/bin/env bash\n# Bulk import into a STOPPED Neo4j. Usage: NEO4J_HOME=/path/to/neo4j bash import.sh [database]\n"
        "# Neo4j Community has one user database, \"neo4j\"; the import replaces it.\n"
        "set -euo pipefail\ncd \"$(dirname \"$0\")\"\n" + " \\\n  ".join(cmd) + "\n")
    schema = [f"CREATE CONSTRAINT {l.lower()}_id IF NOT EXISTS FOR (n:{l}) REQUIRE n.id IS UNIQUE;" for l in labels]
    schema += [f"CREATE POINT INDEX {l.lower()}_location IF NOT EXISTS FOR (n:{l}) ON (n.location);" for l in labels]
    (out / "schema.cypher").write_text("\n".join(schema) + "\n")
    (out / "queries.cypher").write_text(QUERIES_UTAH_SIMPLE if "Catchment" in labels else
                                        QUERIES_UTAH if "Field" in labels else QUERIES)
    (out / "export_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"wrote {out}")
    return 0


QUERIES = """// Example queries. Parameters: set them in Neo4j Browser with :param, e.g. :param huc8 => '03030006'

// 1. What is in a HUC8: node counts by label
MATCH (:HUC8 {code: $huc8})-[:CONTAINS]->(:HUC12)-[:CONTAINS]->(n)
RETURN labels(n)[0] AS type, count(*) AS n ORDER BY n DESC;

// 2. Sewage plants and CAFOs upstream of a reach (follows flows_to through junctions and lakes)
MATCH (r:Reach {id: $reach})
MATCH (s)-[:DISCHARGES_TO|DRAINS_TO]->()-[:FLOWS_TO*0..400]->(r)
WHERE s:SewagePlant OR s:CAFO
RETURN DISTINCT labels(s)[0] AS type, s.id AS id;

// 3. Downstream path from a sewage plant to the end of the network
MATCH (s:SewagePlant {id: $plant})-[:DISCHARGES_TO]->(w)
MATCH p = (w)-[:FLOWS_TO*1..400]->(end:Junction)
WHERE NOT (end)-[:FLOWS_TO]->()
RETURN p LIMIT 1;

// 4. Water within 2 km of a point
MATCH (n) WHERE (n:Reach OR n:Waterbody)
  AND point.distance(n.location, point({longitude: $lon, latitude: $lat})) < 2000
RETURN labels(n)[0] AS type, n.id AS id,
       round(point.distance(n.location, point({longitude: $lon, latitude: $lat}))) AS metres
ORDER BY metres LIMIT 20;

// 5. Which edges were built by a rule (not given by a dataset)
MATCH ()-[e:DISCHARGES_TO]->() RETURN e.via AS rule, count(*) AS n ORDER BY n DESC;
"""

QUERIES_UTAH = """// Example queries for the Utah hydrology graph. Set parameters in Neo4j Browser, e.g.
// :param field => 'field:2025-12345'

// 1. Where a field's water comes from: its water rights, their points of diversion, and the aquifer of
//    a well or spring
MATCH (src)-[:DIVERTS_FOR]->(wr:WaterRight)-[:IRRIGATES]->(f:Field {id: $field})
OPTIONAL MATCH (src)-[:PUMPS_FROM|FED_BY]->(a:Aquifer)
RETURN wr.wrnum AS water_right, wr.priority AS priority, labels(src)[0] AS source, src.id AS id, a.name AS aquifer
ORDER BY priority;

// 2. Lakes and reservoirs upstream of a diversion (follows the river)
MATCH (d:Diversion {id: $diversion})
MATCH (w:Waterbody)-[:FLOWS_TO*1..300]->(d)
RETURN DISTINCT w.id AS waterbody, w.kind AS kind, w.area_km2 AS area_km2 ORDER BY area_km2 DESC;

// 3. Fields watered only by wells in a HUC8, by crop
MATCH (:HUC8 {code: $huc8})-[:CONTAINS]->(:HUC12)-[:CONTAINS]->(f:Field)
WHERE EXISTS { (:Well)-[:DIVERTS_FOR]->(:WaterRight)-[:IRRIGATES]->(f) }
  AND NOT EXISTS { (:Diversion)-[:DIVERTS_FOR]->(:WaterRight)-[:IRRIGATES]->(f) }
RETURN f.crop AS crop, count(*) AS fields, round(sum(f.acres)) AS acres ORDER BY acres DESC;

// 4. Fields over an aquifer, by irrigation method
MATCH (f:Field)-[:OVERLIES]->(:Aquifer {name: $aquifer})
RETURN f.irrigation_method AS method, count(*) AS fields, round(sum(f.acres)) AS acres ORDER BY acres DESC;

// 5. How each field gets water: river only, groundwater only, or both
MATCH (f:Field)
OPTIONAL MATCH (s)-[:DIVERTS_FOR]->(:WaterRight)-[:IRRIGATES]->(f)
WITH f, collect(DISTINCT labels(s)[0]) AS kinds
RETURN CASE WHEN size(kinds) = 0 THEN 'no source linked'
            WHEN 'Diversion' IN kinds AND ('Well' IN kinds OR 'Spring' IN kinds) THEN 'river + groundwater'
            WHEN 'Diversion' IN kinds THEN 'river only' ELSE 'groundwater only' END AS supply,
       count(*) AS fields, round(sum(f.acres)) AS acres ORDER BY fields DESC;
"""

QUERIES_UTAH_SIMPLE = """// Pattern queries for the simple Utah graph (scripts/build_utah_simple.py).
// Field = one WRLU polygon in one survey year (f.year). Properties are the raw WRLU columns:
// CropGroup, Description, IRR_Method, LU_Group, Acres, Landuse ...
// Parameters, e.g. :param year => 2025   :param huc12 => '160202020503'
//                  :param waterbody => 'waterbody:<Permanent_Identifier>'   :param field => 'field:2025:<OBJECTID>'

// 1. Crop mix of a HUC12 in a year (acres by crop group)
MATCH (:HUC12 {huc12: $huc12})-[:CONTAINS]->(:Catchment)-[:CONTAINS]->(f:Field {year: $year})
WHERE f.Landuse = 'Agricultural'
RETURN f.CropGroup AS crop, count(*) AS fields, round(sum(f.Acres)) AS acres ORDER BY acres DESC;

// 2. Do neighbours grow the same crop? (adjacent agricultural fields, one year)
MATCH (a:Field {year: $year})-[:ADJACENT_TO]-(b:Field)
WHERE a.Landuse = 'Agricultural' AND b.Landuse = 'Agricultural' AND a.id < b.id
RETURN a.CropGroup = b.CropGroup AS same_crop, count(*) AS pairs;

// 3. Irrigation method vs the kind of water points in the same catchment
MATCH (c:Catchment)-[:CONTAINS]->(f:Field {year: $year, LU_Group: 'Active IR'})
WITH c, f, COUNT { (c)-[:CONTAINS]->(:DiversionPoint {TYPE: 'Underground'}) } AS wells,
     COUNT { (c)-[:CONTAINS]->(:DiversionPoint {TYPE: 'Surface'}) } AS surface
RETURN CASE WHEN wells > 0 AND surface = 0 THEN 'wells only' WHEN surface > 0 AND wells = 0 THEN 'surface only'
            WHEN wells > 0 THEN 'both' ELSE 'none' END AS points_in_catchment,
       f.IRR_Method AS method, count(*) AS fields, round(sum(f.Acres)) AS acres
ORDER BY points_in_catchment, acres DESC;

// 4. Farmland that drains into a lake or reservoir (all upstream catchments)
MATCH (w:Waterbody {id: $waterbody})<-[:PASSES_THROUGH]-(inlake:Flowline)
MATCH (c:Catchment)-[:DRAINS_TO]->(:Flowline)-[:FLOWS_TO*0..1000]->(inlake)
WITH DISTINCT c
MATCH (c)-[:CONTAINS]->(f:Field {year: $year}) WHERE f.Landuse = 'Agricultural'
RETURN f.CropGroup AS crop, round(sum(f.Acres)) AS acres ORDER BY acres DESC;

// 5. Idle / fallow fields whose neighbours are all actively irrigated
MATCH (f:Field {year: $year, LU_Group: 'Idle/Fallow'})
WITH f, COUNT { (f)-[:ADJACENT_TO]-(:Field) } AS n, COUNT { (f)-[:ADJACENT_TO]-(:Field {LU_Group: 'Active IR'}) } AS active
WHERE n > 0 AND n = active
RETURN count(f) AS fallow_islands, round(sum(f.Acres)) AS acres;

// 6. Catchments with no stream (closed basins): fields and wells inside
MATCH (c:Catchment) WHERE NOT (c)-[:DRAINS_TO]->()
RETURN count(c) AS catchments,
       sum(COUNT { (c)-[:CONTAINS]->(:Field {year: $year, Landuse: 'Agricultural'}) }) AS ag_fields,
       sum(COUNT { (c)-[:CONTAINS]->(:DiversionPoint {TYPE: 'Underground'}) }) AS well_rows;

// 7. Downstream path from a field to the end of the river network
MATCH (f:Field {id: $field})<-[:CONTAINS]-(:Catchment)-[:DRAINS_TO]->(start:Flowline)
MATCH p = (start)-[:FLOWS_TO*0..1000]->(last:Flowline) WHERE NOT (last)-[:FLOWS_TO]->()
RETURN p LIMIT 1;

// 8. TEMPORAL: crop changes from the previous survey year (same field: iou >= 0.9)
MATCH (n:Field {year: $year})-[e:PREVIOUS_YEAR]->(o:Field)
WHERE e.iou >= 0.9 AND n.Landuse = 'Agricultural'
RETURN o.CropGroup AS before, n.CropGroup AS after, count(*) AS fields, round(sum(n.Acres)) AS acres
ORDER BY acres DESC LIMIT 25;

// 9. TEMPORAL: fields that switched to drip, and what they used before
MATCH (n:Field)-[e:PREVIOUS_YEAR]->(o:Field)
WHERE e.iou >= 0.9 AND n.IRR_Method = 'Drip' AND o.IRR_Method <> 'Drip'
RETURN e.year_old + '->' + e.year_new AS years, o.IRR_Method AS before, n.Description AS crop, count(*) AS fields
ORDER BY years, fields DESC;

// 10. TEMPORAL: full history of one field (follow previous_year back through every year)
MATCH p = (f:Field {id: $field})-[:PREVIOUS_YEAR*0..10]->(old:Field)
WHERE NOT (old)-[:PREVIOUS_YEAR]->()
RETURN [x IN nodes(p) | toString(x.year) + ' ' + x.Description + ' / ' + x.IRR_Method + ' / ' + x.LU_Group] AS history,
       [r IN relationships(p) | r.iou] AS iou;

// 11. Upstream of a field: every catchment that drains to the field's catchment (catchment FLOWS_TO chain),
//     with area-weighted precipitation, mean runoff and the largest stream order
MATCH (f:Field {id: $field})<-[:CONTAINS]-(c:Catchment)
MATCH (u:Catchment)-[:FLOWS_TO*0..2000]->(c)
WITH DISTINCT c, u
RETURN c.id AS catchment, count(u) AS upstream_catchments, round(sum(u.AreaSqKm), 1) AS upstream_km2,
       round(sum(u.precip_mm_yr * u.AreaSqKm) / sum(u.AreaSqKm)) AS precip_mm_yr,
       round(avg(u.RunOffMA)) AS runoff_mm_yr, max(u.StreamOrde) AS max_stream_order,
       c.QAMA AS flow_cfs_at_field, c.Slope AS stream_slope;

// 12. Irrigation method by the rainfall and stream slope of the field's catchment
MATCH (c:Catchment)-[:CONTAINS]->(f:Field {year: $year, LU_Group: 'Active IR'})
RETURN CASE WHEN c.precip_mm_yr < 300 THEN '< 300 mm' WHEN c.precip_mm_yr < 500 THEN '300-500 mm' ELSE '>= 500 mm' END AS rain,
       CASE WHEN c.Slope < 0.005 THEN 'flat (< 0.5%)' ELSE 'sloped' END AS stream_slope,
       f.IRR_Method AS method, count(*) AS fields, round(sum(f.Acres)) AS acres
ORDER BY rain, stream_slope, acres DESC;

// 13. Water right chain for one field: which diversion points serve it, by water right number
MATCH (dp:DiversionPoint)-[:UNDER_RIGHT]->(w:WaterRight)-[:USED_ON]->(p:PlaceOfUse)-[cv:COVERS]->(f:Field {id: $field})
RETURN w.WRNUM AS water_right, dp.TYPE AS source_type, dp.SOURCE AS source, dp.CFS AS cfs, dp.PRIORITY AS priority,
       p.RECORD_ID AS place_of_use, cv.share AS share_of_field_in_place_of_use
ORDER BY priority;

// 14. Share of irrigated acres reached by a water right (place of use) and by the canal network, per year
MATCH (f:Field {LU_Group: 'Active IR'})
OPTIONAL MATCH (p:PlaceOfUse)-[:COVERS]->(f)
OPTIONAL MATCH (d:DeliveryArea)-[:COVERS]->(f)
WITH f.year AS year, f, count(p) > 0 AS has_pou, count(d) > 0 AS has_network
RETURN year, round(sum(f.Acres)) AS irrigated_acres,
       round(100.0 * sum(CASE WHEN has_pou THEN f.Acres ELSE 0 END) / sum(f.Acres), 1) AS pct_in_place_of_use,
       round(100.0 * sum(CASE WHEN has_network THEN f.Acres ELSE 0 END) / sum(f.Acres), 1) AS pct_in_delivery_area
ORDER BY year;

// 15. Canal path from a diversion point to the fields it reaches
MATCH (dp:DiversionPoint {id: $diversion_point})-[:DIVERTS_INTO]->(n0:NetworkNode)
MATCH path = (n0)-[:FLOWS_TO*0..200]->(n:NetworkNode)-[:DELIVERS_TO]->(d:DeliveryArea)-[:COVERS]->(f:Field {year: $year})
RETURN d.DistributionSystem AS system, length(path) AS canal_links, count(DISTINCT f) AS fields,
       round(sum(f.Acres)) AS acres
ORDER BY canal_links;

// 16. Wet vs dry years: fallow share of fields by the field's catchment precipitation that year
MATCH (c:Catchment)-[:CONTAINS]->(f:Field)
WITH f, c[('ppt_mm_' + toString(f.year))] AS ppt WHERE ppt IS NOT NULL
RETURN f.year AS year, CASE WHEN ppt < 300 THEN '< 300 mm' WHEN ppt < 500 THEN '300-500 mm' ELSE '>= 500 mm' END AS ppt,
       count(*) AS fields, round(100.0 * sum(CASE WHEN f.CropGroup = 'Fallow/Idle' THEN 1 ELSE 0 END) / count(*), 1) AS pct_fallow
ORDER BY year, ppt;

// 17. Snowpack per HUC8: mean 1 April snow water equivalent as % of the station median, per water year
MATCH (h:HUC8)-[:CONTAINS]->(:HUC12)-[:CONTAINS]->(:Catchment)-[:CONTAINS]->(s:SNOTELStation)
WHERE s.swe_apr1_median_in > 0
UNWIND [2021, 2022, 2023, 2024, 2025] AS y
WITH h, y, s[('swe_apr1_in_' + toString(y))] AS swe, s.swe_apr1_median_in AS med WHERE swe IS NOT NULL
RETURN h.huc8 AS huc8, h.name AS basin, y AS water_year, count(*) AS stations, round(100.0 * avg(swe / med)) AS pct_of_median
ORDER BY huc8, water_year;

// 18. Reservoirs: 1 April storage as % of average and of capacity, with the lake they measure
MATCH (r:ReservoirStation)-[m:MEASURES]->(w:Waterbody)
UNWIND [2021, 2022, 2023, 2024, 2025] AS y
WITH r, w, m, y, r[('storage_mar_acft_' + toString(y))] AS st WHERE st IS NOT NULL
RETURN r.name AS reservoir, w.id AS waterbody, m.match AS link, y AS water_year, st AS storage_acft,
       round(100.0 * st / r.storage_mar_avg_acft) AS pct_of_average, round(100.0 * st / r.capacity) AS pct_of_capacity
ORDER BY reservoir, water_year;

// 19. Gauged flow against the NHDPlus modelled mean flow of the same stream
MATCH (g:StreamGauge)-[m:MEASURES]->(l:Flowline)
RETURN g.monitoring_location_name AS gauge, l.GNIS_Name AS stream, m.da_ratio AS drainage_ratio,
       g.mean_cfs_2021 AS cfs_2021, g.mean_cfs_2023 AS cfs_2023, g.mean_cfs_2025 AS cfs_2025, round(l.QAMA) AS nhd_mean_cfs
ORDER BY gauge;
"""

if __name__ == "__main__":
    raise SystemExit(main())
