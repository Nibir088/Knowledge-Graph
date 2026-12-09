# Utah Hydrology Knowledge Graph

Dec 9, 2026

## Overview

The graph links Utah farm fields to the water network: watersheds, NHD
catchments, streams, lakes and points of diversion, with one field node
per survey year for change over time. Code: scripts/build_utah_simple.py
in the Knowledge-Graph repository.

Four rules hold everywhere:

1.  **A node is one raw record.** It is keyed by the source's own ID and
    keeps every raw attribute unchanged.

2.  **An edge is given or built.** Given = an exact ID or code match in
    the data. Built = one geometric rule, with no distance tolerance.

3.  **Every edge says how it was made.** Its method is given:\<field\>
    or built:\<rule\>. Built edges store the strength of the match
    (share, iou, shared_m).

4.  **Only fields change with time.** Field nodes exist per WRLU survey
    year (2021–2025); every other node is one snapshot.

## Schema and node types

![Schema: 7 node types, 11 edge types](figures/utah_kg_schema.png)

Schema · 7 node types, 11 edge types · dashed = built by a geometry rule

Everything joins at the catchment: up to its HUC12 and HUC8, out to the
fields, water points and lakes inside it, and down its stream.

| Node           | Source                                          | id                                 | Geometry | Per year |
|----------------|-------------------------------------------------|------------------------------------|----------|----------|
| HUC8           | USGS WBD                                        | huc8:\<huc8\>                      | polygon  | no       |
| HUC12          | USGS WBD                                        | huc12:\<huc12\>                    | polygon  | no       |
| Catchment      | NHDPlus HR, NHDPlusCatchment                    | catchment:\<NHDPlusID\>            | polygon  | no       |
| Flowline       | NHDPlus HR, NHDFlowline                         | flowline:\<NHDPlusID\>             | line     | no       |
| Waterbody      | NHDPlus HR, NHDWaterbody                        | waterbody:\<Permanent_Identifier\> | polygon  | no       |
| Field          | Utah Water-Related Land Use (WRLU)              | field:\<year\>:\<OBJECTID\>        | polygon  | yes      |
| DiversionPoint | Utah Points of Diversion, rows whose USES has I | diversion_point:\<OBJECTID\>       | point    | no       |

## Edges and rules

Eleven edge types: five given by IDs in the data, six built by one
geometric rule each. "Largest share" means the parent polygon that holds
the biggest part of the child's area, so every child has exactly one
parent.

| \#  | Edge                              | Type  | Rule                                                                                                                                                                        | Edge attributes                               |
|-----|-----------------------------------|-------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------|
| 1   | HUC8 contains HUC12               | given | huc12 starts with huc8                                                                                                                                                      | —                                             |
| 2   | HUC12 contains Catchment          | built | HUC12 with the largest share of the catchment's area                                                                                                                        | share                                         |
| 3   | Catchment contains Field          | built | catchment with the largest share of the field's area                                                                                                                        | share                                         |
| 4   | Catchment contains Waterbody      | built | catchment with the largest share of the waterbody's area                                                                                                                    | share                                         |
| 5   | Catchment contains DiversionPoint | built | point lies inside the catchment polygon                                                                                                                                     | —                                             |
| 6   | Catchment drains_to Flowline      | given | same NHDPlusID                                                                                                                                                              | —                                             |
| 7   | Flowline flows_to Flowline        | given | one row of NHDPlusFlow (FromNHDPID → ToNHDPID)                                                                                                                              | —                                             |
| 8   | Catchment flows_to Catchment      | given | NHDPlusFlow row between the two catchments' flowlines (same NHDPlusID). If the next flowline has no catchment (pipe, canal), the path is followed to the first one that has | hops (1 = direct)                             |
| 9   | Flowline passes_through Waterbody | given | WBArea_Permanent_Identifier = Permanent_Identifier                                                                                                                          | —                                             |
| 10  | Field adjacent_to Field           | built | same year; the polygons share part of their boundary (more than a corner)                                                                                                   | shared_m                                      |
| 11  | Field previous_year Field         | built | field of the next earlier year with the largest share of this field's area                                                                                                  | share_new, share_old, iou, year_new, year_old |

**Catchment network (edge 8).** Upstream and downstream between
catchments, without going through flowlines. Check: summing catchment
areas upstream along these edges gives NHDPlus's own drainage area
(TotDASqKm) within 5% for 500 of 500 sampled pilot catchments. Pilot:
13,197 edges, 210 of them through flowlines without a catchment; 574
catchments split to two or more downstream (river divergences). 2,050
catchments have no downstream catchment: 1,541 have no stream (sinks,
closed basins), 336 are network ends, 173 drain out of the area.

Every edge also has method (given:… or built:…).

- **Cardinality.** Each Catchment, Field, Waterbody and DiversionPoint
  has exactly one contains parent. Each Field has at most one
  previous_year edge. flows_to is many-to-many: rivers split and join.

- **Same field across years.** Use iou ≥ 0.9. In the pilot, 94% of 2025
  fields match 2024 at that level, and 99–100% for 2024→2023, 2023→2022
  and 2022→2021. The same_shape flag is unreliable: 2025 shapes never
  match 2024 exactly because the yearly releases store coordinates
  slightly differently.

## Node attributes

Attributes are the source columns, unchanged. Every node also has id,
lon/lat (a point inside the shape, for maps and the Neo4j index) and its
raw geometry. Additions: Field year (SURV_YEAR as a number); Flowline
and Catchment carry NHDPlus HR tables joined on the same NHDPlusID;
Catchment has two derived columns, precip_mm_yr and temp_c_yr.

### Field

| Attribute                                  | Type  | Meaning                           | Example                             |
|--------------------------------------------|-------|-----------------------------------|-------------------------------------|
| year                                       | int   | Survey year                       | 2025                                |
| OBJECTID                                   | int   | Row ID in that year's file        | 209077                              |
| Landuse                                    | text  | Broad land use                    | Agricultural, Urban, Water          |
| CropGroup                                  | text  | Crop group                        | Hay/Turf, Pasture Land, Orchard     |
| Description                                | text  | Crop                              | Alfalfa, Cherries                   |
| IRR_Method                                 | text  | Irrigation method                 | Flood, Sprinkler, Drip, Pivot, None |
| LU_Group                                   | text  | Irrigation status                 | Active IR, Idle/Fallow              |
| Acres                                      | float | Area (acres)                      | 13.79                               |
| County, Basin, SubArea                     | text  | Admin and planning areas          | Utah; Utah Lake; Utah Valley        |
| Label_Class, LABEL, Class_Name, OldLanduse | text  | Older class codes                 | ALF-F; Alfalfa; IR                  |
| State, SURV_YEAR                           | text  | State; survey year as text        | Utah; "2025"                        |
| IRR_Eff                                    | float | Irrigation efficiency (2023 only) | 0.7                                 |

### DiversionPoint

One row = one water right at one point; a well used by three rights is
three nodes.

| Attribute          | Type  | Meaning                                                 | Example                                          |
|--------------------|-------|---------------------------------------------------------|--------------------------------------------------|
| OBJECTID           | int   | Row ID                                                  | 13803                                            |
| WRNUM              | text  | Water right number                                      | 57-7796                                          |
| CHEXNUM            | text  | Change application (23% filled)                         | a26762                                           |
| TYPE               | text  | Kind of point                                           | Underground (well), Surface, Spring, Rediversion |
| USES               | code  | I irrigation, D domestic, S stock, M municipal, O other | DIS                                              |
| PRIORITY           | text  | Priority date (85% filled)                              | 19610717                                         |
| CFS / ACFT         | float | Allowed flow (ft³/s) / volume (acre-ft per year)        | 0.015 / 2.0                                      |
| SUMMARY_ST, STATUS | text  | Legal status                                            | A; Approved                                      |
| TYPE_OF_RIGHT      | text  | Kind of right                                           | Application To Appropriate                       |
| LOCATION           | text  | Legal location, feet from a section corner              | S1000 W40 N4 25 5S 1W SL                         |
| WIN                | int   | Well ID (0 = not a well)                                | 4277                                             |
| OWNER              | text  | Owner                                                   | USA Bureau of Reclamation                        |
| SOURCE             | text  | Named source                                            | Provo River                                      |
| NodeId             | int   | Distribution-network node (0 or −1 = none)              | 17475                                            |

### Flowline

| Attribute                   | Type       | Meaning                                        | Example                                             |
|-----------------------------|------------|------------------------------------------------|-----------------------------------------------------|
| NHDPlusID                   | int        | Line ID                                        | 70000400033934                                      |
| Permanent_Identifier        | text       | NHD feature ID                                 | 47436282                                            |
| FType / ftype_name          | int / text | Line type                                      | 460 StreamRiver, 336 CanalDitch, 558 ArtificialPath |
| FCode                       | int        | Detailed type                                  | 46006                                               |
| LengthKM                    | float      | Length (km)                                    | 0.8                                                 |
| StreamOrde                  | int        | Stream order (1 = headwater)                   | 2                                                   |
| HydroSeq                    | int        | Order from downstream to upstream              | 70000400043667                                      |
| Divergence                  | int        | 0 normal, 1 main path at a split, 2 minor path | 0                                                   |
| QAMA                        | float      | Mean annual flow (ft³/s)                       | 0.069                                               |
| VAMA                        | float      | Mean velocity (ft/s; 90% filled)               | 0.31                                                |
| WBArea_Permanent_Identifier | text       | Lake the line runs through (13% filled)        | 83636441                                            |
| FDate                       | date       | Last NHD edit                                  | 2016-07-18                                          |

### Catchment

Stream values come from the catchment's own flowline (same NHDPlusID).
Runoff and climate are means over the catchment. In the pilot, 13,066 of
14,607 catchments have them; the other 1,541 have no stream (sinks,
closed basins).

| Attribute                                    | Source table      | Meaning                                                                         | Unit     | Pilot median      |
|----------------------------------------------|-------------------|---------------------------------------------------------------------------------|----------|-------------------|
| NHDPlusID                                    | NHDPlusCatchment  | ID, same as its flowline                                                        | —        | —                 |
| AreaSqKm                                     | NHDPlusCatchment  | Catchment area                                                                  | km²      | 0.32              |
| StreamOrde, StreamLeve                       | FlowlineVAA       | Stream order (1 = headwater); level of its main path                            | —        | 1                 |
| HydroSeq, UpHydroSeq, DnHydroSeq, TerminalPa | FlowlineVAA       | Network order numbers: this one, upstream and downstream neighbour, outlet path | —        | —                 |
| Divergence                                   | FlowlineVAA       | 0 normal, 1 main path at a split, 2 minor path                                  | —        | 0                 |
| TotDASqKm                                    | FlowlineVAA       | Total drainage area upstream, this catchment included                           | km²      | 2.2               |
| ArbolateSu                                   | FlowlineVAA       | Total stream length upstream                                                    | km       | 3.6               |
| MaxElevSmo, MinElevSmo                       | FlowlineVAA       | Stream elevation at its top and bottom (smoothed)                               | cm       | 1,893 m / 1,791 m |
| Slope, SlopeLenKm                            | FlowlineVAA       | Stream slope; length it is measured over                                        | m/m; km  | 0.062             |
| QAMA, QEMA                                   | EROMMA            | Mean annual flow at the outlet (QEMA = gage-adjusted)                           | ft³/s    | 0.24              |
| QIncrAMA                                     | EROMMA            | Flow added inside this catchment                                                | ft³/s    | —                 |
| VAMA, VEMA                                   | EROMMA            | Mean annual velocity                                                            | ft/s     | 0.81              |
| RunOffMA                                     | IncrROMA          | Mean annual runoff                                                              | mm/yr    | 99                |
| PrecipMM01 … PrecipMM12                      | IncrPrecipMM01–12 | Mean monthly precipitation                                                      | mm × 100 | —                 |
| TempMM01 … TempMM12                          | IncrTempMM01–12   | Mean monthly temperature                                                        | °C × 100 | —                 |
| precip_mm_yr                                 | derived           | Sum of the 12 PrecipMM ÷ 100                                                    | mm/yr    | 540               |
| temp_c_yr                                    | derived           | Mean of the 12 TempMM ÷ 100                                                     | °C       | 7.2               |

The annual tables (IncrPrecipMA, IncrTempMA) are empty in NHDPlus HR, so
these two are computed from the months. NHDPlus's −9998 (not computed)
is stored as empty.

### Waterbody, HUC12, HUC8 (and Catchment polygon)

| Node      | Attribute                               | Meaning                                                     | Example                                     |
|-----------|-----------------------------------------|-------------------------------------------------------------|---------------------------------------------|
| Catchment | NHDPlusID                               | Same ID as its flowline                                     | 70000400024651                              |
| Catchment | AreaSqKm                                | Area (km²)                                                  | 0.34                                        |
| Waterbody | Permanent_Identifier, NHDPlusID         | IDs                                                         | 83636441                                    |
| Waterbody | FType / ftype_name, FCode               | Type                                                        | 390 LakePond, 436 Reservoir, 466 SwampMarsh |
| Waterbody | AreaSqKm, FDate                         | Area (km²); last NHD edit                                   | 368.9 (Utah Lake)                           |
| HUC12     | huc12, name                             | Code; name                                                  | 160202010103; Hop Creek                     |
| HUC12     | areaacres, areasqkm                     | Area                                                        | 25,690 ac                                   |
| HUC12     | states, tohuc                           | States covered; downstream HUC12                            | UT; 160202030306                            |
| HUC12     | hutype, humod                           | S standard, F frontal, C closed basin …; modification codes | S; AW,WD,RC                                 |
| HUC12     | noncontributingareaacres / sqkm         | Area that does not drain out                                | 0                                           |
| HUC8      | huc8, name, areaacres, areasqkm, states | Code, name, area, states                                    | 16020201 Utah Lake                          |

## How the graph is stored

Two forms: Parquet files (the master copy, for Python) and a Neo4j
database built from them (for graph queries).

### Parquet (written by build_utah_simple.py)

| Path                           | Content                                                                                                                                                          |
|--------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| \<out\>/nodes/\<type\>.parquet | One file per node type: huc8, huc12, catchment, flowline, waterbody, field, diversion_point. GeoParquet, EPSG:4326, raw geometry, all raw columns + id, lon, lat |
| \<out\>/edges/\<rel\>.parquet  | One file per edge type. Columns: src, dst, src_type, dst_type, method + that edge's attributes (share, iou, shared_m …)                                          |
| \<out\>/graph_report.md        | Counts per node and edge type, coverage checks                                                                                                                   |
| \<out\>/graph_meta.json        | Build settings: area, years, sources, run time                                                                                                                   |

Read in Python:

import geopandas as gpd, pandas as pd  
fields = gpd.read_parquet("graph_UT_state/nodes/field.parquet")  
adj = pd.read_parquet("graph_UT_state/edges/adjacent_to.parquet")

### Neo4j (written by export_neo4j.py)

| Path in \<out\>/neo4j/          | Content                                                                                 |
|---------------------------------|-----------------------------------------------------------------------------------------|
| nodes/\*.csv.gz, rels/\*.csv.gz | Bulk-import files. Geometry dropped; lon, lat kept plus location (a Neo4j WGS-84 point) |
| import.sh                       | Runs neo4j-admin database import full                                                   |
| schema.cypher                   | Per label: unique constraint on id, point index on location                             |
| queries.cypher                  | The example queries below                                                               |
| export_report.txt               | Rows written per file                                                                   |

| Labels                                                             | Relationship types                                                        |
|--------------------------------------------------------------------|---------------------------------------------------------------------------|
| HUC8, HUC12, Catchment, Flowline, Waterbody, Field, DiversionPoint | CONTAINS, DRAINS_TO, FLOWS_TO, PASSES_THROUGH, ADJACENT_TO, PREVIOUS_YEAR |

Geometry stays in Parquet only. Join back on id when a query needs
shapes.

## What you can query

| Question                               | Path                                                                                  |
|----------------------------------------|---------------------------------------------------------------------------------------|
| Which HUC12 / HUC8 is a field in?      | HUC8 -CONTAINS-\> HUC12 -CONTAINS-\> Catchment -CONTAINS-\> Field                     |
| Crop mix of a watershed                | same path, group by CropGroup                                                         |
| Where does a field's runoff go?        | Field \<-CONTAINS- Catchment -DRAINS_TO-\> Flowline -FLOWS_TO\*-\> …                  |
| What farmland lies upstream of a lake? | Catchment -DRAINS_TO-\> Flowline -FLOWS_TO\*-\> Flowline -PASSES_THROUGH-\> Waterbody |
| Which water points are near a field?   | Field \<-CONTAINS- Catchment -CONTAINS-\> DiversionPoint                              |
| Do neighbours share crop or method?    | Field -ADJACENT_TO- Field (same year)                                                 |
| How did a field change over the years? | Field -PREVIOUS_YEAR\*-\> Field (filter iou \>= 0.9)                                  |
| Points within a distance               | point.distance(n.location, point({longitude:…, latitude:…}))                          |

queries.cypher has 12 ready queries: crop mix, same-crop neighbours,
irrigation method vs well/surface points, farmland upstream of a
waterbody, fallow islands, catchments with no stream, downstream path,
crop transitions, switches to drip, one field's history, everything
upstream of a field (area, rain, runoff, stream order), irrigation
method by rain and stream slope. Set parameters in Neo4j Browser, e.g.
:param year =\> 2025.

### Examples

Farmland upstream of Utah Lake:

MATCH (w:Waterbody {id:
'waterbody:83636441'})\<-\[:PASSES_THROUGH\]-(inlake:Flowline)  
MATCH
(c:Catchment)-\[:DRAINS_TO\]-\>(:Flowline)-\[:FLOWS_TO\*0..1000\]-\>(inlake)  
WITH DISTINCT c  
MATCH (c)-\[:CONTAINS\]-\>(f:Field {year: 2025}) WHERE f.Landuse =
'Agricultural'  
RETURN f.CropGroup AS crop, round(sum(f.Acres)) AS acres ORDER BY acres
DESC;

Crop changes since the previous survey (same field only):

MATCH (n:Field {year: 2025})-\[e:PREVIOUS_YEAR\]-\>(o:Field)  
WHERE e.iou \>= 0.9 AND n.Landuse = 'Agricultural'  
RETURN o.CropGroup AS before, n.CropGroup AS after, count(\*) AS fields,
round(sum(n.Acres)) AS acres  
ORDER BY acres DESC LIMIT 25;

Fields that switched to drip:

MATCH (n:Field)-\[e:PREVIOUS_YEAR\]-\>(o:Field)  
WHERE e.iou \>= 0.9 AND n.IRR_Method = 'Drip' AND o.IRR_Method \<\>
'Drip'  
RETURN e.year_old + '-\>' + e.year_new AS years, o.IRR_Method AS before,
n.Description AS crop, count(\*) AS fields;

Pilot results from these queries: neighbours grow the same crop 63.5% of
the time (34.5% at random); drip is 1.1% of irrigated acres, 71%
cherries, 78% in catchments with wells only.

## Build

Repository: Nibir088/Knowledge-Graph, scripts/. Set
R=/scratch/wyr6fx/knowledge-graph/raw.

### Whole state

python scripts/download_sources.py --only wbd  
python scripts/download_utah.py --out \$R/utah  
python scripts/download_utah.py --out \$R/utah --layers wrlu_2024
wrlu_2023 wrlu_2022 wrlu_2021  
python scripts/build_utah_simple.py --raw \$R --state UT --list-huc4  
python scripts/download_nhdplus_hr.py --huc4 \<those HUC4s\> --out
\$R/nhdplus_hr --delete-zip --delete-gdb  
python scripts/build_utah_simple.py --raw \$R --state UT --out
graph_UT_state  
python scripts/export_neo4j.py --graph graph_UT_state

Options: --huc \<prefixes\> builds a smaller area; --years 2025 2024
limits the WRLU years (default: every year downloaded).

Check a HUC12 on a map: python scripts/map_utah_simple.py --graph
graph_UT_state --huc12 160202020503 --year 2024.

### Size and resources

| Run         | Area                                            | Fields                              | Time      | Peak memory    |
|-------------|-------------------------------------------------|-------------------------------------|-----------|----------------|
| Pilot       | 4 HUC8s around Utah Lake, 115 HUC12s, 2021–2025 | 138,615                             | 20 min    | 3.4 GB         |
| Whole state | all UT HUC12s, 2021–2025                        | about 1.6 million (332,794 in 2025) | plan 12 h | ask for 128 GB |

Pilot counts: 14,607 catchments, 13,372 flowlines, 3,063 waterbodies,
48,606 diversion points, 257,599 adjacent_to and 110,275 previous_year
edges.

### Known limits

- A field that crosses catchments goes to the one holding most of it;
  32% of pilot fields have less than 90% in one catchment.

- 2,494 pilot flowlines (pipes, canals) have no catchment, so they get
  no drains_to.

- contains for diversion points says only that the point is in the same
  catchment, not that it waters that field.

- same_shape on previous_year is unreliable (2025 shapes were
  re-digitised); use iou.
