# Knowledge Graph

Hydrological knowledge graph linking reaches, ponds, catchments, CAFOs and
agricultural fields.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data sources

### NHDPlus HR

`scripts/download_nhdplus_hr.py` downloads the USGS NHDPlus High Resolution
File Geodatabases (one per HUC4) from the National Map S3 bucket and writes the
layers below to `raw/nhdplus_hr/<HUC4>/<layer>.parquet`.

| Layer | Fields read | Becomes |
|---|---|---|
| `NHDFlowline` | NHDPlusID, FType, LengthKM, WBArea_Permanent_Identifier | reach nodes V_R; reach–pond links |
| `NHDPlusFlow` | FromNHDPID → ToNHDPID | `flows_to` edges |
| `NHDPlusFlowlineVAA` | Divergence, HydroSeq, StreamOrde | branch split share f_e; acyclicity check |
| `NHDPlusEROMMA` | QAMA (flow), VAMA (velocity) | discharge Q_w; travel time τ_e |
| `NHDPlusCatchment` | polygon + NHDPlusID | `drains_to` weight f = overlap area ÷ CAFO or field area |
| `NHDWaterbody` | Permanent_Identifier, FType, AreaSqKm | pond nodes V_P |

```bash
python scripts/download_nhdplus_hr.py --list                      # available HUC4s and sizes
python scripts/download_nhdplus_hr.py --huc4 0710 0708 --merge    # selected regions
python scripts/download_nhdplus_hr.py --huc2 07 --mask study_area.gpkg --merge --delete-gdb --delete-zip
```

Full method, step by step: [docs/nhdplus_hr_download.md](docs/nhdplus_hr_download.md).

Notes:

- Units: QAMA in ft³/s, VAMA in ft/s, LengthKM in km, so
  τ_e [s] = LengthKM · 1000 / (VAMA · 0.3048).
- EROM sentinel values (-9998, -9999) are written as NaN; some VPUs have no
  EROM estimates.
- `Divergence` is 0 (no split), 1 (main path) or 2 (minor path); it gives no
  split fraction, so f_e must be assigned (e.g. by discharge or equal split).
- NHDPlus HR is no longer updated by USGS; the staged files date from 2023.

### All other sources

`scripts/download_sources.py` downloads the remaining inputs, configured in
`configs/sources.yaml`:

| Key | Dataset | Gives you |
|---|---|---|
| `wbd` | USGS Watershed Boundary Dataset | HUC8/10/12 polygons |
| `atlas14` | NOAA Atlas 14 | lagoon design storm R̄_u (25-yr, 24-h depth) |
| `stage4` | NOAA Stage IV (NWPS) | observed daily rainfall for storm s* |
| `nfhl` | FEMA National Flood Hazard Layer | floodplain polygons |
| `wqp` | Water Quality Portal | nitrate, ammonia, E. coli samples |
| `echo` | EPA ECHO ICIS-NPDES | permitted facilities, inspections, violations |
| `nc_deq` | NC DEQ permitted animal facilities | CAFO IDs, type, lagoon counts |
| `ia_dnr` | Iowa DNR animal feeding operations | every IA AFO/CAFO, animal units, head counts by species |
| `ca_cafo` | CA Water Boards (CIWQS) + Cal-FF (Stanford RegLab) + CARB CADD | permitted CA CAFOs with violations; satellite census with footprints; dairy herd sizes |
| `discharges` | EPA DMR + Water Pollutant Loading Tool + ECHO | every NPDES facility per year: operating/stopped, location, type, flow, receiving water, nitrogen, ammonia, bacteria, total waste (NC, CA, IA; 2017–2024) |
| `sources` (built: `scripts/build_sources.py`) | discharges + state CAFO lists | CAFOs, sewage treatment plants and industrial facilities per year, with `discharge` = measured / unknown / none |
| `wa_ecology` | WA Ecology water rights | points of diversion, places of use |
| `ca_calwatrs` | CA water rights (CalWATRS, replaces eWRIMS) | points of diversion, places of use |

```bash
python scripts/download_sources.py                     # everything in the config
python scripts/download_sources.py --only nc_deq wqp   # selected sources
```

Every source is collected for the whole United States; data that comes per state
(FEMA flood zones, water quality, ECHO) is stored one folder per state, e.g.
`raw/wqp/NC/`, so a study can pick its states. Set `out` in `configs/sources.yaml` first.
How each source is downloaded, with its gaps: [docs/data_sources.md](docs/data_sources.md).

## Checking what we have for one state

`scripts/inspect_state.py` reads the download folder (it changes nothing) and shows
everything collected for one state, for manual verification:

```bash
python scripts/inspect_state.py --raw /scratch/wyr6fx/knowledge-graph/raw --state NC
python scripts/inspect_state.py --raw /scratch/wyr6fx/knowledge-graph/raw --state NC \
    --focus-huc4 0302 0303 --date 2018-09-16 --out inspect_NC
```

It writes to `inspect_<ST>/`:

| File | What it is |
|---|---|
| `report.md` | one section per dataset (OK / PARTIAL / MISSING / N/A): counts, types, date ranges, units, and a "check by hand" list |
| `cafo_links.csv` | one row per CAFO with what each dataset says at that spot: HUC12, NHDPlus catchment, nearest NHD pond and its type, nearest stream and its order, Atlas 14 25-yr 24-h depth, Stage IV rainfall on `--date`, FEMA flood zone, nearest water-quality station, nearest ECHO NPDES facility |
| `samples.md` (+ `samples/*.csv`) | 10 records per dataset (`--samples`), each with links to check it against the source: Google satellite view, FEMA flood map, NOAA Atlas 14 table, ECHO facility report, WQP station page. CAFO samples include up to 3 in the floodplain; rainfall samples are the 10 wettest CAFOs on `--date` |
| `map.html` | interactive map: CAFOs (click for all the links above, plus satellite / FEMA / NOAA links), satellite imagery to check lagoons, rainfall on `--date`, Atlas 14 grid, FEMA SFHA within 2 km of CAFOs, NHDPlus streams and nearby ponds, WQP stations, ECHO CAFO permits, HUC8 outlines |

The state's area comes from WBD's `states` column. NHDPlus links, streams and flood
zones are computed for the focus HUC4s only (default: the two with the most CAFOs);
everything else covers the whole state. `--min-order` sets the smallest stream order
drawn (default 4); lower values make the map heavier. Rainfall days that exist only
as GRIB (2016, 2019, 2020) are read from the tar and converted from mm to inches.

Flood zones are read one row group at a time: a statewide file is large (NC: 183,013
polygons, 3.2 GB of geometry, more than 14 GB once loaded in geopandas). For NC the whole
check takes about a minute and under 4 GB of memory.

## Building the knowledge graph

`scripts/build_graph.py` turns the downloaded data for a state into node and edge tables
(Parquet). Method, every rule and the known limitations: [docs/knowledge_graph.md](docs/knowledge_graph.md).

```bash
python scripts/build_graph.py --raw /scratch/wyr6fx/knowledge-graph/raw --state NC --out graph_NC
python scripts/build_graph.py --raw /scratch/wyr6fx/knowledge-graph/raw --state NC \
    --huc4 0302 0303 --storm 2018-09-13 2018-09-18 --out graph_NC_capefear_neuse
```

| Nodes | Edges |
|---|---|
| `reach` (V_R, NHDPlus flowlines) | `flows_to` reach→reach: split share f_e, discharge Q_w, travel time τ_e |
| `pond` (V_P, NHD lakes/ponds/reservoirs) | `drains_to` cafo/lagoon/pond/field→reach: overlap-area weight |
| `lagoon` (V_P, from NC DEQ lagoon counts) | `pond_on_reach`, `has_lagoon` |
| `cafo` (NC DEQ permits) | `observes` wq_station→reach |
| `wq_station` (WQP) | `discharges_to` npdes_facility→reach |
| `npdes_facility` (ECHO) | `same_site` cafo→npdes_facility |

Reaches, CAFOs and lagoons carry flood-zone (FEMA SFHA), design-storm (Atlas 14 R_u) and
storm rainfall (Stage IV, `--storm`) attributes. Load with
`kgdata.graph_io.load_tables("graph_NC")`, or `to_networkx(...)` for a networkx graph.
For the Cape Fear basin (HUC4 0303) the build takes about 2.5 minutes and 5.5 GB of memory.

### Source graph (CAFOs, sewage plants, water, HUC areas)

`scripts/build_source_graph.py` builds a smaller graph with only these nodes: `huc4`, `huc8`,
`huc12`, `reach` (rivers, streams, canals), `junction` (where reaches meet), `waterbody` (lakes/ponds, reservoirs, estuaries),
`cafo` (state CAFO list) and `sewage` (sewage treatment plants), for one year of
`raw/sources/<ST>/source_year.parquet` (run `scripts/build_sources.py` first). Needs WBD,
NHDPlus HR for the HUC4s, ECHO and the state CAFO list.

```bash
python scripts/build_source_graph.py --raw /scratch/wyr6fx/knowledge-graph/raw --state CA --out graph_CA
python scripts/build_source_graph.py --raw /scratch/wyr6fx/knowledge-graph/raw --state CA --huc4 1804 \
    --year 2024 --cafo-drains-to --out graph_CA_1804
```

| Edge | From → to | Rule |
|---|---|---|
| `discharges_to` | sewage → reach / waterbody | nearest water within 500 m of each ECHO outfall (the plant point if it has none) |
| `flows_to` | reach → junction → reach; reach → waterbody; waterbody → reach; waterbody → waterbody | NHDPlusFlow (each connection u → v goes through the junction where u ends and v starts; f_e at splits = QAMA share); a waterbody is entered/left where its flow path starts/ends |
| `passes_through` | reach → waterbody | the flow path inside the waterbody |
| `drains_to` | waterbody → reach; huc12 → huc12; cafo → reach (`--cafo-drains-to`) | catchment of an off-network waterbody; WBD `tohuc`; Cal-FF footprint share per catchment |
| `contains` | huc4 → huc8 → huc12; huc12 → reach / waterbody / junction / cafo / sewage | code prefix; HUC12 holding the reach midpoint or the point |
| `outlet` | huc12 → reach | reach where the HUC12's water leaves (lowest HydroSeq inside) |

Checks in `graph_report.md`: `flows_to` is acyclic (lake shortcut edges that would close a
loop are dropped), f_e sums to 1. ECHO outfall coordinates are decimal degrees in CA and
packed DMS in NC; the format is chosen per state. San Joaquin (HUC4 1804, 2018 test): 385,037
reaches, 20,955 waterbodies, 919 CAFOs, 26 sewage plants (25 linked to water), 28 s.

Check it on satellite imagery (`<graph>/graph_map.html`), drawn as a graph: every node is one
point (reach = midpoint of its flowline, junction = the shared end point of the lines that meet there, waterbody/HUC = a point inside, CAFO/plant = its point) and
every edge a straight arrow between two node points. GIVEN edges are taken from the data as
published (thin); BUILT edges were constructed by a rule (dashed, bright; click for the rule's
inputs). Every edge type is its own layer; the NHD shapes are background layers, off by default. `--detail-huc8` picks the watersheds
drawn in full (all reaches, lakes, lake/pond/CAFO edges); default: the HUC8 with most sewage plants.

```bash
python scripts/map_source_graph.py --graph graph_CA_1804 --raw /scratch/wyr6fx/knowledge-graph/raw \
    --detail-huc8 18040003 18040001
```

#### Load into Neo4j

`scripts/export_neo4j.py` writes the graph folder as Neo4j bulk-import files (`<graph>/neo4j/`):
one CSV per node type (label `Reach`, `Junction`, `Waterbody`, `HUC12`, `CAFO`, `SewagePlant`, ...)
and one per edge table (type `FLOWS_TO`, `DISCHARGES_TO`, `CONTAINS`, ...). Every node keeps its
`id` and gets a WGS-84 point `location`. Neo4j must be stopped during the import.

```bash
python scripts/export_neo4j.py --graph graph_NC_0303
NEO4J_HOME=/path/to/neo4j bash graph_NC_0303/neo4j/import.sh      # replaces database "neo4j"
$NEO4J_HOME/bin/neo4j start
$NEO4J_HOME/bin/cypher-shell -f graph_NC_0303/neo4j/schema.cypher  # id constraints, point indexes
```

`queries.cypher` has examples: what a HUC8 contains, CAFOs and sewage plants upstream of a
reach, the downstream path from a plant, water near a point. Tested with Neo4j Community 2026.10
on NC 0303: 177,206 nodes and 380,389 relationships imported in 5 s.

### Utah hydrology graph (rivers, diversions, wells, aquifers, fields)

`scripts/build_utah_graph.py` builds a hydrology graph for Utah. Every node is a point; the river is
a chain of points (junction, waterbody, diversion) and each river edge is one NHD reach between two of them.

| Node | Source |
|---|---|
| `huc4`, `huc8`, `huc12` | WBD |
| `junction` | NHDPlus HR line ends (source, confluence, split, join, outlet) |
| `waterbody` | NHD: lake/pond, reservoir, treatment pond, marsh, playa |
| `diversion`, `well`, `spring` | Utah points of diversion (TYPE Surface / Underground / Spring), rows at one place merged |
| `water_right` | Utah water rights with a kept point of diversion (type, priority, cfs, acre-ft, uses) |
| `aquifer` | UGS aquifer areas |
| `field` | WRLU 2025, land use Agricultural (crop, irrigation method, status, acres) |

| Edge | From → to | Rule |
|---|---|---|
| `flows_to` | junction / waterbody / diversion → same | given: NHDPlusFlow; built: lakes merged into one node, reach cut where a diversion (≤ 100 m) sits on it |
| `diverts_for` | diversion / well / spring → water_right | given: points of diversion |
| `irrigates` | water_right → field | built: field ≥ 50 % inside place-of-use polygons and the right covers ≥ 10 % of it |
| `pumps_from`, `fed_by` | well → aquifer, spring → aquifer | built: point inside the aquifer area |
| `overlies` | field → aquifer | built: ≥ 50 % of the field over the aquifer |
| `drains_to` | field / off-river waterbody → junction; huc12 → huc12 | built: end of the reach of its NHD catchment; given: WBD `tohuc` |
| `contains` | huc4 → huc8 → huc12 → every node | given: code; built: point in polygon |

Points of diversion are kept when the right is approved or perfected (`SUMMARY_ST` A or P);
monitoring wells are dropped.

```bash
R=/scratch/wyr6fx/knowledge-graph/raw
python scripts/download_utah.py --out $R/utah                                   # state layers (~15 min)
python scripts/build_utah_graph.py --raw $R --list-huc4                          # Utah HUC4s (needs WBD 14-17)
python scripts/download_nhdplus_hr.py --huc4 <those HUC4s> --out $R/nhdplus_hr --delete-zip --delete-gdb
python scripts/build_utah_graph.py --raw $R --out graph_UT
python scripts/build_utah_graph.py --raw $R --huc4 1602 \
    --huc8 16020201 16020202 16020203 16020204 --out graph_UT_utahlake              # pilot
python scripts/map_utah_graph.py --graph graph_UT_utahlake --raw $R --huc 160202010302
python scripts/export_neo4j.py --graph graph_UT_utahlake
python scripts/map_utah_nodes.py --raw $R --huc12 160202020503                   # raw node layers only, toggleable
```

Pilot (Utah Lake, Spanish Fork, Provo, Jordan; 115 HUC12s, 43 s): 16,847 fields, 21,500 water
rights, 3,127 diversions, 15,790 wells, 528 springs, 2,957 waterbodies, 10,873 junctions, 13
aquifers; `flows_to` has no loop. 4,631 fields (31 % of the actively irrigated ones) link to a source: 5,520
of 13,523 place-of-use polygons carry no water right number, and company-share water is often not
mapped to fields. Most ponds off the river lie in NHDPlus sink catchments (no surface outlet), so
they have no `drains_to`.

### Utah simple graph (raw records as nodes; for pattern analysis)

`scripts/build_utah_simple.py` builds the simplest version: every node is one raw record with all its
raw attributes, and every edge is either given by an ID in the data or made by one geometric rule.

| Node | Source | id |
|---|---|---|
| `HUC8`, `HUC12` | WBD | `huc8:<code>`, `huc12:<code>` |
| `Catchment` | NHDPlusCatchment + by the same NHDPlusID: its stream (VAA: StreamOrde, MaxElevSmo/MinElevSmo cm, Slope m/m, TotDASqKm; EROM: QAMA ft³/s, VAMA ft/s), IncrROMA (RunOffMA mm/yr), IncrClimate (PrecipMM01..12 mm×100, TempMM01..12 °C×100); derived `precip_mm_yr`, `temp_c_yr` | `catchment:<NHDPlusID>` |
| `Flowline` | NHDFlowline (+ VAA, EROMMA by the same id) | `flowline:<NHDPlusID>` |
| `Waterbody` | NHDWaterbody | `waterbody:<Permanent_Identifier>` |
| `Field` | WRLU, one node per polygon per survey year (all raw columns: CropGroup, Description, IRR_Method, LU_Group, Acres, ...; `year`) | `field:<year>:<OBJECTID>` |
| `DiversionPoint` | Points of Diversion with irrigation use (all raw columns) | `diversion_point:<OBJECTID>` |

| Edge | Given / built | Rule |
|---|---|---|
| HUC8 `contains` HUC12 | given | huc12 starts with huc8 |
| HUC12 `contains` Catchment | built | HUC12 with the largest share of the catchment area (`share`) |
| Catchment `contains` Field / Waterbody | built | catchment with the largest share of the polygon's area (`share`) |
| Catchment `contains` DiversionPoint | built | point inside the catchment |
| Field `adjacent_to` Field | built | same year; polygons share part of their boundary (`shared_m`) |
| Field `previous_year` Field | built | the field of the next earlier year holding the largest share of this field's area (`iou`, `share_new`, `share_old`, `same_shape`) |
| Catchment `drains_to` Flowline | given | same NHDPlusID |
| Flowline `flows_to` Flowline | given | NHDPlusFlow |
| Catchment `flows_to` Catchment | given | NHDPlusFlow between the catchments' flowlines (same NHDPlusID); through flowlines without a catchment when needed (`hops`) |
| Flowline `passes_through` Waterbody | given | WBArea_Permanent_Identifier |

```bash
R=/scratch/wyr6fx/knowledge-graph/raw
# pilot (4 HUC8s around Utah Lake)
python scripts/build_utah_simple.py --raw $R --huc 16020201 16020202 16020203 16020204 --out graph_UT_simple
python scripts/map_utah_simple.py --graph graph_UT_simple --huc12 160202020503 [--year 2024]
python scripts/export_neo4j.py --graph graph_UT_simple                             # queries.cypher: pattern + temporal queries
```

Whole state (every HUC12 whose WBD `states` lists UT):

```bash
R=/scratch/wyr6fx/knowledge-graph/raw
python scripts/download_sources.py --only wbd                                       # WBD (skip if $R/wbd/14..17 exist)
python scripts/download_utah.py --out $R/utah                                       # 2025 + water layers, statewide
python scripts/download_utah.py --out $R/utah --layers wrlu_2024 wrlu_2023 wrlu_2022 wrlu_2021
python scripts/build_utah_simple.py --raw $R --state UT --list-huc4                 # HUC4s to download
python scripts/download_nhdplus_hr.py --huc4 <those HUC4s> --out $R/nhdplus_hr --delete-zip --delete-gdb
python scripts/build_utah_simple.py --raw $R --state UT --out graph_UT_state        # all WRLU years found
python scripts/export_neo4j.py --graph graph_UT_state
```

`--years 2025 2024` limits the WRLU years. Fields are one node per polygon per year
(`field:<year>:<OBJECTID>`); `previous_year` links each field to the field of the next earlier year
at the same place (largest share of its area), with `iou`, `share_new`, `share_old`, `same_shape`.

Pilot (4 HUC8s, 115 HUC12s, 2.5 min, 3.3 GB peak): 28,072 fields, 48,606 diversion points, 14,607
catchments, 13,372 flowlines, 3,063 waterbodies; 52,353 field neighbour pairs. Neo4j import: 107,839
nodes, 174,685 relationships; all 7 example queries run in < 3 s.

#### Field pixels: AlphaEarth, TESSERA, NAIP

`scripts/field_pixels.py` extracts every pixel of each agricultural field (WRLU `Landuse = Agricultural`) for
every survey year in a graph. A pixel belongs to a field when its centre lies inside the polygon.

| Source | Pixel | Values | Years | Output (in `<graph>/features/`) |
|---|---|---|---|---|
| `aef` AlphaEarth (Earth Engine `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) | 10 m | A00..A63 | field year | `aef/year=<y>/block_*.parquet`: field, x, y, epsg, A00..A63 |
| `tessera` TESSERA v1.1 (geotessera) | 10 m | T000..T127 | field year | `tessera/year=<y>/tile_*.parquet`: field, x, y, epsg, T000..T127 |
| `naip` NAIP (Planetary Computer) | 0.6 m | R, G, B, NIR, mask | 2021, 2024 | `naip/<naip_year>/<year>/<OBJECTID//1000>/<OBJECTID>.tif` + `naip/index_<naip_year>.parquet` |

`<source>_fields_<year>.parquet` counts pixels per field (0 = no pixel centre inside the field). Runs resume.

```bash
pip install earthengine-api "geotessera>=0.11" pystac-client planetary-computer   # geotessera needs Python >= 3.12
earthengine authenticate
python scripts/field_pixels.py aef --graph graph_UT_state --plan                    # counts and sizes, no download
python scripts/field_pixels.py aef --graph graph_UT_state --huc12 160202020503 --ee-project <project>   # small test
python scripts/field_pixels.py aef --graph graph_UT_state --ee-project <project> --workers 16
python scripts/field_pixels.py tessera --graph graph_UT_state --raw-dir $R/tessera
python scripts/field_pixels.py naip --graph graph_UT_state            # --match nearest: 2022/2023/2025 fields get the nearest NAIP year
```
Read one source as a table: `pyarrow.dataset.dataset("graph_UT_state/features/aef", partitioning="hive")`.

### Map of the discharges dataset

```bash
python scripts/map_discharges.py --raw /scratch/wyr6fx/knowledge-graph/raw --year 2024
```

Writes `discharges_map_<year>.html` on a satellite basemap, per state:
- NPDES facilities: colour = facility type, grey = stopped that year, dot size = `--size`
  (default `total_waste_kg`; also `nitrogen_kg`, `ammonia_kg`, `bacteria_count`, `flow_mgd`);
  click for the facility's row, hover for where it discharges;
- lines from each facility to its discharge points, ending in a dot at the outfall (ECHO
  outfall coordinates, stored as packed degrees-minutes-seconds without the minus sign;
  converted). Shown for facilities that report a discharge; outfalls of the others (mostly
  stormwater, many per site, into ditches and storm pipes) are a separate layer, off by default.
  Checked in the Cape Fear basin: wastewater outfalls lie a median 52 m from an NHD stream
  (49% within 50 m), closer than the facility address points (median 112 m); stormwater
  outfalls a median 167 m;
- animal feeding operations from the state lists (NC DEQ 2,099; Iowa DNR 14,316;
  Cal-FF 2,121): current lists, not tied to `--year`.

`--states NC IA` limits the states, `--year` picks the year.

### Map of the pollution sources

```bash
python scripts/map_sources.py --raw /scratch/wyr6fx/knowledge-graph/raw --year 2024
```

Writes `sources_map_<year>.html` from `raw/sources/<ST>/source_year.parquet` on a satellite
basemap: CAFOs (orange), sewage treatment plants (blue), industrial facilities (pink), one layer
per state and type. Filled dot = discharge measured (size = `--size`, default `total_waste_kg`),
hollow ring = discharge unknown, grey = stopped; cyan lines to the discharge points of the
measured plants and facilities. Click a source for its row.

Water network under the sources (NHDPlus HR + WBD):

```bash
python scripts/map_sources.py --raw /scratch/wyr6fx/knowledge-graph/raw --year 2024 \
    --states NC --detail-huc8 03030006 03030007
```

- every state: HUC8 watershed outlines (hover for the code) and rivers of stream order
  ≥ `--rivers-min-order` (default 6; 0 = none);
- `--detail-huc8`: watersheds drawn in full: every stream and canal (colour = mean velocity,
  canals orange, width = order; hover for flow, velocity, order, reach ID), flow-direction
  arrows, the catchment of each reach (layer off by default), and lakes/ponds, reservoirs,
  swamps and sewage ponds. One HUC8 (e.g. Black River, 03030006: 14,045 reaches, 13,280
  catchments, 4,776 waterbodies) adds about 15 MB to the HTML, so pick a few.

## Ontology

Node types, relations, levels and rules of the graph: [docs/ontology.md](docs/ontology.md)
(machine-readable: `configs/ontology.yaml`).

## Location-correction agents

How each node's claimed location is checked and corrected against 2025 imagery (search
with a fixed 500 × 500 px window, Grad-CAM, rule-based / Bayesian / RL policies):
[docs/agent_search.md](docs/agent_search.md) (draft).
