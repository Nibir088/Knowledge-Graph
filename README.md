# Utah Hydrology Knowledge Graph

Farm fields in Utah linked to the water that reaches them: catchments, streams, lakes, diversion points,
water rights, canals, and yearly snow, reservoir, streamflow and precipitation. Nodes are raw records with all
their raw attributes. Edges are either **given** by an ID in the data or **built** by one stated geometric rule.
Every edge carries a `method`.

Docs: `docs/Utah_Hydrology_Knowledge_Graph.md` (and `.docx`). Older code (other states, earlier graph
versions, agents) is in `dump/`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

| Step | Script | Writes |
|---|---|---|
| 1 Download | `download_wbd.py` | `$R/wbd/<hu2>/WBDHU{8,12}.parquet` |
| | `download_utah.py` | `$R/utah/`: WRLU fields (2021–2025), Points of Diversion, Place of Use, Distribution Network |
| | `download_nhdplus_hr.py` | `$R/nhdplus_hr/<huc4>/`: catchments, flowlines, waterbodies, flow table, VAA, EROM, runoff, climate |
| | `download_water_supply.py` | `$R/supply/`: yearly precipitation grids, SNOTEL, reservoirs, USGS gauges (optional) |
| 2 Build | `build_utah_simple.py` | `<graph>/nodes/*.parquet`, `<graph>/edges/*.parquet`, `graph_report.md` |
| 3 Use | `export_neo4j.py` | `<graph>/neo4j/` (CSV + import command + `queries.cypher`) |
| | `map_utah_simple.py` | `<graph>/map_<huc12>.html` |
| | `field_pixels.py` | `<graph>/features/`: AlphaEarth, TESSERA, NAIP per field pixel |
| | `field_season.py` | `<graph>/features/season_fields_<y>.parquet`: monthly ET (OpenET) and NDVI (Sentinel-2) per field-year |
| | `polaris_soil.py` | `<graph>/features/soil_fields.parquet`: POLARIS soil (texture, sand, clay, organic matter, pH, ksat, water holding, with p5/p95) per field; `--attach` puts it on the field nodes |
| | `attach_yearly.py` | adds to an existing graph: Catchment growing-season temperature, reference ET, precipitation per year; Field monthly ET and NDVI |

Whole state:

```bash
R=/scratch/wyr6fx/knowledge-graph/raw
python scripts/download_wbd.py --out $R/wbd
python scripts/download_utah.py --out $R/utah
python scripts/download_utah.py --out $R/utah --layers wrlu_2024 wrlu_2023 wrlu_2022 wrlu_2021
python scripts/build_utah_simple.py --raw $R --state UT --list-huc4
python scripts/download_nhdplus_hr.py --huc4 <those HUC4s> --out $R/nhdplus_hr --delete-zip --delete-gdb
python scripts/download_water_supply.py all --out $R/supply --ee-project <your-gcp-project>
python scripts/build_utah_simple.py --raw $R --state UT --out graph_UT_state
python scripts/export_neo4j.py --graph graph_UT_state
python scripts/map_utah_simple.py --graph graph_UT_state --huc12 160202020503
```

Prediction on top of the graph (fallow / irrigation method / crop group with a check-asking agent):
`python -m agkg all --graph graph_UT_state`; see `agkg/README.md`.

Pilot (4 HUC8s around Utah Lake): `--huc 16020201 16020202 16020203 16020204 --out graph_UT_simple`.
Every download resumes; `download_nhdplus_hr.py` re-extracts a HUC4 whose files lack a column it now asks for.

## Nodes

| Node | Source | id |
|---|---|---|
| `HUC8`, `HUC12` | WBD | `huc8:<code>`, `huc12:<code>` |
| `Catchment` | NHDPlusCatchment + by the same NHDPlusID its stream (VAA: StreamOrde, MaxElevSmo/MinElevSmo cm, Slope m/m, TotDASqKm; EROM: QAMA ft³/s, VAMA ft/s), IncrROMA (RunOffMA mm/yr), IncrClimate (PrecipMM01..12 mm×100, TempMM01..12 °C×100); derived `precip_mm_yr`, `temp_c_yr`; with supply: `ppt_mm_<y>` (calendar year), `ppt_wy_mm_<y>` (water year) | `catchment:<NHDPlusID>` |
| `Flowline` | NHDFlowline (+ GNIS_Name, VAA, EROMMA) | `flowline:<NHDPlusID>` |
| `Waterbody` | NHDWaterbody (+ GNIS_Name) | `waterbody:<Permanent_Identifier>` |
| `Field` | WRLU, one node per polygon per survey year (CropGroup, IRR_Method, LU_Group, Acres, ...; `year`) | `field:<year>:<OBJECTID>` |
| `DiversionPoint` | Points of Diversion with irrigation use | `diversion_point:<OBJECTID>` |
| `WaterRight` | one per water right number (WRNUM) in Points of Diversion or Place of Use: the key the two share, not a raw row | `water_right:<WRNUM>` |
| `PlaceOfUse` | Place of Use, irrigation | `place_of_use:<RECORD_ID>` |
| `NetworkNode` | Distribution Network nodes (canal points, reservoirs, deliveries, ...) | `network_node:<NodeId>` |
| `DeliveryArea` | Distribution Network polygons | `delivery_area:<OBJECTID>` |
| `SNOTELStation` | NRCS SNOTEL + `swe_apr1_in_<y>`, `swe_peak_in_<y>`, `prec_wy_in_<y>`, `swe_apr1_median_in` | `snotel:<stationTriplet>` |
| `ReservoirStation` | NRCS reservoir + `storage_mar_acft_<y>` (end of March), `storage_sep_acft_<y>`, averages, capacity | `reservoir:<stationTriplet>` |
| `StreamGauge` | USGS gauge + `mean_cfs_<y>`, `acre_ft_<y>`, `n_days_<y>` (water years) | `usgs:<site id>` |

`<y>` = 2021–2025; a water year runs from 1 October of the year before.

## Edges

| Edge | Given / built | Rule |
|---|---|---|
| HUC8 `contains` HUC12 | given | huc12 starts with huc8 |
| HUC12 `contains` Catchment | built | HUC12 with the largest share of the catchment area (`share`) |
| Catchment `contains` Field / Waterbody | built | catchment with the largest share of the polygon's area (`share`) |
| Catchment `contains` DiversionPoint / NetworkNode / stations | built | point inside the catchment |
| Field `adjacent_to` Field | built | same year; polygons share part of their boundary (`shared_m`) |
| Field `previous_year` Field | built | field of the next earlier year with the largest share of this field (`iou`, `share_new`, `share_old`, `same_shape`) |
| Catchment `drains_to` Flowline | given | same NHDPlusID |
| Flowline `flows_to` Flowline | given | NHDPlusFlow |
| Catchment `flows_to` Catchment | given | NHDPlusFlow between the catchments' flowlines; through flowlines without a catchment when needed (`hops`) |
| Flowline `passes_through` Waterbody | given | WBArea_Permanent_Identifier |
| DiversionPoint `under_right` WaterRight | given | WRNUM |
| WaterRight `used_on` PlaceOfUse | given | WRNUMS of the place of use lists it |
| PlaceOfUse / DeliveryArea `covers` Field | built | ≥ 10% of the field area inside the polygon (`share` of the field, `share_polygon`) |
| DiversionPoint `diverts_into` NetworkNode | given | NodeId |
| NetworkNode `flows_to` NetworkNode | given | network line FromNode → ToNode (`FlowlineName`, `FlowlineType`, `Lining`, `length_m`) |
| NetworkNode `delivers_to` DeliveryArea | given | NodeId |
| ReservoirStation `measures` Waterbody | built | inside the lake polygon, else the nearest lake within 1 km with a shared name word (`match`, `distance_m`) |
| StreamGauge `measures` Flowline | built | nearest flowline within 500 m whose drainage area matches the gauge's (0.67–1.5 × when the stream name is in the gauge name, else 0.8–1.25 ×; `da_ratio`, `name_match`) |

## Water supply (`download_water_supply.py`)

| Source | What | Access |
|---|---|---|
| `precip` | gridMET daily precipitation (4 km) summed per calendar and water year; `--dataset daymet` for 1 km | Earth Engine (`earthengine authenticate`) |
| `snotel` | 1 April and peak snow water equivalent, water-year precipitation, 1 April median | NRCS AWDB REST API |
| `reservoir` | end-of-March and end-of-September storage with the 1991–2020 average | NRCS AWDB REST API |
| `usgs` | water-year mean discharge of every Utah gauge | USGS Water Data API (`API_USGS_PAT` raises the rate limit) |

Years with an incomplete precipitation sum (fewer than 365 days) are left out of the graph and listed in
`graph_report.md`. The NRCS Surface Water Supply Index is only published in PDF reports, so it is not included;
its inputs (reservoir storage and streamflow) are.

## Field pixels (`field_pixels.py`)

Every pixel of each agricultural field (WRLU `Landuse = Agricultural`) per survey year; a pixel belongs to a
field when its centre lies inside the polygon.

| Source | Pixel | Values | Output (in `<graph>/features/`) |
|---|---|---|---|
| `aef` AlphaEarth (Earth Engine `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) | 10 m | A00..A63 | `aef/year=<y>/block_*.parquet` |
| `tessera` TESSERA v1.1 full run (geotessera Zarr store) | 10 m | T000..T127 | `tessera/year=<y>/tile_*.parquet` |
| `naip` NAIP 2021, 2024 (Planetary Computer) | 0.6 m | R, G, B, NIR, mask | `naip/<naip_year>/<year>/<OBJECTID//1000>/<OBJECTID>.tif` |

```bash
pip install earthengine-api "geotessera>=0.11" pystac-client planetary-computer   # geotessera needs Python >= 3.12
python scripts/field_pixels.py aef --graph graph_UT_state --ee-project <project> --workers 16
python scripts/field_pixels.py tessera --graph graph_UT_state
python scripts/field_pixels.py naip --graph graph_UT_state
```

Pixel tables hold `field, x, y, epsg` and the values; `<source>_fields_<year>.parquet` counts pixels per field.
Read one source as a table: `pyarrow.dataset.dataset("graph_UT_state/features/aef", partitioning="hive")`.

## Field season (`field_season.py`)

One row per agricultural field-year: the field's own monthly evapotranspiration (OpenET ensemble, mm) and NDVI
(Sentinel-2, clouds removed with Cloud Score+), April..October of the same year, mean over the polygon (Earth Engine
reduceRegions, batches of 500 fields). `--check` prints what the collections hold and 5 fields: run it first.

```bash
python scripts/field_season.py --graph graph_UT_state --ee-project <project> --check
python scripts/field_season.py --graph graph_UT_state --ee-project <project> --workers 8
```

Output `<graph>/features/season/year=<y>/*.parquet` (per batch, a stopped run continues) and
`season_fields_<y>.parquet` (field, et_m04..et_m10, ndvi_m04..ndvi_m10).

## Field soil (`polaris_soil.py`)

POLARIS (Chaney et al. 2016, 2019): probabilistic 30 m soil maps for the contiguous US, from SSURGO with machine
learning. The script downloads the 1 x 1 degree tiles under the fields (Utah: about 25) for 8 properties (sand, clay,
om, ph, ksat, bd, theta_s, theta_r), 3 depths (0-5, 5-15, 15-30 cm) and 3 stats (mean, p5, p95), averages the pixels
inside each field polygon (a field smaller than a pixel takes the pixel under it) and writes a 0-30 cm summary per
field: `soil_sand_pct, soil_clay_pct, soil_om_pct, soil_ph, soil_ksat_cmhr, soil_bd, soil_theta_s, soil_theta_r,
soil_water_storage, soil_texture` and `_p5` / `_p95` ranges. `--check` gets one tile of two layers: run it first.

```bash
python scripts/polaris_soil.py --graph graph_UT_state --check
python scripts/polaris_soil.py --graph graph_UT_state --attach
```

Output `<graph>/features/soil/tile_*.parquet` (per tile, a stopped run continues), `soil_fields_layers.parquet`
(every layer, POLARIS units: om and ksat in log10) and `soil_fields.parquet`. `--base-url` can point to a folder of
tiles already downloaded, with the server's layout (`<prop>/<stat>/<depth>/lat<S><N>_lon<W><E>.tif`).

## Yearly values into the graph (`attach_yearly.py`)

```bash
python scripts/download_water_supply.py climate --out $R/supply --ee-project <project>   # gridMET Apr-Sep
python scripts/attach_yearly.py --graph graph_UT_state --supply $R/supply --season graph_UT_state/features
```

Catchment + `tmean_gs_c_<y>`, `eto_gs_mm_<y>`, `ppt_gs_mm_<y>`; Field + `et_m04..et_m10`, `ndvi_m04..ndvi_m10`.
`kgagent netfeat` reads them from the graph (groups `climate`, `season`).

## Pilot numbers

4 HUC8s around Utah Lake, WRLU 2021–2025, 26 min, 3.2 GB peak:

| | count |
|---|---:|
| fields (5 years) / diversion points / catchments / flowlines / waterbodies | 138,615 / 48,606 / 14,607 / 13,372 / 3,063 |
| water rights / places of use / network nodes / delivery areas | 26,130 / 13,523 / 2,088 / 197 |
| SNOTEL / reservoir stations / stream gauges | 19 / 5 / 27 |
| stream gauges on a flowline (drainage area matches) | 19 of 27 (5 have no drainage area) |

Irrigated acres (LU_Group = Active IR) per year: 64% lie in a place of use, 40% in one whose water right has a
diversion point, 82% in a distribution-network delivery area, 91% in either.
