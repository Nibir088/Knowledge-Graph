# final

Two final tests, same data (every labelled field of the state, 2023, every HUC8), same budgets, seeds and scores:

1. `final_test.py`: the whole state as **one pool**, no HUC8s (picks and models over all fields at once).
2. `final_huc_test.py`: **per HUC8, one overall score**. Each HUC8 on its own (picks, inputs, links and models
   inside the HUC8); then the predictions of all HUC8s are scored once over all fields of the state, not as a
   mean of per-HUC8 scores.

## 1. One pool

- Every labelled field of the state (2023) is one pool. k = budget % of all fields is picked without labels,
  by one of 7 picks:
  - `random`
  - `kmedoids` (clustering): k-means on AlphaEarth + crop, then the field nearest each centre
  - `featprop`: kmedoids on graph-smoothed inputs
  - `stratified`: crop-stratified random
  - `degree`: the most-linked fields in the knowledge graph
  - `kgcover`: greedy on AlphaEarth + network coverage (the same pick for every seed)
  - `clustercover`: k-means into k/2 clusters, then clusters bid for the other picks
- Budgets 1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30 %. 5 seeds by default (`--seeds`).
- Models (settings as in `label_selection/`, nothing tuned): F, LGBM, LP, C&S, GCN, SAGE, F + G (ours),
  SAGE + G, SAGE + G(F), RSAGE, RSAGE + G, RSAGE + G(F).
- Scores: macro-F1, minority F1 (classes under 10 % of the pool), accuracy; classes with fewer than 20 fields
  are left out of macro-F1.
  - **Full**: every field of the pool. A picked field counts with its own label, every other field with the
    prediction (the finished map).
  - **Unpicked**: the fields not picked only.
- Significance: each model vs SAGE and vs F + G, paired by seed (Wilcoxon).

| file | what it does |
|---|---|
| `final_test.py` | test 1; writes `final_<pick>.csv` (after each budget; `--resume` skips budgets done) and `final.md` |
| `final_huc_test.py` | test 2; writes `preds_<pick>/<huc8>.npz` per HUC8 (a stopped job just runs again and skips HUC8s done), `final_huc_<pick>.csv` and `final_huc.md` |

Run from the repo root, one job per pick (kgcover and clustercover are the slowest):

```
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks random
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks kmedoids
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks featprop
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks stratified
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks degree
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks kgcover
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks clustercover
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --report-only
```

## 2. Per HUC8, one overall score

- Each HUC8: k = budget % of its fields (at least 1), picked inside it without labels; inputs standardised in the
  HUC8; links and map neighbours inside the HUC8; every model trained on those picks only.
- All HUC8s' predictions together, scored once over every field (full and unpicked, as in test 1).
  k total = picks over all HUC8s; a small HUC8 still gets 1 pick, so it can be a bit above budget %.
- Picks (12): the 7 of test 1, plus
  - `vopt`, `vopt_rff`, `vopt_choose_rff`: uncertainty (V-optimal) pick, linear, kernel, kernel + choosing among
    cluster starts (`vopt_choose_rff` is by far the slowest)
  - `rare`: rare-class pick with the settings of `rare_pick.py --mode tune` (`--rare-theta`, default
    `GRAPH/label_selection/rare_theta.json`). Caution: tuned with the labels of the 1000-4999-field HUC8s, which are scored here.
  - `proxy`: seed choosing (the best of 10 kmedoids seeds by label-free cover scores). Caution: its rule was fixed
    with the labels of the HUC8s under 5000 fields, which are scored here.
- Models (14): the 12 of test 1, plus F + vote (`vote_test.py`) and F + map (`spatial_check.py`).
  Not here: the agent (`agent.py`) and the class agent (`combine.py`): they learn from other HUC8s' labels, and
  every HUC8 is scored here.

Run from the repo root, one job per pick:

```
python final/final_huc_test.py --graph graph_UT_state --out graph_UT_state/final_huc --picks random
```

The same with `--picks` kmedoids, featprop, stratified, degree, kgcover, clustercover, vopt, vopt_rff,
vopt_choose_rff, rare, proxy. Then:

```
python final/final_huc_test.py --graph graph_UT_state --out graph_UT_state/final_huc --report-only
```

## 3. Knowledge-graph attributes and split links

`kg_attr_test.py`: does the model gain from knowing WHAT fields share, not only THAT they share something?
Same setting as test 1 (one pool, same picks for every variant). Variants: base; +A (water-chain and catchment
attributes of each field as inputs: source type well / surface / spring, right type, uses, priority year, flow,
volume, place-of-use acres, catchment slope / elevation / precipitation / temperature, field acres); +S (same
source split by kind of source, plus a same-owner link, one learned weight each); +A+S. Models F, F + G, RSAGE,
RSAGE + G (and SAGE base / +A). Field columns that give the label away (IRR_Eff, LABEL, Label_Class) are never read.
Also writes `kgattr_links.md`: for each link, fields reached and the share of linked fields with the same label
(a diagnostic that uses the labels).

```
python final/kg_attr_test.py --graph graph_UT_state --out graph_UT_state/final_kgattr --picks random
python final/kg_attr_test.py --graph graph_UT_state --out graph_UT_state/final_kgattr --picks kmedoids
python final/kg_attr_test.py --graph graph_UT_state --out graph_UT_state/final_kgattr --report-only
```

## 4. Utah hazards from KnowWhereGraph, marked on every field

`kwg_hazards.py`: reads a KnowWhereGraph dump (Parquet files with columns subject, predicate, object) and finds
every hazard event placed in a Utah county: drought, frost, heat, flood, hail, wind, winter, wildfire (NIFC) and
burn areas (MTBS). An event is placed in a county by a spatial link to the county or to a place inside it (a cell,
a forecast zone linked to at most 3 counties), else through one linked node such as a fire's point of origin, else
by its own county code. Places linked to the whole state are not used. For each event it follows the links out
(4 steps) to get start and end dates, crop damage, property damage and acres burnt.

Every field then gets, for its county, in its survey year (`_y0`) and the year before (`_y1`): number of events per
group, days in drought, crop damage, property damage and fire acres. These are county-level numbers: every field in
a county gets the same values.

Outputs: `utah_hazards.csv` (one row per event and county), `county_year_hazards.csv`, `field_hazards.parquet`
(id, year, County, fips and the hazard columns), `utah_hazard_triples.parquet` (every triple kept) and
`kwg_hazards.md` (counts per type, how events were placed, events per year, field coverage, one example of each
type). Needs `pip install duckdb`. Run as a job: it scans the whole dump about ten times.

```
python final/kwg_hazards.py --kwg "PATH/TO/kwg" --graph graph_UT_state --out graph_UT_state/kwg_hazards
```
