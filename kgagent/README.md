# kgagent: improve the AlphaEarth predictions with the network, inside the training data

```bash
python -m kgagent oof baselines agent test --pred graph_UT_state/splits/huc8/aef_mlp --work graph_UT_state/splits/huc8/agent
python -m kgagent baselines agent test --partners pred --work graph_UT_state/splits/huc8/agent
python -m kgagent baselines agent test --partners prob --work graph_UT_state/splits/huc8/agent
```

Rules
1. A field never sees its own label, nor any label of another year (no temporal labels).
2. The AlphaEarth predictions on training fields are out of fold: the training units of the split (HUC8s, basins,
   fields, ...) are put into 5 folds, and each fold is predicted by a model trained on the other 4.
3. Every gain is measured out of fold: whatever is learned on 4 folds is scored on the 5th.
4. Main score: macro-F1 (classes weighted equally).
5. `--partners true` (default): partners' labels = true labels of other training fields.
   `--partners pred`: partners' labels as at test: a field of fold j reads the PREDICTED class (out-of-fold AlphaEarth)
   of partners in its own fold and the true label of partners in other folds (folds = split units, like test units).
   Outputs get the suffix `_pred` (baselines_pred.md, agent_pred.md, test_pred.md).
   `--partners prob`: no partner label at all: every partner gives its predicted probabilities (out-of-fold
   AlphaEarth; at test: AlphaEarth of the kgclassify model); true labels only as target and reward. Same setting in
   training and test (outputs `_prob`).

| step | file | what | writes |
|---|---|---|---|
| oof | `oof.py` | out-of-fold AlphaEarth predictions for every training field-year | `oof_<task>.parquet` |
| baselines | `baselines.py`, `evidence.py`, `context.py` | network statistics (true labels of other training fields of the same year), multi-hop on 3 paths: adjacency rings 1 / 2 / 3; water: same place of use > same water right > same diversion point; area: HUC12 > HUC10; plus same delivery area and the field's water-right and catchment facts. What they add: neighbour vote; selector (per field, AlphaEarth or the vote); correction model per block, per path (hops 1-2, 1-3), first hops only (`hop1`) and all (`--model mlp` or `lr`, no class weighting); table "do further hops help?" | `baselines.md`, `baselines.csv` |
| agent | agent.py | per field: queries evidence blocks one at a time (the 11 blocks above; a further hop only after the hop before it, so it decides how far to go on each path), then STOP; a decision model gives the class from AlphaEarth + the blocks seen. Policy learned by fitted Q-iteration; reward = right (rarer classes weighted a little more) - lambda x queries; one policy per `--lambdas` | agent.md, agent.csv, agent_<task>.parquet |
| test | test.py | D and the agents trained on ALL training field-years, scored on the TEST split. A: partners' labels from training fields only (test partners unlabelled; the honest score of the agent as it is). B: test partners' predicted class used in place of a label (round 1 AlphaEarth, then the method's own previous prediction; `--rounds`) | test.md, test.csv, test_<task>.parquet |
| map | errormap.py | satellite map of one region (`--huc8`, `--county` or `--basin`) and `--year`, for crop, irrigation and fallow (`--task` to choose): every field green (correct) / red (error), one layer per task, of the base AlphaEarth prediction for `--source oof` (training, out of fold) or `test`; hover: actual, predicted, confidence, second choice, size and shape, catchment, HUC12, places of use and water rights, delivery area; layers: catchments and HUC12s shaded by error rate, places of use, delivery areas, diversion points, streams; box: error rate by size and compactness | map_<source>_<year>_<region>.html |
| netcheck | netcheck.py | is the network correct? for each label (LU_Group, IRR_Method, CropGroup): share of field-years with a place of use, whose WRNUMS lists rights, linked to a WaterRight node, with a diversion point, with an active one, surface / well, in a delivery area (no model) | netcheck.md |
| netfeat | netfeat.py | network features per agricultural field-year, from the graph only (no label): shape, adjacency (no labels), water_right (places of use, rights: priority, type, uses, water duty, points by type), diversion (distances), canal (delivery area, canal length from the head), hydro (catchment, nearest stream / lake / marsh), supply_year (this year's rain, snow, reservoir storage, stream flow; junior x dry), climate (catchment precipitation, temperature, reference ET: normal and this year / 2 years before), season (when `scripts/field_season.py` was run: monthly ET and NDVI of the same year, peak, drops); each feature's graph path in the file's docstring | netfeat.parquet, netfeat_groups.json |
| network | network.py | how much the network knows: network only, AlphaEarth + network, per group; training (out of fold) and test (learned on all training, scored on test); feature check (constant / mostly missing features) | network.md, network.csv |
| label | label.py | which test fields should a person label so the graph fixes the most predictions? A budget (`--budgets`, share of test field-years) gets its true label; D (a correction on top of AlphaEarth, trained with the same share of training labels visible; labels only, `--facts` adds the field's water-right and catchment facts) carries them to the other test fields through the graph. Pick strategies: random, uncertain (lowest AlphaEarth confidence), huc12 (same share per HUC12), connected (uncertain fields with many uncertain neighbours, spread out), adaptive (connected in `--rounds` rounds, re-scored by D after each), errors first (upper reference). Scores: no graph vs with graph, unlabelled fields only, fields fixed / broken, net fixed per label | label.md, label.csv, label_<task>.parquet |
| rank | rank.py | active learning for fallow + irrigation (one visit = both labels): a ranker orders every test field by how much its label would help the OTHER fields. Inputs, from the graph: crop history (crop of the same field in every earlier year; never this year's crop), yearly water and weather (`--groups`, default supply_year climate season), and where labels are on each graph path. Learned by simulation on the training folds (a fold = a new region; value of a label = fields its label turns right minus wrong, credited along the graph; `--iters` rounds). Test: top k of each ranking (learned, random, uncertain, connected) labelled at each `--budgets`; D (correction on AlphaEarth) predicts the rest; error AUC = where errors remain | rank.md, rank.csv, rank_test.parquet |
