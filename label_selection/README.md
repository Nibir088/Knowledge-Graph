# label_selection

Which fields to label in a new region, for irrigation (IRR_Method), with no labels before the pick.
Test zones: HUC8s with at least 5000 labelled farm fields; each is labelled on its own. One year at a time.
The smaller HUC8s are not used for now.

Every method only changes how the k fields are picked; the classifier, inputs, budgets
(1, 2, 2.5, 5, 10, 15, 20, 25 % of the HUC8), seeds (10) and scores are the same.
Macro-F1 and minority F1 leave out classes with fewer than 20 fields in the HUC8 (`--min-class-fields`), for every
method: one or two fields of such a class would otherwise swing the score. Their F1 is still shown per class.

| file | what it does |
|---|---|
| `common.py` | AlphaEarth means from the graph's pixel files (cached in --out), load the fields of a year (HUC8, label, crop, AlphaEarth; land-use group not used), the classifier, the scores |
| `experiment.py` | shared loop: test zones x budgets x seeds, train on the pick, score the rest, write `<method>.md` / `.csv`; a method supplies `pick(ctx, k, seed)` (and optionally `prepare`) |
| `random_pick.py` | step 1: random pick |
| `kmedoids_pick.py` | step 2: k-means on AlphaEarth + crop, then the field nearest each centre (no labels, no graph) |
| `stratified_pick.py` | crop-stratified random: each crop gets its share of the picks, random inside the crop (no labels, no graph) |
| `kg.py` | field-to-field links from the knowledge graph: touching, same place of use, water right, source, delivery area |
| `degree_pick.py` | KG degree: the fields linked to the most other fields of the HUC8 (no labels, no AlphaEarth) |
| `vote_test.py` | test: on the same picks, does a simple network vote (labels of linked picked fields) beat model F? reach, vote accuracy, F accuracy, macro-F1 with and without the vote |
| `kgcover_pick.py` | our pick: greedy on U = 0.5 x feature coverage + 0.5 x network coverage (touching + same place of use); LP bound (via its dual) and free bound on the best possible U in `kgcover_bound.md` |
| `clustercover_pick.py` | cluster pick: k-means into k/2 clusters, one centre field each; then each cluster bids its best next field (gain in coverage inside the cluster: look-alikes + touching / place of use), and the label goes to the highest bid; every cluster counts the same in the global goal |
| `vopt_pick.py` | uncertainty pick: greedy on G = share of the classifier's average uncertainty (over all fields) removed by the labels, no labels needed (V-optimal design). `--rff 1000`: nonlinear (kernel) version. `--mode choose`: tries f x k cluster centres (f = 0, 0.25, 0.5, 1) before the greedy and keeps the set with the largest G (`vopt_choose*_y.md`) |
| `agent.py` | network agent: for each field not picked, chooses whom to trust (F or one link's vote); reward weighted for rare classes; trained on the non-test HUC8s, tested on the test zones against F, F + vote and the best possible choice; picks random, kmedoids, kgcover |
| `combine.py` | spreading labels over several hops (5 link types + nearest fields) and a class agent that scores every class from F, the one-hop votes and the spread labels (so it can answer a class no single candidate gives); trained on the non-test HUC8s; compared with F, the saved agent and spreading alone |
| `nn_check.py` | diagnostic, not a method (uses every label): how often a field's nearest AlphaEarth neighbour has a different label, 1-NN / 10-NN scores with all labels known, per-class mismatch and confusion; and at our budgets, the share of fields whose nearest pick has another label (term 3 of the bound) |
| `ceiling.py` | ceiling of model F: trained on every field of each test zone and scored on the same fields (training F1, the potential of full training) |
| `spatial_check.py` | diagnostic: can the labels of nearby fields on the map predict a field? mismatch of the nearest field on the map vs in AlphaEarth, map 1-NN / 10-NN and touching with all labels known, 5-fold F vs F + map-neighbour inputs; at our budgets: nearest pick on the map and F + map-neighbour inputs from the picks |
| `fg_network.py` | F + G: a network model G learned in each HUC8 from its own picked labels only (predicts a field from its neighbours' F predictions / picked labels over the 5 link types and the nearest fields on the map); final = log P_F + log P_G with a fixed equal weight; compared with F and the saved agent on the largest test zones |
| `subset_room.py` | step 0 diagnostic (uses labels, non-test HUC8s only): how much F + G changes with the subset picked: many random and kmedoids subsets per HUC8 and budget, best subset vs kmedoids, and which subset properties go with a good score |
| `geometry_check.py` | does field size / shape (area, perimeter, compactness, elongation, convexity, vertices) or the spread of AlphaEarth pixels inside the field add to model F? 5-fold ceiling and at budgets 1 / 5 / 25%, plus medians by class |
| `rare_pick.py` | step 1: label-free pick for F + G and the rare classes (weighted k-means on AlphaEarth + crop, field shape and map position, weights pulling toward distinct groups). `--mode tune` picks one setting per budget on the non-test HUC8s, kept only if it beats kmedoids on average and in most HUC8s (macro and minority), else kmedoids; `--mode test` runs it once on the test zones |
| `proxy_check.py` | can a label-free score (F + G on pseudo-labels from k-means groups, pseudo-group cover, AlphaEarth cover) pick the better of many candidate subsets? correlation with the true F + G score and the gain of choosing by the proxy, on the non-test HUC8s |
| `proxy_pick.py` | seed-choosing pick, tested once on the test zones: kmedoids with 10 seeds, keep the seed with the best mean rank of AlphaEarth cover and pseudo cover (rule fixed from proxy_check.py); vs the kmedoids mean, with zones improved and worst drop |
| `uncertainty.py` | uncertainty: A. spread across seeds (std, worst seed, range) of random/kmedoids + F / F + G / agent from fg_network.csv; B. trust in each prediction for F vs F + G (entropy, NLL, ECE, accuracy of most/least confident 20%, share of errors found among the least confident 10/20%), plus reliability tables |
| `baselines.py` | published baselines vs F + G on the same zones, picks, budgets, seeds and scores: LightGBM, label propagation, Correct and Smooth, GCN, GraphSAGE (graph = the same 6 link types, equal weights); picks random, kmedoids, FeatProp; wins per HUC8 and Wilcoxon p for F + G vs each |
| `sage_g.py` | can G improve GraphSAGE? SAGE, SAGE + G (G on SAGE's probabilities), SAGE + G(F) (the G of F + G), link-type-aware RSAGE (one neighbour weight per link type) and RSAGE + G / G(F), vs SAGE: wins per HUC8 and Wilcoxon p |
| `pooled.py` | pooled test, no HUC8s: all fields of the test zones (or `--all`: the state) as one region, k % picked from the whole pool (random, kmedoids, FeatProp), every model (baselines, F + G, SAGE + G, RSAGE), vs SAGE and vs F + G paired by seed |
| `huc_count.py` | how many HUC8s and fields: fields left out at each step (not agricultural, no label, no HUC8, no AlphaEarth, no map position), HUC8s by size group with their share of the fields, one row per HUC8 |

Run from the repo root:

```
python label_selection/random_pick.py   --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/kmedoids_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/stratified_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/degree_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/vote_test.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/kgcover_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/agent.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/clustercover_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/agent.py --graph graph_UT_state --out graph_UT_state/label_selection --load --name agent_clustercover --picks kmedoids clustercover
python label_selection/vopt_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/vopt_pick.py --graph graph_UT_state --out graph_UT_state/label_selection --rff 1000
python label_selection/vopt_pick.py --graph graph_UT_state --out graph_UT_state/label_selection --rff 1000 --mode choose
python label_selection/combine.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/nn_check.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/ceiling.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/spatial_check.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/fg_network.py --graph graph_UT_state --out graph_UT_state/label_selection --top 3
python label_selection/subset_room.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/geometry_check.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/rare_pick.py --graph graph_UT_state --out graph_UT_state/label_selection --mode tune
python label_selection/rare_pick.py --graph graph_UT_state --out graph_UT_state/label_selection --mode test
python label_selection/proxy_check.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/proxy_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/uncertainty.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/baselines.py --graph graph_UT_state --out graph_UT_state/label_selection --picks kmedoids   # also --picks random, --picks featprop (one job each)
python label_selection/sage_g.py --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/pooled.py --graph graph_UT_state --out graph_UT_state/label_selection --picks random   # also --picks kmedoids, --picks featprop (one job each)
```

`--load` uses the agent already saved by the agent.py run (no retraining), so the kmedoids rows match agent.md.
