# label_selection

Which fields to label in a new region, for irrigation (IRR_Method), with no labels before the pick.
Test zones: HUC8s with at least 5000 labelled farm fields; each is labelled on its own. One year at a time.
The smaller HUC8s are not used for now.

Every method only changes how the k fields are picked; the classifier, inputs, budgets
(1, 2, 2.5, 5, 10, 15, 20, 25 % of the HUC8), seeds (10) and scores are the same.

| file | what it does |
|---|---|
| `common.py` | AlphaEarth means from the graph's pixel files (cached in --out), load the fields of a year (HUC8, label, crop, AlphaEarth; land-use group not used), the classifier, the scores |
| `experiment.py` | shared loop: test zones x budgets x seeds, train on the pick, score the rest, write `<method>.md` / `.csv` |
| `random_pick.py` | step 1: random pick |
| `kmedoids_pick.py` | step 2: k-means on AlphaEarth + crop, then the field nearest each centre (no labels, no graph) |

Run from the repo root:

```
python label_selection/random_pick.py   --graph graph_UT_state --out graph_UT_state/label_selection
python label_selection/kmedoids_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
```
