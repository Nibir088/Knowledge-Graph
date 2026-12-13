# label_selection

Which fields to label in a new region, for irrigation (IRR_Method), with no labels before the pick.
Test zones: HUC8s with at least 5000 labelled farm fields; each is labelled on its own. One year at a time.
The smaller HUC8s are not used for now.

| file | what it does |
|---|---|
| `common.py` | AlphaEarth means from the graph's pixel files (cached in --out), load the fields of a year (HUC8, label, crop, AlphaEarth; land-use group not used), the classifier, the score |
| `random_pick.py` | baseline: in each test zone (HUC8 with 5000+ fields), pick a budget of fields at random (1, 2, 2.5, 5, 10, 15, 20, 25 % of the HUC8), train, score the rest; mean ± std over 10 seeds |

Run from the repo root:

```
python label_selection/random_pick.py --graph graph_UT_state --out graph_UT_state/label_selection
```
