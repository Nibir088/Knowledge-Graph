# label_selection

Which fields to label in a new region, for irrigation (IRR_Method), with no labels before the pick.
Each HUC8 is its own region; one year at a time.

| file | what it does |
|---|---|
| `common.py` | load the fields of a year (HUC8, label, crop, land-use group, AlphaEarth), the classifier, the score |
| `random_pick.py` | baseline: pick a budget of fields at random (1, 2, 2.5, 5, 10, 15, 20, 25 % of the HUC8), train, score the rest |

Run from the repo root:

```
python label_selection/random_pick.py --graph graph_UT_state \
    --features graph_UT_state/splits/huc8/aef_mlp/features_aef.parquet \
    --out graph_UT_state/splits/huc8/label_selection
```
