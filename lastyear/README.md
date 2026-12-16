# lastyear

Predict this year's survey from **last year's survey** of the same field, this year's satellite picture
(AlphaEarth) and the knowledge graph. **No survey column of this year is an input**: this year's survey only gives
the labels of the k picked fields and the scores.

Three tasks on the same pool (farm fields of the year) and the same picks:

| task | label |
|---|---|
| irrigation | IRR_Method |
| crop | Description (Alfalfa, Pasture, Grass Hay, Corn, Fallow/Idle ...) |
| fallow | Fallow/Idle or not |

Last year = the same field in the year before (the `previous_year` link with the largest overlap): its irrigation
method, crop, crop group, land-use group and land use, plus how much the field's AlphaEarth changed.

Picks: random, kmedoids, change (half the budget = fields whose picture changed most, half = kmedoids).

Models: Copy last year; Copy + F + G (last year's label as a prior, changed only when the model is sure);
F, F + G, RSAGE + G without and with last year's inputs.

Scores: full macro-F1, minority F1 and accuracy over all fields, and **accuracy on the fields whose label changed
since last year** (Copy gets 0 there). Most fields keep last year's label, so the changed fields are the real test.

```
python lastyear/lastyear_test.py --graph graph_UT_state --out graph_UT_state/lastyear
python lastyear/lastyear_test.py --graph graph_UT_state --out graph_UT_state/lastyear --report-only
```

Options: `--year 2023`, `--tasks irrigation crop fallow`, `--picks random kmedoids change`, `--seeds 5`,
`--budgets 1 2 3 4 5 7 10 15 20 25 30`. Outputs: `lastyear_<task>_<pick>.csv` (resumes by budget),
`lastyear_stats.csv`, `lastyear.md`.
