# kgcorrect: can spatial / network context improve the AlphaEarth predictions?

```bash
python -m kgcorrect --pred graph_UT_state/splits/huc8/aef_mlp
```

1. Reads `pred_<task>.parquet` from a kgclassify folder (AlphaEarth class probabilities of every field-year).
2. Builds context blocks from the graph (`context.py`; no labels read):

| block | what |
|---|---|
| adjacent | mean AlphaEarth prediction of the fields sharing a boundary (same year) |
| huc12 | mean AlphaEarth prediction of the other fields in the same HUC12 (same year) |
| place_of_use | mean AlphaEarth prediction of the other fields under the same place-of-use polygon(s) |
| delivery | mean AlphaEarth prediction of the other fields in the same canal delivery area(s) |
| water_right | the field's own water facts: has a place of use, number of rights, earliest priority year, surface / well point, in a delivery area |
| catchment | the field's catchment: mean precipitation and temperature, elevation, stream slope and order, this year's water-year precipitation / its 2021-2025 mean |

3. Fits a logistic regression ("corrector") on `log p_AlphaEarth` + one block, on the **validation** split, and scores it on **test**.
   `aef_only` (no block) is the control: the gain of a block = its macro-F1 minus `aef_only`.
4. Writes `<pred>/correct/correct.md` (accuracy, macro-F1, change vs control, flips right / wrong, coverage, F1 per class)
   and `corrected_<task>.parquet` (test rows, all blocks).
