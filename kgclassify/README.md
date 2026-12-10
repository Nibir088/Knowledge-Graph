# kgclassify: AlphaEarth-only classification on a kgsplit split

```bash
python -m kgclassify --split graph_UT_state/splits/huc8 --out graph_UT_state/splits/huc8/aef_mlp
```

| step | what happens |
|---|---|
| features | each field-year = mean of its AlphaEarth pixels (64 numbers, A00..A63), whatever the field's shape or size; cached in `features_aef.parquet` (or `--embeddings` reuses an existing table such as `agkg_time/embeddings.parquet`) |
| labels | raw `CropGroup` (crop), `IRR_Method` (irrigation), `LU_Group` (fallow); no classes merged |
| model | `--model mlp` (64 → 256 → 256 → classes) or `linear`; trained on train, early stopping on validation; GPU when available (`--device`, `--batch`) |
| confidence | probability of the predicted class, temperature-scaled on validation |
| outputs | `metrics.md` / `metrics.csv` (accuracy, macro-F1, balanced accuracy, log-loss, ECE, per class, confusion matrix, accuracy per confidence band), `pred_<task>.parquet`, `model_<task>.pt` |
