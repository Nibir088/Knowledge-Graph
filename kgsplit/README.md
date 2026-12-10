# kgsplit: train / validation / test split of the field-years

Separate from `agkg`. Reads only `nodes/field.parquet` and the `contains`, `previous_year`, `adjacent_to` edges.
No labels of other years are used to split.

```bash
python -m kgsplit --graph G --by UNIT --frac TRAIN VAL TEST --out FOLDER [--seed 0] [--years ...] [--landuse Agricultural|all] [--link-iou 0]
```

| `--by` | unit kept whole in one split |
|---|---|
| `huc2` … `huc12` | HUC of the field's catchment (Catchment `contains` Field, HUC12 `contains` Catchment) |
| `basin`, `subarea`, `county` | WRLU `Basin`, `SubArea`, `County` column of the field |
| `field` | one physical field: field-years joined by `previous_year` edges (all years of a field in one split) |
| `field_year` | each field-year alone (the same field can be in several splits) |

`--frac` is the share of **field-years** for train, validation and test. Units are shuffled with `--seed`; each
split first gets one unit, then each unit goes to the split furthest below its share. With few units (for
example 3 basins) the shares cannot be met; the report shows the shares reached.

Output in `--out`:
- `split.parquet`: `id, year, unit, field, split` (`split` = train | val | test | none; none = no unit, e.g. no HUC)
- `settings.json`
- `split_report.md`: units, field-years, physical fields and acres per split; field-years per year; leakage checks
  (same physical field in two splits; validation / test fields with an adjacent field in train); label shares
  (`LU_Group`, `IRR_Method`, `CropGroup`) per split; the units in each split (when 200 or fewer)
