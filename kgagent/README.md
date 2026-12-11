# kgagent: improve the AlphaEarth predictions with the network, inside the training data

```bash
python -m kgagent oof baselines agent --pred graph_UT_state/splits/huc8/aef_mlp --work graph_UT_state/splits/huc8/agent
```

Rules
1. A field never sees its own label, nor any label of another year (no temporal labels).
2. The AlphaEarth predictions on training fields are out of fold: the training units of the split (HUC8s, basins,
   fields, ...) are put into 5 folds, and each fold is predicted by a model trained on the other 4.
3. Every gain is measured out of fold: whatever is learned on 4 folds is scored on the 5th.
4. Main score: macro-F1 (classes weighted equally).

| step | file | what | writes |
|---|---|---|---|
| oof | `oof.py` | out-of-fold AlphaEarth predictions for every training field-year | `oof_<task>.parquet` |
| baselines | `baselines.py`, `evidence.py`, `context.py` | network statistics (true labels of other training fields of the same year: adjacent, same place of use, same delivery area, same HUC12; the field's water-right and catchment facts) and what they add: neighbour vote; selector (per field, AlphaEarth or the vote, learned from confidence and neighbour agreement); correction model per block and all blocks (`--model mlp` or `lr`, no class weighting) | `baselines.md`, `baselines.csv` |
| agent | agent.py | per field: queries evidence blocks one at a time (adjacent, place_of_use, delivery, huc12, water_right, catchment), then STOP; a decision model gives the class from AlphaEarth + the blocks seen. Policy learned by fitted Q-iteration; reward = right (rarer classes weighted a little more) - lambda x queries; one policy per `--lambdas` | agent.md, agent.csv, agent_<task>.parquet |
