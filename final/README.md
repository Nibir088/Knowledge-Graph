# final

Final result: the whole state as one pool, no HUC8s.

- Every labelled field of the state (2023) is one pool. k = budget % of all fields is picked without labels:
  random, or clustering (kmedoids: k-means on AlphaEarth + crop, then the field nearest each centre).
- Budgets 1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30 %. 5 seeds by default (`--seeds`).
- Models (settings as in `label_selection/`, nothing tuned): F, LGBM, LP, C&S, GCN, SAGE, F + G (ours),
  SAGE + G, SAGE + G(F), RSAGE, RSAGE + G, RSAGE + G(F).
- Scores: macro-F1, minority F1 (classes under 10 % of the pool), accuracy; classes with fewer than 20 fields
  are left out of macro-F1.
  - **Full**: every field of the pool. A picked field counts with its own label, every other field with the
    prediction (the finished map).
  - **Unpicked**: the fields not picked only.
- Significance: each model vs SAGE and vs F + G, paired by seed (Wilcoxon).

| file | what it does |
|---|---|
| `final_test.py` | the test above; writes `final_<pick>.csv` (after each budget; `--resume` skips budgets done) and `final.md` |

Run from the repo root, one job per pick:

```
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks random
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --picks kmedoids
python final/final_test.py --graph graph_UT_state --out graph_UT_state/final --report-only
```
