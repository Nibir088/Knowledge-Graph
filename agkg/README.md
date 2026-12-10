# agkg: agentic KG framework for field-level land-use prediction

An imagery model gives each field-year a first guess p0. For the fields where p0 is uncertain, an agent decides
which knowledge-graph checks to run (water rights, basin supply, history, neighbours, ...) and when to stop. A
frozen additive update model turns the answers into the final prediction, with an exact contribution per check:

    logit p = logit p0 + Σ_{k asked} g_k(x_k) + Σ_{(a,b) both asked} g_ab(x_a, x_b)

The agent maximises `log p(true label) − λ · Σ cost`. Neighbour checks read current predictions, so an outer
loop repeats until fewer than 0.5% of labels flip (3 rounds at most).

Tasks: **fallow** (LU_Group: Active IR vs Idle/Fallow), **irrigation** (IRR_Method; Wheel → Sprinkler, Dry Crop
→ None), **crop** (CropGroup). Change them in `config.py`.

## Run

Input: a graph built by `scripts/build_utah_simple.py` (with the supply data) and field pixels from
`scripts/field_pixels.py` (`<graph>/features/aef`, `<graph>/features/tessera`).

```bash
pip install -r requirements.txt          # includes torch
python -m agkg all --graph graph_UT_state            # prepare .. backtest; outputs in graph_UT_state/agkg/
```

One step at a time (each reads what the earlier steps wrote):

```bash
python -m agkg prepare coverage --graph graph_UT_state     # look at agkg/coverage.md before going on
python -m agkg checks base update agent --graph graph_UT_state
python -m agkg predict baselines evaluate --graph graph_UT_state
python -m agkg faithfulness backtest --graph graph_UT_state
python -m agkg scenario --graph graph_UT_state --spec '{"kind": "replay", "target_year": 2025, "source_year": 2021}'
```

Options: `--tasks fallow irrigation`, `--test-huc8 …`/`--val-huc8 …` (default: a stable 20% / 20% of HUC8s),
`--gate uncertain|all` (fields the agent acts on; default uncertain p0, as planned — `all_checks_gated` is
every check on those same fields), `--budget 6`, `--rl-iters 40`, `--max-episodes 50000`, `--embedding aef|tessera` (base-model ablation; use a
separate `--work` folder), `--no-ablations`, `--work <folder>`.

**No temporal information:** `--temporal off` splits by HUC8 only (train / val / test basins, all years in
each) and leaves out everything that reads another year of a field: last year's label, fallow history,
previous_year links in R-GCN, the last-year baseline and the backtest. Use its own `--work` folder.

Step-by-step run and code-review order: `GUIDE.md`.

**Network with missing labels:** `--observed 0.5` with `prepare` (or any later step) stores the setting: half the
field-years (stable hash) have observed labels. Neighbour and same-water-right checks read those labels instead
of predictions, Correct & Smooth uses them, and evaluation scores only the other half. Without it the run is
inductive: no same-year label of another field is ever read.

LLM steps (optional): a local open-weight Qwen model, no paid API. Serve it on a GPU node with any
OpenAI-compatible server, then point agkg at it:

```bash
vllm serve <Qwen model folder or HF id> --port 8000          # on a GPU node (pip install vllm)
export AGKG_LLM_URL=http://<gpu node>:8000/v1                 # default http://localhost:8000/v1
export AGKG_LLM_MODEL=<name the server lists>                 # default: the first model it serves
```

Ollama works the same way (`AGKG_LLM_URL=http://localhost:11434/v1`). `AGKG_LLM_THINK=1` lets the model think
before answering (slower). Answers are JSON constrained by a schema; one retry if a reply does not parse.

```bash
python -m agkg llm-plan --graph graph_UT_state --n 200        # LLM planner baseline vs greedy / PPO
python -m agkg llm-propose --graph graph_UT_state             # new checks as Cypher, for review
python -m agkg scenario --graph graph_UT_state --text "2025 with 2021's snowpack in the Provo basin"
python -m agkg explain --graph graph_UT_state                 # --no-llm: template text, no API
```

## Steps and outputs (in `<graph>/agkg/`)

| Step | Does | Writes |
|---|---|---|
| prepare | agricultural field-years, labels, splits; per-field embedding means; yearly supply table; `serves` (DiversionPoint → Field) and per-field rights | `fields`, `embeddings`, `node_year`, `serves`, `field_rights`, `field_groups` (.parquet) |
| coverage | 4 go / no-go checks: NodeId validity, share of fields served, dry + wet years per HUC8, fallow by priority × year | `coverage.md` |
| checks | every static check for every field-year; drops checks with > 30% missing unless "missing" is itself an answer | `checks.parquet`, `checks_meta.json`, `checks_report.md` |
| base | MLP on embeddings; out-of-fold logits (by HUC12) on training rows; temperature on 2024 | `models/base_<task>.pt`, `base_logits_<task>.npy` |
| update | additive update model trained with random check masks (no checks = p0 exactly) | `models/update_<task>.pkl` |
| agent | λ grid on validation (greedy); then imitation of a beam-search oracle (width 5, budget 6) with DAgger; then PPO | `models/agent_<task>.pkl`, `results/lambda_curve_<task>.csv` |
| predict | every method through the outer loop; ablations (no loop, no guard, minus each check family) | `predictions/<method>.npz` |
| baselines | last year's label, flat model (LightGBM or MLP) on embeddings + all checks, Correct & Smooth, R-GCN | `predictions/bl_<name>.npz` |
| evaluate | accuracy, macro-F1, balanced accuracy, log-loss, ECE, flip precision, checks and cost per field; conflict / dry / wet / no_history / changed / unchanged subsets; bootstrap CIs over HUC8s | `results/metrics.csv`, `results/report.md` (+ figure if matplotlib) |
| spatial | after `base`: true-label agreement of adjacent fields, fields under the same water right and the same HUC12 (same year) vs chance; partner-vote accuracy and how many imagery errors it fixes | `results/spatial.md`, `results/spatial.csv` |
| diagnose | after `update`: each check alone and all-but-one, per split, all and uncertain fields (accuracy, log-loss, flips right / wrong); recall per class base -> all checks | `results/diagnose.md`, `results/diagnose.csv` |
| faithfulness | deletion test, planted effect, aggregate attribution | `results/faithfulness.md` |
| backtest | year t water on year t−1 fields vs what happened in t | `results/backtest.md` |
| scenario | edit supply → rebuild indices (downstream reservoirs, basin) → recompute checks → rerun → report flips | `results/scenario_<name>.md` / `.parquet` |

## Splits

| split | years | HUC8s | used for |
|---|---|---|---|
| train | 2021–2023 | training | base, update and agent models |
| val | 2024 | training + validation | temperature, λ, early stopping |
| test_time | 2025 | training | new year |
| test_space | all | held out | new basins |

## Checks (`checks/library.py`)

| check | tier (cost) | tasks | KG path |
|---|---|---|---|
| senior_priority | 2 (2) | fallow, irrigation | Field ← serves ← DiversionPoint.PRIORITY |
| source_type | 2 (2) | fallow, irrigation | surface / well / both among serving points |
| n_rights | 2 (2) | fallow, irrigation | distinct water rights serving the field |
| basin_supply | 2 (2) | fallow, crop | HUC8 supply index (snow, storage, flow % of normal) |
| upstream_storage | 3 (4) | fallow | reservoirs upstream along the catchment network |
| precip_pct | 1 (1) | all | catchment water-year precipitation % of normal |
| last_label | 1 (1) | all | previous_year (IoU ≥ 0.9) label |
| fallow_last_dry | 2 (2) | fallow | fallow in the driest earlier year? |
| stream_slope | 1 (1) | irrigation | catchment stream slope |
| upstream_farm_acres | 1 (1) | fallow | farmland upstream this year |
| neighbour_pred | 3 (4) | all | adjacent fields' current predictions (dynamic) |
| same_right_pred | 3 (4) | fallow | fields sharing a water right / delivery area (dynamic) |
| pred_crop | 1 (1) | fallow, irrigation | crop model output (dynamic) |

Add a check: one function with `@check(...)` in `checks/library.py`; it returns `(values, missing)` for every
field-year. Then rerun from `checks`.

## Layout

```
agkg/
  config.py  kg.py  pipeline.py  __main__.py
  data/      fields, build_embeddings, build_supply, build_serves, coverage
  checks/    registry, library, encode
  cache/     precompute
  models/    base, update, features
  agent/     env, greedy, oracle, imitation, rl, policies
  loop/      outer
  eval/      splits, metrics, baselines, faithfulness, backtest
  scenario/  scenarios, propagate
  llm/       client, components (planner, check proposals, scenario translation, explanations)
```
