# agkg guide: run it from the start, then review the code

Part 1 runs the pipeline on the whole-state graph, step by step, with what to look at after each step.
Part 2 is the order to read the code in, with what to check in each file.

---

## Part 1: run

### 0. Code and environment (once)

```bash
cd /sfs/gpfs/tardis/project/bii_nssac/people/wyr6fx/Knowledge-Graph
git pull
source .venv/bin/activate
pip install -r requirements.txt          # adds torch; CPU is enough for everything except the Qwen server
```

`G=graph_UT_state` below is your graph folder. Every output goes to a work folder (`--work`, default `$G/agkg`).

### 1. Choose the setting: one work folder each

| setting | flags | split | reads other years of a field? |
|---|---|---|---|
| A. time × space (the plan) | (none) | train 2021–23 / val 2024 / test 2025 on training HUC8s; held-out HUC8s for space | yes: last year's label, fallow history, previous_year links, last-year baseline, backtest |
| B. no temporal information | `--temporal off` | train / val / test by HUC8 only, all years in each | no |
| C. network with missing labels | `--observed 0.5` (with A or B) | as A or B; scored on the unobserved half | as A or B |

The setting is stored in `<work>/settings.json` the first time you pass it; later steps in that folder use it.
Do not switch settings inside one folder: start a new `--work`.

```bash
G=graph_UT_state
A="--graph $G --work $G/agkg_time"
B="--graph $G --work $G/agkg_notime --temporal off"
```

### 2. Check the inputs

```bash
ls $G/nodes $G/edges $G/features            # need features/aef and/or features/tessera (field_pixels.py)
```

Supply data must be in the graph (`build_utah_simple.py` run with `$R/supply`): the `snotel_station`,
`reservoir_station`, `stream_gauge` nodes and `ppt_wy_mm_<year>` columns on `catchment`.

### 3. prepare + coverage

```bash
python -m agkg prepare coverage $A
```

Look at:
- the log: field-years per split, labels per task, `% of field-years have pixels` (should be near 100%),
  node_year counts per attribute, share of field-years with a serves edge
- `coverage.md`: four go / no-go checks. If (2) "field-years with a serves edge" is NO-GO (< 50%), the water-right
  checks cannot carry the method on their own; keep going, but read their results with that in mind

For B, run `prepare` once in A's folder, then copy the shared tables (prepare does not depend on the setting):

```bash
mkdir -p $G/agkg_notime && cp $G/agkg_time/*.parquet $G/agkg_notime/
```

### 4. checks

```bash
python -m agkg checks $A
```

`checks_report.md`: missing share per check and task; checks with > 30% missing are dropped unless "missing" is
itself an answer (no water right, no stream). Copy `checks.parquet checks_meta.json` to B's folder as well (B
leaves out the temporal checks when it reads them).

### 5. base model

```bash
python -m agkg base $A
```

Log: training and validation accuracy per task, temperature T. This is p0, the imagery-only prediction.
Ablation AEF vs TESSERA: `--embedding aef` or `--embedding tessera` in a separate `--work`.

### 6. update model

```bash
python -m agkg update $A
```

Log: validation accuracy with no checks (must equal base) and with all checks. A WARNING means all checks
together are below base on validation: look at which checks hurt before trusting the agent (see part 2, update).

### 7. agent

```bash
python -m agkg agent $A                # --rl-iters 40 --max-episodes 50000 --budget 6 by default
```

Log: the λ grid (validation accuracy vs checks per field, `results/lambda_curve_<task>.csv`), the chosen λ, the
oracle / DAgger agreement, PPO reward, and the validation objective of greedy, imitation and PPO.

### 8. predict, baselines, evaluate

```bash
python -m agkg predict baselines evaluate $A
```

`results/report.md`: one table per task and split, method by method, with the bootstrap intervals over HUC8s
and the conflict / dry / wet subsets. The comparisons to read first:
- `ppo` vs `base`: does the KG help at all
- `ppo` vs `all_checks_gated`: same fields, every check: is the agent cheaper at the same accuracy
- `ppo` vs `bl_last_year` (A only), `bl_flat`, `bl_rgcn`: is it better than simple and graph baselines
- `ppo_no_loop`, `ppo_minus_<family>`: ablations

R-GCN is the slowest step; `--baselines last_year flat cs` skips it.

### 9. explanation tests, backtest, scenarios

```bash
python -m agkg faithfulness backtest $A          # backtest is skipped in B
python -m agkg scenario $A --spec '{"kind": "replay", "target_year": 2025, "source_year": 2021}'
python -m agkg scenario $A --spec '{"kind": "pct_normal", "target_year": 2025, "value": 60}'
```

`results/faithfulness.md` (deletion: top check should hurt more than a random one; planted effect: rank 1),
`results/backtest.md`, `results/scenario_<name>.md`.

### 10. Setting B and C

Same steps 5–9 with `$B` (after copying the tables, step 3 and 4). C: add `--observed 0.5` to a new folder.

### 11. LLM steps with Qwen (optional, local, free)

On a GPU node:

```bash
vllm serve <Qwen model folder or HF id> --port 8000
```

Where you run agkg:

```bash
export AGKG_LLM_URL=http://<gpu node>:8000/v1
python -m agkg llm-plan llm-propose explain $A
python -m agkg scenario $A --text "2025 with the 2021 snowpack in the Provo basin"
```

---

## Part 2: review the code (in this order)

Each file starts with a docstring saying what it does; the list says what to check.

| # | file | what it does | check |
|---|---|---|---|
| 1 | `config.py` | tasks, class lists, remaps, years, costs, thresholds | the label mapping (Wheel → Sprinkler, Dry Crop → None; fallow ignores Dry Ag / SubIRR), the uncertainty band, costs per tier |
| 2 | `kg.py` | reads the parquet graph | nothing task-specific |
| 3 | `eval/splits.py` | HUC8 roles; time × space split; `split_space` for --temporal off | which rows land where; rows of val HUC8s outside 2024 are unused in A |
| 4 | `data/fields.py` | the field-year table | agricultural filter, catchment / HUC joins, previous_year with IoU ≥ 0.9 |
| 5 | `data/build_embeddings.py` | per-field means of pixels | memory-safe sums; missing fields get NaN |
| 6 | `data/build_supply.py` | node_year: station %, catchment precip %, upstream storage, upstream acres, HUC8 aggregates, supply index | the normals used (1991–2020 medians / averages, NHDPlus QAMA and precip), HUC6 fallback, downstream traversal |
| 7 | `data/build_serves.py` | DiversionPoint → Field through water right + place of use, and through canal network + delivery area | active-status filter, priority parsing, source type |
| 8 | `data/coverage.py` | go / no-go report | thresholds (50% served; dry < 85, wet ≥ 100) |
| 9 | `checks/registry.py`, `checks/library.py` | the 13 checks | each check's KG path and its missing rule; `temporal=True` on the two history checks; dynamic checks read predictions (or observed labels in C) and never the field's own label |
| 10 | `checks/encode.py`, `cache/precompute.py`, `models/features.py` | bins / categories fitted on training rows; the cache | encoders fitted on train rows only |
| 11 | `models/base.py` | MLP p0, out-of-fold by HUC12 on training rows, temperature on val | no in-sample p0 reaches the update model |
| 12 | `models/update.py` | additive update model; random masks; exact attributions | zero init and no bias (no checks = p0); pair terms split half / half |
| 13 | `agent/env.py` | simulator: an episode is table lookups | reward = log p(true) − λ·cost; uncertainty gate |
| 14 | `agent/greedy.py`, `agent/oracle.py` | greedy sequences per field type; beam-search oracle (width 5, budget 6) | budget handling; STOP = action K |
| 15 | `agent/imitation.py`, `agent/rl.py`, `agent/policies.py` | policy network, DAgger, PPO; baseline policies | state encoding; masked actions |
| 16 | `loop/outer.py` | outer loop, guard, observed labels | which rows rerun each round; the guard reverts flips made only by neighbour checks |
| 17 | `pipeline.py`, `__main__.py` | the steps and settings | method list (`method_specs`), λ choice, what is saved |
| 18 | `eval/metrics.py`, `eval/baselines.py` | metrics, bootstrap; last year, flat, C&S, R-GCN | C&S labelled set; R-GCN reads only earlier years (none in B) and same-year groups |
| 19 | `eval/faithfulness.py`, `eval/backtest.py` | explanation tests; backtest | deletion and planted-effect logic |
| 20 | `scenario/scenarios.py`, `scenario/propagate.py` | scenario specs and the rerun | edits act on station and catchment inputs only; everything downstream is recomputed |
| 21 | `llm/client.py`, `llm/components.py` | local Qwen over an OpenAI-compatible server; planner, check proposals, scenario text, explanations | prompts; the planner sees answers only for checks it asked |

---

## Pilot test (synthetic embeddings: the steps work, the accuracies do not mean anything)

Every step ran on the 4-HUC8 pilot. Two findings to re-check on the whole state:
- A: the agent only acts where p0 is uncertain, and copying last year's label scored higher than it.
  If that holds on real data, try `--gate all`.
- B (no temporal information): each check helped a little on the two training basins and hurt on the other two,
  and all checks together were below base on validation. With only 2 training HUC8s the basin-level checks
  do not carry over to a new basin; the whole state has many more HUC8s.
