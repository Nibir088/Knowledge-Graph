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

## Qwen reasoning over the knowledge graph

`qwen_step.py`: for the fields where Copy + F + G is least sure (the hard 10%, at most 2,000 per run), it gives
Qwen the field's facts from the knowledge graph as JSON and asks: did the field change since last year, and what is
it now? The facts: full history and how many years in a row it kept its state, size, county, catchment, satellite
change (level and percentile), water rights and sources, linked picked fields (their label now, how many changed and
to what), touching fields last year, the share of picked fields that changed, and the model's top 3 and its change
probability. Nothing from this year's survey except the picked labels.

Qwen thinks first (`--reasoning low`), then fills a fixed answer form that the vLLM server enforces (JSON schema):
history_pattern, change_due, satellite_signal, other_evidence, changed, answer, confidence, reason. Its answer is
combined with the model; the weight is chosen on picked fields treated as unknown. Reports full macro-F1, accuracy,
accuracy on changed fields and on hard fields. Every answer is saved in `qwen/answers_*.parquet`, and `qwen.md`
ends with "Does Qwen reason?": does it predict real changes (precision, recall, right new label), is its stated
evidence real (true change rate behind each value), does its satellite step follow the number it was given.
Examples (prompt, answer, true label) in `qwen/examples_<task>.md`.

Model: **Qwen3.8-27B** (August 2026, about 56 GB in BF16), split over **two A100s** (40 or 80 GB), with a standard
vLLM release. Qwen4-35B-A3B also works (`Qwen/Qwen4-35B-A3B-FP8` as the first argument) but needs an H100 / H200
and vLLM nightly. Thinking is off by default (`--reasoning off`); `--reasoning low` or `high` lets it think first
(slower).

Once, on the login node (a separate environment for vLLM so the main one is not changed):

```
pip install --user uv
uv venv .venv-llm
uv pip install --python .venv-llm/bin/python -U vllm --torch-backend=auto
```

Then:

```
sbatch -A YOUR_ALLOCATION lastyear/run_qwen.sbatch
sbatch -A YOUR_ALLOCATION lastyear/run_qwen.sbatch Qwen/Qwen3.8-27B --reasoning low --tasks crop
python lastyear/qwen_step.py --graph graph_UT_state --out graph_UT_state/lastyear --report-only
```

Test without a model: `--backend rule` (answers the model's estimate).

## Agent: Qwen collects evidence, the orchestrator decides

`agent_step.py` (explained in `FRAMEWORK.md`: steps, tools, orchestrator, baselines, scores). For each hard field (default 500), Qwen gets a short card (task,
options, last year's label) and calls tools on the knowledge graph one at a time (at most 6): `history`,
`transitions` (how fields with the same last-year label changed in the graph's past years), `satellite`
(AlphaEarth change), `look_alike` (picked fields with the most similar AlphaEarth picture this year), `neighbours`,
`water`, `place`, `model`, and `season` (monthly NDVI and ET, this year and last year, when the graph has them
from `field_season.py` + `attach_yearly.py`), and `soil` (POLARIS 0-30 cm texture, organic matter, pH, drainage, water
holding, from `scripts/polaris_soil.py`), `supply` (upstream snowpack, reservoirs, precipitation and river flow
at the field's water source, this year and last year, and its water right's seniority; `water_supply.py`) and
`canal` (its canal system and what surveyed fields on it do). Each result gets an id; Qwen then fills an answer form citing the ids. Tool choice
and the form are JSON schemas the server enforces; tool turns run without thinking, the final form with
`--reasoning low`.

The orchestrator (no LLM) decides in two steps, fitted on held-out picked fields run through the agent the same
way: (1) did it change? (Qwen's answer split by faithful or not, the model's change probability, satellite
percentile); (2) to what? (model + past transitions + Qwen's top 3). An answer is faithful when every cited id was
received and its satellite claim matches the satellite result.

`agent.md` compares, on the same hard fields: the model, one-shot Qwen (`qwen_step.py`, reused from its cache), the
agent's own answer, and agent + orchestrator; then change detection (precision, recall), the new label on changed
fields, tool use and faithfulness. Every conversation is saved (`conv_*.jsonl`). `--tools` and `--tag` run an
ablation (e.g. without `transitions`).

```
python lastyear/agent_step.py --graph graph_UT_state --out graph_UT_state/lastyear --tasks crop --picks random --budgets 1 --seeds 1
```
