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

`qwen_step.py`: for the fields where Copy + F + G is least sure (the hard 10%, at most 2,000 per run), it writes the
field's facts from the knowledge graph as text and asks Qwen for this year's label with a confidence and a one-line
reason. The facts: last 3 years (crop, irrigation, land use), size and county, satellite change, water rights and
sources, catchment, this year's labels of the picked fields linked to it, last year's labels of touching fields, and
the model's estimate. Nothing from this year's survey except the picked labels. Qwen's answer is combined with the
model; the weight is chosen on picked fields treated as unknown. Reports full macro-F1, accuracy, accuracy on
changed fields and on hard fields: Copy, Copy + F + G, + Qwen, Qwen alone. Examples (prompt, answer, true label) in
`qwen/examples_<task>.md`.

Model: **Qwen4-35B-A3B** (FP8; 35B parameters, 3B active per token). It needs **one H100 or H200** (not A100) and
vLLM >= 0.36 (nightly for now). Thinking is off by default (`--reasoning off`); `--reasoning low` or `high` lets it
think first (slower).

Once, on the login node (a separate environment for vLLM so the main one is not changed):

```
pip install --user uv
uv venv .venv-llm
uv pip install --python .venv-llm/bin/python -U vllm tiktoken --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

Then (default model Qwen/Qwen4-35B-A3B-FP8 on one H200; another model as the first argument):

```
sbatch -A YOUR_ALLOCATION lastyear/run_qwen.sbatch
sbatch -A YOUR_ALLOCATION --gres=gpu:h100:1 lastyear/run_qwen.sbatch
sbatch -A YOUR_ALLOCATION lastyear/run_qwen.sbatch Qwen/Qwen4-35B-A3B-FP8 --reasoning low --tasks crop
python lastyear/qwen_step.py --graph graph_UT_state --out graph_UT_state/lastyear --report-only
```

Test without a model: `--backend rule` (answers the model's estimate).
