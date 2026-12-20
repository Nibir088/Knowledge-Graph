# The framework: model, agent, orchestrator, baselines

What `lastyear/agent_step.py` does, in plain words. Task: each farm field's crop (or irrigation method, or
fallow) in 2023, for all 157k Utah fields, with only a few fields surveyed.

## The setting

- **Surveyed fields:** a small share (e.g. 1%) is picked and its true 2023 label is known.
- **Allowed:** last year's survey (2022 and earlier), satellite data, the knowledge graph.
- **Not allowed:** any 2023 survey value of a field that was not picked.
- **Copying last year** is not a method we report.

## Step by step

| Step | What happens | Who |
|---|---|---|
| 1 Model | predicts every field from its 2023 AlphaEarth satellite embedding, last year's labels, its neighbours and a last-year prior | classifier, no LLM |
| 2 Hard fields | the 500 fields where the model is least sure | rule |
| 3 Evidence | for each hard field, Qwen calls tools on the knowledge graph (at most 6) | LLM agent |
| 4 Answer form | Qwen states: changed or not, the crop now, its reasoning steps, and the evidence ids each step uses | LLM agent |
| 5 Calibration | 300 surveyed fields are hidden and go through steps 1–4, so their right answers show how far to trust Qwen | rule |
| 6 Decision | the orchestrator decides: did it change? If yes, Qwen's crop; if no, last year's crop | orchestrator, no LLM |

### The model (step 1)
- **F:** a softmax classifier on AlphaEarth (64 numbers per field) plus last year's labels, trained on the surveyed fields.
- **G:** adjusts each field by its linked fields (touching, same place of use, same water right, same source, same
  canal, 10 nearest).
- **Last-year prior:** leans toward last year's label as much as the surveyed fields kept theirs.

### The agent's tools (step 3)

| Tool | Evidence |
|---|---|
| history | every past year: crop, irrigation, land use; years in a row unchanged |
| transitions | how fields with the same last-year crop changed in the graph's past years, and to what |
| satellite | how much the AlphaEarth picture changed since last year (percentile) |
| look_alike | the 10 surveyed fields whose AlphaEarth picture this year is most similar, and their crops |
| season | monthly NDVI (greenness) and ET (water use), April–October, this year and last year, with a summary: peak month, green months, drops (cuttings, harvest) |
| soil | POLARIS soil, 0–30 cm: texture, sand, clay, organic matter, pH, drainage (ksat), water holding, with p5–p95 ranges; does not change between years, so it says what the field can grow, not whether it changed |
| supply | walks the graph upstream: field → place of use → water right → its main surface diversion point (else its canal's intake, else its own catchment) → every catchment upstream (flows_to); reports snowpack (April 1, % of median), reservoir storage (March, % of average and of capacity), precipitation (% of normal), river flow (this year vs last), this year and last year; plus the source kind (surface or wells) and seniority (earliest priority year, rank among active rights of the same kind in the HUC8) |
| canal | the field's canal system (delivery area → canal network walked upstream to the river intake): canals, rivers at the intake, surveyed fields on the system (crop now, how many changed), share of the system fallow in each past year |
| neighbours | surveyed linked fields: crop now, how many changed and to what |
| water | water rights, priority year, sources, flow, canal delivery area |
| place | acres, county, elevation, rain, temperature |
| model | the model's top 5 crops and its probability that the field changed |

Qwen chooses which tools to call and in what order. Tool turns are fast (no thinking). The final answer is given
after thinking, in a JSON form the server enforces.

### The orchestrator (step 6)
- **Faithful:** every evidence id Qwen cites was really received, and its satellite claim matches the satellite
  result.
- **Did it change?** A logistic regression on calibration fields, using Qwen's "changed" (split by faithful or
  not), Qwen's change probability, the model's change probability, the satellite change and the NDVI-curve change.
  The threshold is chosen on calibration fields for the best accuracy.
- **To what?** v2: Qwen's crop. v1 (kept for comparison): the model's crop with rotation rates and Qwen's top 3.

## Baselines in the report

| Group | Method | What it is |
|---|---|---|
| No LLM | AlphaEarth classifier (F) | this year's satellite embedding only |
| No LLM | F + last year's labels | adds last year's survey as inputs |
| No LLM | F + neighbours (G) + last year | adds the knowledge-graph links |
| No LLM | Model: F + G + last-year prior | our base model (step 1) |
| No LLM | Model + NDVI/ET curves | the same model with the season curves as inputs: does the LLM add anything beyond the data? |
| No LLM | Model + POLARIS soil | the model with the soil summary as inputs |
| No LLM | Model + NDVI/ET + soil | both |
| No LLM | Model + upstream water supply | the model with the supply numbers (log % of normal this year and last year, flow ratio, seniority, surface, canal) as inputs |
| No LLM | Model + river and canal links (G) | G with two more link types: same canal system, same named river or creek in the HUC8 |
| LLM alone | One-shot Qwen | Qwen gets one fixed block of facts and answers once (`qwen_step.py`) |
| LLM alone | Agent: Qwen's own answer | the agent's answer, no orchestrator |
| Ours | Orchestrator v1 / v2 | agent + orchestrator |
| Reference | Upper bound | perfect change decision + Qwen's crop; uses the truth, not a method |

The graph-network baseline (RSAGE) is in `lastyear_test.py`; it is slow, so it is not repeated here.

## Scores

| Score | Meaning |
|---|---|
| hard fields acc. | accuracy on the 500 hard fields (where the LLM is used) |
| full macro-F1 | F1 averaged over crop classes with at least 20 fields, over all fields |
| minority F1 | the same over the smaller classes |
| full acc. | accuracy over all fields |
| changed fields acc. | accuracy on fields (not surveyed) whose crop changed since last year |

## How to read the agent's behaviour (end of `agent.md`)

- **Step 1 / step 2 table:** how often each method says "changed", its precision and recall, and whether it gets
  the crop right on changed and on unchanged fields.
- **Which changes:** the most common real changes (e.g. Corn → Winter Wheat) and who gets them right.
- **Tool use:** which tools Qwen calls, and the first tool it calls.
- **Faithfulness:** the share of faithful answers, and how often "changed" is right for faithful versus
  unfaithful answers.
- `conv_*.jsonl` holds every conversation; `examples_crop.md` shows 15 in full.
