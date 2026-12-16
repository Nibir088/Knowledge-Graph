# Agent version: the LLM collects evidence, the orchestrator decides

Design only, no code yet. It builds on `qwen_step.py` and keeps the same setting and scores (last year allowed;
nothing from this year's survey except the labels of the picked fields).

## Idea

Today Qwen gets one fixed block of facts and answers once. In the agent version:

- **Qwen collects evidence:** it starts with a small card for the field and calls tools on the knowledge graph to
  get what it thinks it needs, then fills the answer form and cites the evidence it used.
- **The orchestrator decides** (plain Python, no LLM): it chooses which fields go to the agent, limits the tool
  calls, checks the answer against the evidence, and combines it with the statistical model for the final label.

## Parts

| Part | Who | Job |
|---|---|---|
| Orchestrator | Python | choose hard fields, run the loop, enforce limits and no leakage, check, combine, report |
| Evidence collector | Qwen | call tools, then fill the answer form with citations |
| Tools | Python over the KG | return small JSON facts; each result gets an id (e1, e2, ...) |
| Decision | Orchestrator | log P(model) + w log P(Qwen), w tuned on calibration fields, plus the checks below |

## Tools

| Tool | Returns |
|---|---|
| `history(field, years)` | crop, irrigation, land use per year; years in a row unchanged |
| `satellite(field)` | AlphaEarth change since last year: level and percentile |
| `water(field)` | rights, priority year, source kinds, flow, canal delivery area |
| `neighbours(field, link)` | for one link type: picked fields' labels now, how many changed and to what |
| `transitions(crop, county)` | how often fields with this crop changed, and to what, **between the two previous years** (all fields, no leakage), plus among this year's picked fields |
| `similar_picked(field)` | picked fields with the same recent history: what they are now |
| `hazards(county)` | drought, crop damage, flood, fire last year and this year (from `final/kwg_hazards.py`) |
| `model(field)` | the statistical model's top 3 and its change probability |

`transitions` and `hazards` are new evidence that the one-shot prompt doesn't have. `transitions` gives real
rotation rates from the graph's history, so Qwen doesn't have to rely on its own general knowledge. `hazards`
can explain fallowing (drought) and the KWG link becomes useful.

## Loop for one field

1. The orchestrator sends the card: field id, last year's label, the options, and the tool list.
2. Qwen replies with one action, in a JSON form the server enforces:
   `{"action": "call", "tool": "...", "args": {...}}` or `{"action": "answer", ...}`.
3. The orchestrator runs the tool (only the picked labels of this year are visible) and returns the result with
   its id.
4. Repeat, at most 6 calls. Then Qwen must answer.
5. The answer form is the current one plus `evidence`: the ids each step relies on, e.g.
   `"satellite_signal": "change", "satellite_evidence": ["e2"]`.

This uses the same JSON-schema enforcement that already works on Rivanna, so it needs no tool-call parser.

## Orchestrator checks (deciding, not trusting)

- **Grounded:** every cited id must be a tool Qwen called; a step with no evidence counts as "unclear".
- **Faithful:** the stated value must match the tool result (e.g. `satellite_signal: change` needs a high
  percentile in the cited result). If it doesn't, the answer's weight is cut.
- **Escalate:** if Qwen and the model disagree and both are confident, run a second pass with 3 more calls.
- **Combine:** the final probability is log P(model) + w log P(Qwen), with w chosen on held-out picked fields,
  as now.

## What we report

- The same tables: full macro-F1, accuracy, changed fields, hard fields.
- Compared: model alone; one-shot Qwen (current); agent; agent without `transitions`; agent without `hazards`.
- Agent behaviour: calls per field, which tools come before a correct change, share of grounded and faithful
  answers, tokens and time per field.

## Risks

- **Slow:** around 5 turns per field. 2,000 fields × 5 turns, with 16 parallel requests and prefix caching, is
  hours, not minutes. We could start with 500 fields.
- **Still copying:** if Qwen keeps answering last year's label, the tools won't help. The one-shot run that is
  going now tells us this first.
- **Leakage:** tools must never show this year's label of an unpicked field. The orchestrator enforces this, and a
  test checks it.

## Steps

1. Tools as functions over the existing `Facts` data, plus `transitions` and `hazards`.
2. The loop with the action form, and the cache per conversation.
3. Orchestrator checks and combination; save every conversation.
4. Report and analysis; test on the pilot with the rule backend and the stub; then Rivanna.

New file `lastyear/agent_step.py`, reusing `qwen_step.py` and `lastyear_test.py`.
