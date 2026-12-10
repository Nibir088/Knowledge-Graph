"""The four LLM components of the plan.

planner     baseline acquisition policy: the LLM sees each field's state (task, current probabilities, the checks
            asked so far with their answers, costs, budget) and picks the next check or STOP. Run on a sample of
            uncertain test fields; compared with greedy / PPO on the same fields (results/llm_planner.md)
propose     check proposals: the LLM reads the graph schema and the current check library and proposes new checks
            as Cypher queries for the Neo4j export, with a hypothesis and a cost tier. Written for review, never
            executed (results/proposed_checks.md / .json)
scenario    natural language -> scenario spec (scenario/scenarios.py), then run it
explain     short explanation per field from the exact additive attributions (facts only); a template version
            runs without the API (results/explanations.md)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from ..checks.registry import REGISTRY
from ..config import COST, TASKS
from ..models.features import answer_text
from ..pipeline import MAIN, md_table
from .client import ask_json, obj

SYSTEM = ("You help predict field-level land use on irrigated farmland in Utah from a hydrology knowledge graph "
          "(fields, catchments, HUC basins, water rights and their diversion points, canals, snow, reservoirs, "
          "stream gauges). Answer only from the facts given. Be concise.")


# ------------------------------------------------------------------------------------------------ planner
class LLMPlanner:
    name = "llm_planner"

    def __init__(self, w, s, task, probs, budget=6, batch=20, log=print):
        self.w, self.s, self.t, self.probs, self.budget, self.batch, self.log = w, s, task, probs, budget, batch, log

    def _answers(self, names, rows):
        tm = self.s.tms[self.t]
        return {n: answer_text(n, self.t, tm.enc, self.s.checks, rows, self.s.ctx, self.probs) for n in names}

    def masks(self, env):
        names, cls = env.names, TASKS[self.t].classes
        ans = self._answers(names, env.rows)
        m = torch.zeros(env.N, env.K)
        catalogue = "\n".join(f"- {n} (cost {COST[REGISTRY[n].tier]:g}): {REGISTRY[n].doc}" for n in names)
        schema = obj({"actions": {"type": "array", "items": obj({"field": {"type": "integer"},
                                                                "action": {"type": "string", "enum": names + ["STOP"]}})}})
        alive = np.ones(env.N, bool)
        for step in range(self.budget + 1):
            idx = np.flatnonzero(alive)
            if len(idx) == 0:
                break
            p = torch.softmax(env.logits(m), -1).numpy()
            for b in range(0, len(idx), self.batch):
                part = idx[b:b + self.batch]
                lines = []
                for i in part:
                    asked = [f"{names[k]} = {ans[names[k]][i]}" for k in range(env.K) if m[i, k] > 0]
                    lines.append(f"field {int(i)}: current p = {', '.join(f'{c} {q:.2f}' for c, q in zip(cls, p[i]))}; "
                                 f"asked: {'; '.join(asked) or 'nothing yet'}")
                prompt = (f"Task: predict {self.t} ({', '.join(cls)}) for each field. Each check costs its cost; the "
                          f"goal is the most accurate final prediction for the least cost (penalty {env.lam:g} per cost "
                          f"unit; at most {self.budget} checks). Pick the next check for each field, or STOP when more "
                          f"checks are unlikely to change the prediction.\n\nChecks:\n{catalogue}\n\nFields:\n"
                          + "\n".join(lines) + "\n\nReturn one action per field (never a check already asked).")
                out = ask_json(SYSTEM, prompt, schema, effort="low")
                got = {a["field"]: a["action"] for a in out["actions"]}
                for i in part:
                    a = got.get(int(i), "STOP")
                    if a == "STOP" or m[i].sum() >= self.budget or m[i, names.index(a)] > 0:
                        alive[i] = False
                    else:
                        m[i, names.index(a)] = 1
            self.log(f"  llm planner step {step}: {alive.sum()} fields still asking")
        return m


def run_planner(w, n=200, split="test_time", log=print):
    from ..agent.env import uncertain
    from ..pipeline import load_policies
    s = w.system()
    pred = w.predictions(MAIN if w.p(f"predictions/{MAIN}.npz").exists() else "greedy")
    probs = {t: pred[f"probs_{t}"] for t in w.tasks}
    rng = np.random.default_rng(0)
    f = w.fields
    lines = ["# LLM planner vs learned policies (same fields, single round, no outer loop)", ""]
    rows_out = []
    for t in w.tasks:
        y = f[f"label_{t}"].values
        cand = np.flatnonzero(uncertain(w.base(t)) & (y >= 0) & (f["split"].values == split))
        if len(cand) == 0:
            continue
        rows = np.sort(rng.choice(cand, min(n, len(cand)), replace=False))
        pols = load_policies(w, t)
        lam = w.policies(t).get("lam", 0.0)
        env = s.episodes(t, probs, rows, lam, observed=w.observed)
        for name, pol in [("base", pols["base"]), ("llm_planner", LLMPlanner(w, s, t, probs, log=log))] + \
                         [(k, pols[k]) for k in ("greedy", "ppo", "all_checks") if k in pols]:
            m = pol.masks(env)
            with torch.no_grad():
                acc = float((env.logits(m).argmax(1) == env.y).float().mean())
                obj_ = float(env.objective(m).mean())
            rows_out.append({"task": t, "method": name, "fields": len(rows), "accuracy": acc, "objective": obj_,
                             "checks_per_field": float(m.sum(1).mean()), "cost_per_field": float((m * env.cost).sum(1).mean())})
    lines.append(md_table(pd.DataFrame(rows_out)) if rows_out else "(no fields)")
    w.p("results/llm_planner.md").write_text("\n".join(lines) + "\n")
    log(f"[llm] {w.p('results/llm_planner.md')}")


# ------------------------------------------------------------------------------------------------ check proposals
def graph_schema(w) -> str:
    import pyarrow.parquet as pq
    from importlib import import_module
    try:
        label = import_module("scripts.export_neo4j").label
    except Exception:
        label = lambda s: "".join(x.capitalize() for x in s.split("_"))
    lines = ["Node labels (properties):"]
    for p in sorted((w.kg.path / "nodes").glob("*.parquet")):
        cols = [c for c in pq.read_schema(p).names if c not in ("geometry",)]
        lines.append(f"- {label(p.stem)}: {', '.join(cols[:40])}{' ...' if len(cols) > 40 else ''}")
    lines.append("Relationships (type: start label -> end label; properties):")
    for p in sorted((w.kg.path / "edges").glob("*.parquet")):
        t = pq.read_table(p, columns=["src_type", "dst_type"]).to_pandas().drop_duplicates()
        props = [c for c in pq.read_schema(p).names if c not in ("src", "dst", "src_type", "dst_type")]
        pairs = ", ".join(f"{label(a)}->{label(b)}" for a, b in t.itertuples(index=False))
        lines.append(f"- {p.stem.upper()}: {pairs}; {', '.join(props)}")
    lines.append("Yearly values are not in the graph: per-year supply indices live in a separate node_year table "
                 "(node id, year, attribute, value): " + ", ".join(sorted(pd.read_parquet(w.p("node_year.parquet"),
                                                                                        columns=["attribute"])["attribute"].unique())))
    return "\n".join(lines)


def propose_checks(w, n=10, log=print):
    lib = "\n".join(f"- {c.name} [{', '.join(c.tasks)}; tier {c.tier}]: {c.doc} (path: {c.path})" for c in REGISTRY.values())
    perf = w.p("results/faithfulness.md").read_text()[:6000] if w.p("results/faithfulness.md").exists() else ""
    schema = obj({"checks": {"type": "array", "items": obj({
        "name": {"type": "string"}, "task": {"type": "string", "enum": list(TASKS)},
        "hypothesis": {"type": "string"}, "cypher": {"type": "string"},
        "returns": {"type": "string", "enum": ["number", "category"]},
        "cost_tier": {"type": "integer", "enum": [1, 2, 3]}})}})
    prompt = (f"Graph schema (Neo4j export):\n{graph_schema(w)}\n\nExisting checks:\n{lib}\n\n"
              + (f"How the existing checks are used (attributions):\n{perf}\n\n" if perf else "") +
              f"Propose {n} new checks that are not in the library and could change a field's predicted label. Each "
              "check is one Cypher query with parameter $field (a Field id, e.g. 'field:2023:1234') returning one "
              "value named `value`. Use only labels, relationship types and properties from the schema. Cost tier: "
              "1 property lookup, 2 one or two hops, 3 longer traversals or aggregations over many nodes.")
    out = ask_json(SYSTEM, prompt, schema, effort="high")
    w.p("results/proposed_checks.json").write_text(json.dumps(out, indent=1))
    lines = ["# Proposed checks (review before adding to checks/library.py; not executed)", ""]
    for c in out["checks"]:
        lines += [f"## {c['name']} ({c['task']}, tier {c['cost_tier']}, returns {c['returns']})", "", c["hypothesis"], "",
                  "```cypher", c["cypher"], "```", ""]
    w.p("results/proposed_checks.md").write_text("\n".join(lines))
    log(f"[llm] {w.p('results/proposed_checks.md')}")
    return out


# ------------------------------------------------------------------------------------------------ scenarios
def translate_scenario(w, text: str) -> dict:
    from ..scenario import scenarios as S
    lk = S.lookups(w.kg)
    huc8 = sorted(w.fields["huc8"].dropna().unique())
    years = sorted(int(y) for y in w.fields["year"].unique())
    part = {"kind": {"type": "string", "enum": [k for k in S.KINDS if k != "combo"]},
            "target_year": {"type": "integer", "enum": years},
            "source_year": {"type": ["integer", "null"]}, "value": {"type": ["number", "null"]},
            "percentile": {"type": ["number", "null"]}, "scale": {"type": ["number", "null"]},
            "storage_pct": {"type": ["number", "null"]},
            "reservoirs": {"type": ["array", "null"], "items": {"type": "string"}},
            "huc8": {"type": ["array", "null"], "items": {"type": "string", "enum": huc8}},
            "attributes": {"type": ["array", "null"], "items": {"type": "string", "enum": list(S.ATTRS)}}}
    schema = obj({"parts": {"type": "array", "items": obj(part)}})
    prompt = (f"Turn this water-supply scenario into a spec.\n\nScenario: {text}\n\n{S.__doc__}\n"
              f"Years: {years}. HUC8 basins: {', '.join(huc8)}. Reservoirs: "
              f"{', '.join(sorted(set(lk['reservoir_name'].values())))}.\nUse null for fields a part does not use. "
              "Use several parts only when the scenario combines several changes.")
    out = ask_json(SYSTEM, prompt, schema, effort="medium")
    parts = [{k: v for k, v in p.items() if v is not None} for p in out["parts"]]
    spec = parts[0] if len(parts) == 1 else {"kind": "combo", "target_year": parts[0]["target_year"], "parts": parts}
    return S.validate(spec)


# ------------------------------------------------------------------------------------------------ explanations
def fact_sheet(w, s, t, row, probs, masks, attr) -> dict:
    tm = s.tms[t]
    cls = TASKS[t].classes
    p0 = torch.softmax(torch.tensor(tm.base[row]), -1).numpy()
    p = probs[t][row]
    c = int(p.argmax())
    facts = []
    for k, n in enumerate(tm.names):
        if masks[t][row, k]:
            a = answer_text(n, t, tm.enc, s.checks, np.array([row]), s.ctx, probs)[0]
            facts.append({"check": n, "meaning": REGISTRY[n].doc, "answer": a,
                          "push_toward_prediction": float(attr[t][row, k, c] - np.mean(attr[t][row, k]))})
    f = w.fields.iloc[row]
    return {"field": f["id"], "year": int(f["year"]), "huc8": f["huc8"], "acres": float(f["Acres"]), "task": t,
            "prediction": cls[c], "p": float(p[c]), "image_model_prediction": cls[int(p0.argmax())],
            "image_model_p": float(p0.max()), "checks": sorted(facts, key=lambda x: -abs(x["push_toward_prediction"]))}


def template(fs: dict) -> str:
    s = (f"{fs['field']} ({fs['acres']:.1f} ac): {fs['task']} = {fs['prediction']} (p {fs['p']:.2f}); the imagery model "
         f"alone said {fs['image_model_prediction']} (p {fs['image_model_p']:.2f}).")
    if fs["checks"]:
        s += " " + "; ".join(f"{x['check']} = {x['answer']} ({'+' if x['push_toward_prediction'] >= 0 else ''}"
                             f"{x['push_toward_prediction']:.2f} logit)" for x in fs["checks"][:4]) + "."
    return s


def explain(w, n=20, use_llm=True, split="test_time", log=print):
    method = MAIN if w.p(f"predictions/{MAIN}.npz").exists() else "greedy"
    pred = w.predictions(method)
    s = w.system()
    probs = {t: pred[f"probs_{t}"] for t in w.tasks}
    masks = {t: pred[f"masks_{t}"] for t in w.tasks}
    attr = {t: pred[f"attr_{t}"].astype(np.float32) for t in w.tasks if f"attr_{t}" in pred}
    rng = np.random.default_rng(0)
    lines = [f"# Explanations ({method}; pushes are exact logit contributions toward the predicted class)", ""]
    schema = obj({"explanation": {"type": "string"}})
    if not (w.fields["split"].values == split).any():
        split = "test_space"      # no test_time rows when the run has no temporal information
    for t in attr:
        flipped = (masks[t].sum(1) > 0) & (w.fields["split"].values == split) & \
                  (probs[t].argmax(1) != w.base(t).argmax(1))
        cand = np.flatnonzero(flipped) if flipped.any() else np.flatnonzero(masks[t].sum(1) > 0)
        lines += [f"## {t}", ""]
        for row in rng.choice(cand, min(n, len(cand)), replace=False) if len(cand) else []:
            fs = fact_sheet(w, s, t, int(row), probs, masks, attr)
            text = template(fs)
            if use_llm:
                text = ask_json(SYSTEM, "Explain this prediction in two or three plain sentences for a water manager. "
                                "Use only these facts; mention the checks that pushed hardest.\n\n" + json.dumps(fs),
                                schema, effort="low")["explanation"]
            lines += [f"- {text}", ""]
    w.p("results/explanations.md").write_text("\n".join(lines) + "\n")
    log(f"[llm] {w.p('results/explanations.md')}")
