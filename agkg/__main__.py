"""Command line:  python -m agkg <step> [<step> ...] --graph <graph folder> [options]

steps   prepare coverage checks base update agent predict evaluate baselines faithfulness backtest
        scenario explain llm-plan llm-propose     |  all = prepare .. backtest (no LLM steps)
"""
from __future__ import annotations

import argparse
import json
import time

from . import pipeline as P

CORE = ["prepare", "coverage", "checks", "base", "update", "agent", "predict", "baselines", "evaluate",
        "faithfulness", "backtest"]
STEPS = CORE + ["diagnose", "spatial", "scenario", "explain", "llm-plan", "llm-propose"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m agkg", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=STEPS + ["all"])
    ap.add_argument("--graph", required=True, help="knowledge-graph folder (nodes/, edges/, features/)")
    ap.add_argument("--work", help="output folder (default <graph>/agkg)")
    ap.add_argument("--tasks", nargs="+", choices=["crop", "fallow", "irrigation"], help="default: all three")
    ap.add_argument("--test-huc8", nargs="+", help="held-out HUC8s (default: a stable 20%% by hash)")
    ap.add_argument("--val-huc8", nargs="+", help="validation HUC8s (default: a stable 20%% by hash)")
    ap.add_argument("--observed", type=float, metavar="FRAC",
                    help="network with missing labels: this share of field-years has observed labels that the "
                         "neighbour checks read; evaluation uses the rest (default: inductive, no labels read)")
    ap.add_argument("--temporal", choices=["on", "off"],
                    help="off = no temporal information: split by HUC8 only (all years in each region) and no "
                         "check, edge or baseline that reads another year of a field. Use its own --work folder")
    ap.add_argument("--gate", choices=["uncertain", "all"],
                    help="fields the agent acts on: base p0 uncertain (default, as planned) or all")
    ap.add_argument("--embedding", choices=["both", "aef", "tessera"], default="both", help="base model input (ablation)")
    ap.add_argument("--budget", type=int, default=6, help="max checks per field")
    ap.add_argument("--rl-iters", type=int, default=40, help="PPO iterations (0 = imitation only)")
    ap.add_argument("--max-episodes", type=int, default=50000, help="training episodes per task for the agent")
    ap.add_argument("--no-ablations", action="store_true", help="predict: skip the ablation runs")
    ap.add_argument("--baselines", nargs="+", default=["last_year", "flat", "cs", "rgcn"])
    ap.add_argument("--spec", help="scenario: JSON spec (see agkg/scenario/scenarios.py) or a file with one")
    ap.add_argument("--text", help="scenario: plain-language scenario, translated by the LLM")
    ap.add_argument("--name", help="scenario: output name")
    ap.add_argument("--no-llm", action="store_true", help="explain: template text only (no API calls)")
    ap.add_argument("--n", type=int, default=200, help="llm-plan: fields per task; explain: fields per task")
    a = ap.parse_args(argv)

    w = P.Work(a.graph, a.work)
    if a.tasks:
        w.set(tasks=a.tasks)
    if a.gate:
        w.set(gate=a.gate)
    if a.temporal:
        w.set(temporal=a.temporal == "on")
    if a.observed is not None:
        w.set(observed_frac=a.observed or None)
    steps = CORE if "all" in a.steps else a.steps
    for step in steps:
        t0 = time.time()
        P.log(f"=== {step} ({w.dir})")
        if step == "prepare":
            P.step_prepare(w, a.test_huc8, a.val_huc8)
        elif step == "coverage":
            P.step_coverage(w)
        elif step == "checks":
            P.step_checks(w)
        elif step == "base":
            P.step_base(w, a.embedding)
        elif step == "update":
            P.step_update(w)
        elif step == "agent":
            P.step_agent(w, a.budget, rl_iters=a.rl_iters, max_episodes=a.max_episodes)
        elif step == "predict":
            P.step_predict(w, ablations=not a.no_ablations)
        elif step == "baselines":
            from .eval.baselines import run_baselines
            run_baselines(w, a.baselines, log=P.log)
        elif step == "evaluate":
            P.step_evaluate(w)
        elif step == "diagnose":
            P.step_diagnose(w)
        elif step == "spatial":
            from .eval.spatial import run_spatial
            run_spatial(w, log=P.log)
        elif step == "faithfulness":
            from .eval.faithfulness import run_faithfulness
            run_faithfulness(w, log=P.log)
        elif step == "backtest":
            from .eval.backtest import run_backtest
            run_backtest(w, log=P.log)
        elif step == "scenario":
            from .scenario.propagate import run_scenario
            if a.text:
                from .llm.components import translate_scenario
                spec = translate_scenario(w, a.text)
                P.log(f"[scenario] spec: {json.dumps(spec)}")
            elif a.spec:
                spec = json.loads(open(a.spec).read() if a.spec.endswith(".json") else a.spec)
            else:
                raise SystemExit("scenario needs --spec or --text")
            run_scenario(w, spec, a.name, log=P.log)
        elif step == "explain":
            from .llm.components import explain
            explain(w, n=min(a.n, 50), use_llm=not a.no_llm, log=P.log)
        elif step == "llm-plan":
            from .llm.components import run_planner
            run_planner(w, a.n, log=P.log)
        elif step == "llm-propose":
            from .llm.components import propose_checks
            propose_checks(w, log=P.log)
        P.log(f"=== {step} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
