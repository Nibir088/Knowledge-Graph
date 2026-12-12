"""python -m kgagent STEP --pred KGCLASSIFY_FOLDER --work FOLDER

Improving AlphaEarth predictions with the network, inside the TRAINING data (inference on new data comes later).

steps
  oof        out-of-fold AlphaEarth predictions for every training field-year (oof.py)
  baselines  what the network statistics can add: neighbour vote, selector, one model per block (baselines.py)
  agent      queries evidence blocks one at a time, then decides; learned by fitted Q-iteration (agent.py)
  test       the agent trained on all training data, scored on the TEST split (test.py)
  map        satellite map of one region and year: each field green (correct) / red (error), hover for details
             (errormap.py), e.g. map --source oof --year 2023 --huc8 16020204 (crop, irrigation, fallow)
  netfeat    network features per field-year from the graph only, no labels (netfeat.py) -> <work>/netfeat.parquet
  network    how much the network knows: network only, AlphaEarth + network, per group; training (out of fold)
             and test (network.py)
  label      which test fields should a person label so the graph fixes the most predictions? simulation with
             budgets (--budgets) and pick strategies (label.py)
  rank       active learning for fallow + irrigation: a ranker learned by simulation on the training regions orders
             every test field by how much its label would help the others; top k labelled, gain measured (rank.py)
  diagnose   does the graph carry the labels, and where / why does AlphaEarth fail? fallow + irrigation, test and
             training (out of fold), no model (diagnose.py)
  netcheck   is the network correct? water links (place of use, water right, diversion point, delivery) per label,
             no model (netcheck.py)

example
  python -m kgagent oof baselines --pred graph_UT_state/splits/huc8/aef_mlp --work graph_UT_state/splits/huc8/agent
"""
import argparse
import time


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kgagent", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["oof", "baselines", "agent", "test", "map", "netcheck", "netfeat", "network", "label", "rank", "diagnose"])
    ap.add_argument("--pred", help="kgclassify output folder (oof step)")
    ap.add_argument("--work", required=True, help="output folder")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embeddings", help="table with aef_00..aef_63 per id, as for kgclassify")
    ap.add_argument("--model", choices=["mlp", "lr"], default="mlp", help="baselines: correction model (default mlp)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.01, 0.05],
                    help="agent: cost per query (one policy per value)")
    ap.add_argument("--partners", choices=["true", "pred", "prob"], default="true",
                    help="partners' labels: true = true labels of other training fields; pred = as at test: own-fold "
                         "partners give their predicted class, other folds their true label (outputs *_pred); "
                         "prob = every partner gives only its predicted probabilities, no label (outputs *_prob)")
    ap.add_argument("--rounds", type=int, default=3, help="test: rounds with test partners' predictions")
    ap.add_argument("--task", nargs="+", default=["crop", "irrigation", "fallow"],
                    help="map: tasks to show (default: crop irrigation fallow)")
    ap.add_argument("--source", choices=["oof", "test"], default="oof", help="map: training out-of-fold or test")
    ap.add_argument("--year", type=int, help="map: year")
    ap.add_argument("--huc8", help="map: region = HUC8 code")
    ap.add_argument("--county", help="map: region = county name")
    ap.add_argument("--basin", help="map: region = basin name")
    ap.add_argument("--budgets", type=float, nargs="+",
                    help="label / rank: shares of test field-years to label (default label 0.01 0.02 0.05 0.1 0.2; "
                         "rank 0.01 0.02 0.05)")
    ap.add_argument("--iters", type=int, default=2, help="rank: ranker rounds (1: random simulated labels; 2: + the "
                                                         "ranker's own picks)")
    ap.add_argument("--groups", nargs="*", default=["supply_year", "climate", "season"],
                    help="rank: netfeat groups used as inputs (default supply_year climate season)")
    ap.add_argument("--strategies", nargs="+", help="label: pick strategies (default: all, see label.py)")
    ap.add_argument("--evidence", nargs="+", choices=["plain", "matched"], default=["plain", "matched"],
                    help="label: what D reads from labelled partners (default both, to compare)")
    ap.add_argument("--facts", action="store_true",
                    help="label: D also reads the field's water-right and catchment facts (default: labels only)")
    ap.add_argument("--device", help="cuda | cpu (default: cuda when available)")
    a = ap.parse_args(argv)
    for s in a.steps:
        t = time.time()
        if s == "oof":
            if not a.pred:
                ap.error("oof needs --pred")
            from .oof import run_oof
            run_oof(a.pred, a.work, a.folds, a.seed, a.embeddings, a.device)
        elif s == "baselines":
            from .baselines import run_baselines
            run_baselines(a.work, a.model, a.device, a.partners)
        elif s == "agent":
            from .agent import run_agent
            run_agent(a.work, a.lambdas, a.device, a.partners)
        elif s == "test":
            from .test import run_test
            run_test(a.work, a.lambdas, a.rounds, a.device, a.partners)
        elif s == "netfeat":
            import json as _j
            from pathlib import Path as _P
            from .netfeat import build_netfeat
            build_netfeat(_j.loads((_P(a.work) / "settings.json").read_text())["graph"], a.work)
        elif s == "network":
            from .network import run_network
            run_network(a.work, a.model, a.device)
        elif s == "label":
            from .label import run_label
            run_label(a.work, a.budgets or [0.01, 0.02, 0.05, 0.1, 0.2], a.strategies, a.rounds, a.device, a.evidence, a.facts)
        elif s == "rank":
            from .rank import run_rank
            run_rank(a.work, a.budgets or [0.01, 0.02, 0.05], a.iters, a.groups, a.device)
        elif s == "diagnose":
            from .diagnose import run_diagnose
            run_diagnose(a.work)
        elif s == "netcheck":
            from .netcheck import run_netcheck
            run_netcheck(a.work)
        elif s == "map":
            from .errormap import run_map
            if a.year is None:
                ap.error("map needs --year")
            run_map(a.work, a.task, a.source, a.year, a.huc8, a.county, a.basin)
        print(f"=== {s} done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
