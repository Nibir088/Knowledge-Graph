"""python -m kgagent STEP --pred KGCLASSIFY_FOLDER --work FOLDER

Improving AlphaEarth predictions with the network, inside the TRAINING data (inference on new data comes later).

steps
  oof        out-of-fold AlphaEarth predictions for every training field-year (oof.py)
  baselines  what the network statistics can add: neighbour vote, selector, one model per block (baselines.py)
  agent      queries evidence blocks one at a time, then decides; learned by fitted Q-iteration (agent.py)
  test       the agent trained on all training data, scored on the TEST split (test.py)

example
  python -m kgagent oof baselines --pred graph_UT_state/splits/huc8/aef_mlp --work graph_UT_state/splits/huc8/agent
"""
import argparse
import time


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kgagent", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["oof", "baselines", "agent", "test"])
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
        print(f"=== {s} done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
