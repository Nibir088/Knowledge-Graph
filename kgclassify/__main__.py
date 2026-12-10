"""python -m kgclassify --split SPLIT_FOLDER --out FOLDER [--tasks crop irrigation fallow] [--model mlp|linear]

AlphaEarth-only classification on a kgsplit split (see classify.py for every rule).

example
  python -m kgclassify --split graph_UT_state/splits/huc8 --out graph_UT_state/splits/huc8/aef_mlp
"""
import argparse
import time

from .classify import TASKS, run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kgclassify", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="kgsplit output folder (split.parquet, settings.json)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    ap.add_argument("--model", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--embeddings", help="optional table with aef_00..aef_63 per id (e.g. an agkg embeddings.parquet), "
                                         "instead of reading the pixels")
    ap.add_argument("--epochs", type=int, default=100, help="maximum epochs (early stopping on validation loss)")
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                    help="balanced = loss weight inversely proportional to the train class counts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", help="cuda | cpu (default: cuda when available)")
    ap.add_argument("--batch", type=int, default=4096, help="batch size (larger = faster on a GPU)")
    a = ap.parse_args(argv)
    t = time.time()
    run(a.split, a.out, a.tasks, a.model, a.embeddings, a.epochs, a.class_weight, a.seed, a.device, a.batch)
    print(f"=== done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
