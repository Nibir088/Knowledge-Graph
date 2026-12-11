"""python -m kgcorrect --pred KGCLASSIFY_FOLDER [--out FOLDER] [--tasks crop irrigation fallow]

Checks whether spatial / network context improves the AlphaEarth predictions (see correct.py, context.py).

example
  python -m kgcorrect --pred graph_UT_state/splits/huc8/aef_mlp
"""
import argparse
import time

from .correct import run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kgcorrect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="kgclassify output folder (pred_<task>.parquet, settings.json)")
    ap.add_argument("--out", help="output folder (default <pred>/correct)")
    ap.add_argument("--tasks", nargs="+", choices=["crop", "irrigation", "fallow"])
    ap.add_argument("--device", help="cuda | cpu (default: cuda when available)")
    a = ap.parse_args(argv)
    t = time.time()
    run(a.pred, a.out, a.tasks, a.device)
    print(f"=== done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
