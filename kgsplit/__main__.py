"""python -m kgsplit --graph G --by UNIT --frac TRAIN VAL TEST --out FOLDER

  --by    huc2 huc4 huc6 huc8 huc10 huc12 | basin subarea county | field | field_year
  --frac  share of field-years for train, validation, test (adds up to 1)

examples
  python -m kgsplit --graph graph_UT_state --by huc8  --frac 0.7 0.15 0.15 --out graph_UT_state/splits/huc8
  python -m kgsplit --graph graph_UT_state --by basin --frac 0.7 0.15 0.15 --out graph_UT_state/splits/basin
  python -m kgsplit --graph graph_UT_state --by field --frac 0.8 0.1 0.1   --out graph_UT_state/splits/field
"""
import argparse
import time

from .split import UNITS, make_split


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kgsplit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True, help="knowledge-graph folder (nodes/, edges/)")
    ap.add_argument("--by", required=True, choices=UNITS, help="unit kept whole in one split")
    ap.add_argument("--frac", required=True, type=float, nargs=3, metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--seed", type=int, default=0, help="random order of the units (default 0)")
    ap.add_argument("--years", type=int, nargs="+", help="survey years to use (default: all)")
    ap.add_argument("--landuse", default="Agricultural", help="WRLU Landuse value to keep, or 'all' (default Agricultural)")
    ap.add_argument("--link-iou", type=float, default=0.0,
                    help="by field: previous_year edges with at least this IoU join field-years into one field "
                         "(default 0 = every previous_year edge)")
    a = ap.parse_args(argv)
    t = time.time()
    make_split(a.graph, a.out, a.by, a.frac, a.seed, a.years, a.landuse, a.link_iou)
    print(f"=== done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
