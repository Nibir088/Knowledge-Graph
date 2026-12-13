"""python label_selection/degree_pick.py --graph GRAPH --out FOLDER   (other options: see experiment.py)

KG degree pick (no labels, no AlphaEarth)
  Degree of a field = how many other fields of the same HUC8 it is linked to in the knowledge graph,
  by any of: touching, same place of use, same water right, same source, same delivery area (see kg.py).
  Each linked field is counted once. The k fields with the highest degree are picked
  (ties broken at random by the seed; otherwise the pick is the same for every seed).
  Writes degree.md / degree.csv.
"""
import numpy as np

from experiment import run
from kg import linked_fields


def prepare(graph, fields):
    d = linked_fields(graph, fields)
    print(f"[degree] fields with no link: {np.mean(d == 0):.0%}; median degree {int(np.median(d))}, max {d.max()}")
    return d


def pick(ctx, k, seed):
    d = ctx["extra"]
    order = np.lexsort((np.random.default_rng(seed).random(len(d)), -d))   # highest degree first
    return order[:k]


if __name__ == "__main__":
    run("degree", "KG degree pick", "The k fields linked to the most other fields in the knowledge graph;",
        pick, prepare=prepare)
