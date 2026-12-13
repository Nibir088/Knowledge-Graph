"""python label_selection/random_pick.py --graph GRAPH --out FOLDER   (other options: see experiment.py)

Random pick: k fields of the HUC8 drawn at random (seed 0 .. seeds-1). Writes random.md / random.csv.
"""
import numpy as np

from experiment import run


def pick(ctx, k, seed):
    return np.random.default_rng(seed).choice(len(ctx["X"]), k, replace=False)


if __name__ == "__main__":
    run("random", "Random pick", "Fields picked at random;", pick)
