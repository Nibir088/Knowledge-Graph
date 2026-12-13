"""python label_selection/stratified_pick.py --graph GRAPH --out FOLDER   (other options: see experiment.py)

Crop-stratified random pick (no labels, no graph)
  Each crop (CropGroup, same year) gets its share of the k picks: k x (crop's fields / HUC8's fields),
  rounded down, and the picks left over go to the crops with the largest rounded-off parts
  (ties broken at random by the seed). Inside each crop the fields are drawn at random.
  Writes stratified.md / stratified.csv.
"""
import numpy as np

from experiment import run


def pick(ctx, k, seed):
    rng = np.random.default_rng(seed)
    crop = ctx["fields"].CropGroup.fillna("none").to_numpy()
    names, counts = np.unique(crop, return_counts=True)
    share = k * counts / counts.sum()
    take = np.floor(share).astype(int)
    left = k - take.sum()
    order = np.lexsort((rng.random(len(names)), -(share - take)))   # largest rounded-off part first
    take[order[:left]] += 1
    out = [rng.choice(np.flatnonzero(crop == c), t, replace=False) for c, t in zip(names, take) if t > 0]
    return np.concatenate(out)


if __name__ == "__main__":
    run("stratified", "Crop-stratified random pick",
        "Each crop gets its share of the picks, drawn at random inside the crop;", pick)
