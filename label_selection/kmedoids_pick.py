"""python label_selection/kmedoids_pick.py --graph GRAPH --out FOLDER   (other options: see experiment.py)

AlphaEarth k-medoids pick (no labels, no graph)
  Similarity = the classifier's own inputs: standardised AlphaEarth + one-hot CropGroup.
  1. k-means with k clusters on those inputs (k-means++ start from the seed, then at most 50 rounds;
     a cluster that becomes empty keeps its old centre).
  2. From each cluster centre, take the nearest field not already taken (Euclidean distance).
  The k fields are the most central field of each cluster: they spread over the feature space.
  This is the selection step of FeatProp (k-means, then the node nearest each centre), without propagation.
  Runs on the GPU when there is one. Writes kmedoids.md / kmedoids.csv.
"""
import numpy as np
import torch

from experiment import run

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 4096                                     # centres per block when computing distances


def nearest(X, C):
    """For each row of X: index of the nearest row of C and the squared distance to it."""
    best_d = torch.full((len(X),), float("inf"), device=X.device)
    best_i = torch.zeros(len(X), dtype=torch.long, device=X.device)
    for s in range(0, len(C), CHUNK):
        d, i = torch.cdist(X, C[s:s + CHUNK]).min(1)
        better = d < best_d
        best_d[better], best_i[better] = d[better], i[better] + s
    return best_i, best_d ** 2


def kmeans(X, k, seed, rounds=50):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(X)
    # k-means++ start: each new centre drawn with probability proportional to its squared distance
    C = [X[torch.randint(n, (1,), generator=g).item()]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        j = torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=g).item()
        C.append(X[j])
        d2 = torch.minimum(d2, ((X - X[j]) ** 2).sum(1))
    C = torch.stack(C)
    for _ in range(rounds):
        a, _ = nearest(X, C)
        S = torch.zeros_like(C).index_add_(0, a, X)
        cnt = torch.bincount(a, minlength=k).float()
        new = torch.where(cnt[:, None] > 0, S / cnt.clamp(min=1)[:, None], C)
        if torch.allclose(new, C):
            break
        C = new
    return C


def pick(ctx, k, seed):
    Xt = torch.tensor(ctx["X"], device=DEV)
    C = kmeans(Xt, k, seed)
    taken, out = torch.zeros(len(Xt), dtype=torch.bool, device=DEV), []
    for s in range(0, k, CHUNK):
        D = torch.cdist(C[s:s + CHUNK], Xt)       # centres x fields
        order = D.argsort(1)[:, :50]             # 50 nearest fields of each centre
        for row in range(len(D)):
            free = order[row][~taken[order[row]]]
            j = free[0].item() if len(free) else int(torch.where(~taken, D[row], float("inf")).argmin())
            taken[j] = True
            out.append(j)
    return np.array(out)


if __name__ == "__main__":
    run("kmedoids", "AlphaEarth k-medoids pick",
        "Fields picked by k-means on AlphaEarth + crop, then the field nearest each centre;", pick)
