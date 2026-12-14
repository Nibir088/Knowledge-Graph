"""python label_selection/vopt_pick.py --graph GRAPH --out FOLDER [--mode pure|choose] [--rff 0] [--lam 1]
       [--cluster-options 0 0.25 0.5 1]   (other options: see experiment.py)

Uncertainty pick (V-optimal design): what each field adds to the classifier, without labels.
  Model F is a softmax model on x = (standardised AlphaEarth, one-hot crop, 1). For a linear model on x,
  how unsure its prediction for field i is depends only on where the labelled fields are, not on their labels:
    uncertainty(i | S) = x_i' A^-1 x_i,   A = lam I + sum_{j in S} x_j x_j'
  (large when no labelled field covers the direction of x_i). The global goal (utility) is the share of the
  average uncertainty over all fields of the HUC8 that the labels remove:
    G(S) = 1 - mean_i uncertainty(i | S) / mean_i uncertainty(i | no labels),   between 0 and 1.
  It does not depend on any clustering, so it can compare any two sets of the same size.
  Exact for a linear model; for softmax F it is an approximation (its true uncertainty also depends on labels).
  --rff D (D > 0): x is replaced by D random Fourier features of the inputs (Gaussian kernel, width = median
  distance between fields), so the uncertainty is that of a nonlinear (kernel / Gaussian-process) model: it is
  local, and it keeps falling as more labels come, instead of reaching about 0 once ~d labels cover every
  direction of the ~75 linear inputs. Output names get the suffix _rff.
Greedy: add the field that removes the most uncertainty, k times. Gain of field j (Sherman-Morrison):
    gain(j) = x_j' A^-1 C A^-1 x_j / (1 + x_j' A^-1 x_j),   C = sum over all fields of x x'
  Each step costs O(n d) (A^-1 x, the gains and the uncertainties are updated in place). Ties go to the lower row.
--mode pure (test 1, writes vopt.md / .csv)
  greedy from no labels. The pick is the same for every seed, and the 1% set is part of the 5% set.
--mode choose (test 2, writes vopt_choose.md / .csv and vopt_choose_y.md / .csv)
  for each option f in --cluster-options: y = max(1, round(f x k)) clusters (k-means on x, from the seed;
  same as kmedoids_pick.py), the field nearest each cluster centre is picked, then greedy fills the other
  k - y. f = 1 is all cluster centres (k-medoids-like); f = 0 is one cluster (almost pure greedy).
  The set with the largest G is kept. vopt_choose_y.md gives G for every option and how often each was kept.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from kmedoids_pick import DEV

LAM, OPTIONS, RFF = 1.0, [0.0, 0.25, 0.5, 1.0], 0
_PURE, CHOICES, _FEAT = {}, [], {}


def features(X):
    """The design inputs of one HUC8: (x, 1), or D random Fourier features (same for every call)."""
    key = id(X)
    if key not in _FEAT:
        if RFF:
            rng = np.random.default_rng(0)
            i, j = rng.integers(len(X), size=(2, 4000))
            width = np.median(np.linalg.norm(X[i] - X[j], axis=1))
            W = rng.normal(size=(X.shape[1], RFF)) / width
            b = rng.uniform(0, 2 * np.pi, RFF)
            F = np.sqrt(2.0 / RFF) * np.cos(X.astype(np.float64) @ W + b)
        else:
            F = np.hstack([X, np.ones((len(X), 1))])
        _FEAT[key] = (X, F)                                    # keep X so its id is not reused
    return _FEAT[key][1]


class Greedy:
    """Greedy V-optimal state for one HUC8: picks, A^-1 X, gains and uncertainties, updated per pick."""

    def __init__(self, X):
        f64 = dict(dtype=torch.float64, device=DEV)
        self.X = torch.tensor(features(X), **f64)
        n, d = self.X.shape
        self.C = self.X.T @ self.X
        self.Z = self.X / LAM                                      # rows: A^-1 x_i
        self.den = 1 + (self.X * self.Z).sum(1)                    # 1 + uncertainty(i)
        self.num = ((self.Z @ self.C) * self.Z).sum(1)             # x_i' A^-1 C A^-1 x_i
        self.u0 = (self.den - 1).mean().item()
        self.free = torch.ones(n, dtype=torch.bool, device=DEV)
        self.picked = []

    def add(self, j):
        u = self.Z[j].clone()                                      # A^-1 x_j
        c = self.den[j].clone()
        w = self.X @ u                                             # x_i' A^-1 x_j
        q = self.Z @ (self.C @ u)
        s = u @ self.C @ u
        a = w / c
        self.num += -2 * a * q + a * a * s
        self.den -= w * w / c
        self.Z -= torch.outer(a, u)
        self.free[j] = False
        self.picked.append(int(j))

    def run(self, k):
        while len(self.picked) < k:
            g = torch.where(self.free, self.num / self.den, torch.tensor(-1.0, dtype=torch.float64, device=DEV))
            self.add(int(torch.argmax(g)))                        # first maximum = lower row
        return np.array(self.picked[:k])

    def G(self):
        return 1 - (self.den - 1).mean().item() / self.u0


def pick(ctx, k, seed):
    """Test 1: greedy from no labels (same for every seed; continued from the last budget of the HUC8)."""
    key = (ctx["fields"].id.iloc[0], len(ctx["X"]))
    if key not in _PURE:
        _PURE[key] = Greedy(ctx["X"])
    gr = _PURE[key]
    if len(gr.picked) < k:
        gr.run(k)
        print(f"[vopt] huc8 {ctx['fields'].huc8.iloc[0]} k {k}: G {gr.G():.4f}", flush=True)
    return np.array(gr.picked[:k])


def pick_choose(ctx, k, seed):
    """Test 2: for each cluster option, cluster centres then greedy; keep the set with the largest G."""
    from clustercover_pick import clusters
    X = ctx["X"]
    best, row = None, {"huc8": ctx["fields"].huc8.iloc[0], "k": k, "seed": seed}
    for f in OPTIONS:
        y = int(min(k, max(1, round(f * k))))
        _, init = clusters(X, y, seed)
        gr = Greedy(X)
        for j in init:
            gr.add(int(j))
        sel = gr.run(k)
        G = gr.G()
        row[f"G_{f:g}"], row[f"y_{f:g}"] = G, len(init)
        if best is None or G > best[0] + 1e-12:
            best = (G, f, sel)
    row["kept"] = best[1]
    CHOICES.append(row)
    print(f"[vopt choose] huc8 {row['huc8']} k {k} seed {seed}: "
          + ", ".join(f"f {f:g} G {row[f'G_{f:g}']:.4f}" for f in OPTIONS) + f" -> kept f {best[1]:g}", flush=True)
    return best[2]


def main():
    global LAM, OPTIONS, RFF
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--rff", type=int, default=0)
    own.add_argument("--mode", choices=["pure", "choose"], default="pure")
    own.add_argument("--lam", type=float, default=1.0)
    own.add_argument("--cluster-options", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    o, rest = own.parse_known_args()
    LAM, OPTIONS, RFF = o.lam, o.cluster_options, o.rff
    sfx = "_rff" if RFF else ""
    from experiment import run
    if o.mode == "pure":
        run("vopt" + sfx, "Uncertainty pick (V-optimal greedy)",
            "Fields picked by greedy on G = share of the classifier's average uncertainty removed (no labels);", pick,
            argv=rest)
        return
    a = run("vopt_choose" + sfx, "Uncertainty pick with the number of clusters chosen by G",
            f"For each option f in {OPTIONS}: f x k cluster centres, then greedy on G (share of the classifier's "
            "average uncertainty removed); the set with the largest G is kept;", pick_choose, argv=rest)
    d = pd.DataFrame(CHOICES)
    d.to_csv(a.out / f"vopt_choose{sfx}_y.csv", index=False)
    lines = ["# Uncertainty pick: which number of clusters gave the largest G", "",
             "f = share of the k labels given to cluster centres (f 0 = one cluster, f 1 = all cluster centres).",
             "G = share of the classifier's average uncertainty removed by the labels (higher is better).",
             "Mean G over the seeds; kept = how many of the seeds kept that option.", "",
             "| HUC8 | k | " + " | ".join(f"G f {f:g}" for f in OPTIONS) + " | " +
             " | ".join(f"kept f {f:g}" for f in OPTIONS) + " |",
             "|---|---:|" + "---:|" * (2 * len(OPTIONS))]
    for (h, k), g in d.groupby(["huc8", "k"], sort=False):
        lines.append(f"| {h} | {k} | " + " | ".join(f"{g[f'G_{f:g}'].mean():.4f}" for f in OPTIONS) + " | " +
                     " | ".join(f"{(g.kept == f).sum()}" for f in OPTIONS) + " |")
    (a.out / f"vopt_choose{sfx}_y.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
