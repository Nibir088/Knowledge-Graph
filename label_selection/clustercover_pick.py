"""python label_selection/clustercover_pick.py --graph GRAPH --out FOLDER [--alpha 0.5] [--cluster-share 0.5]
       (other options: see experiment.py)

Cluster coverage pick (no labels are seen before the pick; all k fields are chosen at once)
  1. Clusters: k-means with y = cluster-share x k clusters on the classifier inputs
     (standardised AlphaEarth + one-hot crop; same k-means as kmedoids_pick.py, started from the seed).
  2. Seed picks: in each cluster, the field nearest its centre (one label per cluster, as k-medoids).
  3. Loop for the other k - y picks. Each cluster has a local goal, coverage inside the cluster:
       U_c = alpha x feature coverage + (1 - alpha) x network coverage, over the fields of cluster c only
       feature coverage: for each field, similarity to its most similar picked field of the same cluster
                         (among its 50 nearest fields; s = 1 - d / d_max, as kgcover_pick.py)
       network coverage: share of fields that are picked, touch a picked field, or share a place of use
                         with a picked field (that picked field in the same cluster)
     Global goal: G = average of U_c over the clusters, each cluster with the same weight
     (a small cluster counts as much as a big one).
     Each step, every cluster proposes its best next field (the largest gain in U_c) and bids its gain in G;
     the label goes to the highest bid (ties to the lower row number). Repeat until k.
     G is a sum of monotone submodular functions, so this loop is greedy on G (lazy evaluation).
  Seeds change the k-means start, so each seed gives a different pick.
Writes clustercover.md / clustercover.csv (model F only, like the other picks).
"""
from __future__ import annotations

import argparse
import heapq

import numpy as np
import torch

from kgcover_pick import feature_pairs, network_links
from kmedoids_pick import DEV, kmeans, nearest

ALPHA, SHARE = 0.5, 0.5
_LINKS = {}


def clusters(X, y, seed):
    """Cluster of each field (0 .. Y-1, empty clusters dropped) and the seed pick of each cluster."""
    Xt = torch.tensor(X, device=DEV)
    a, d2 = nearest(Xt, kmeans(Xt, y, seed))
    a, d2 = a.cpu().numpy(), d2.cpu().numpy()
    cl = np.unique(a, return_inverse=True)[1]
    order = np.lexsort((np.arange(len(cl)), d2, cl))           # by cluster, then distance to the centre
    first = order[np.r_[True, cl[order][1:] != cl[order][:-1]]]
    return cl, first


def greedy(n, k, fi, fj, fs, Lp, Li, w, init):
    """Lazy greedy on G = sum_i w_i (alpha s_i + (1 - alpha) z_i), starting from the picks in init."""
    order = np.argsort(fj, kind="stable")                      # pairs grouped by candidate j
    gi, gs = fi[order], fs[order]
    gp = np.r_[0, np.cumsum(np.bincount(fj, minlength=n))]
    a, b = ALPHA * w, (1 - ALPHA) * w
    cur, cov = np.zeros(n), np.zeros(n, bool)

    def add(j):
        ii, ss = gi[gp[j]:gp[j + 1]], gs[gp[j]:gp[j + 1]]
        cur[ii] = np.maximum(cur[ii], ss)
        cov[Li[Lp[j]:Lp[j + 1]]] = True

    def gain(j):
        ii, ss = gi[gp[j]:gp[j + 1]], gs[gp[j]:gp[j + 1]]
        nb = Li[Lp[j]:Lp[j + 1]]
        return (a[ii] * np.maximum(ss - cur[ii], 0)).sum() + b[nb][~cov[nb]].sum()

    picked = [int(j) for j in init]
    for j in picked:
        add(j)
    taken = np.zeros(n, bool)
    taken[picked] = True
    src = np.repeat(np.arange(n), np.diff(Lp))
    g0 = np.bincount(fj, a[fi] * np.maximum(fs - cur[fi], 0), minlength=n) + \
        np.bincount(src, b[Li] * ~cov[Li], minlength=n)        # L is symmetric
    heap = [(-g0[j], j) for j in np.flatnonzero(~taken)]
    heapq.heapify(heap)
    while len(picked) < k:
        _, j = heapq.heappop(heap)
        g = gain(j)
        if not heap or g >= -heap[0][0] - 1e-15:
            picked.append(int(j))
            add(j)
        else:
            heapq.heappush(heap, (-g, j))
    return np.array(picked), (a * cur).sum() + b[cov].sum()


def pick(ctx, k, seed):
    ids, X = ctx["fields"].id, ctx["X"]
    n = len(ids)
    key = (ids.iloc[0], n)
    if key not in _LINKS:                                      # same for every budget and seed
        _LINKS[key] = network_links(ctx["graph"], ids), feature_pairs(X)
    (Lp, Li), (fi, fj, fs) = _LINKS[key]
    y = int(min(k, max(1, round(SHARE * k))))
    cl, init = clusters(X, y, seed)
    Y = cl.max() + 1
    w = 1.0 / (Y * np.bincount(cl)[cl])                        # each cluster weighs 1 / Y in G
    keep = cl[fi] == cl[fj]                                    # only same-cluster look-alikes count
    src = np.repeat(np.arange(n), np.diff(Lp))
    lk = cl[src] == cl[Li]                                     # only same-cluster links count
    Lp2 = np.r_[0, np.cumsum(np.bincount(src[lk], minlength=n))]
    sel, G = greedy(n, k, fi[keep], fj[keep], fs[keep], Lp2, Li[lk], w, init)
    print(f"[clustercover] huc8 {ctx['fields'].huc8.iloc[0]} k {k} seed {seed}: {Y} clusters, G {G:.4f}", flush=True)
    return sel


def main():
    global ALPHA, SHARE
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--alpha", type=float, default=0.5)
    own.add_argument("--cluster-share", type=float, default=0.5)
    o, rest = own.parse_known_args()
    ALPHA, SHARE = o.alpha, o.cluster_share
    from experiment import run
    run("clustercover", "Cluster coverage pick",
        f"Fields picked by k-means into {SHARE:g} x k clusters (one centre field each), then greedy on the average "
        f"over clusters of {ALPHA:g} x feature coverage + {1 - ALPHA:g} x network coverage inside the cluster;",
        pick, argv=rest)


if __name__ == "__main__":
    main()
