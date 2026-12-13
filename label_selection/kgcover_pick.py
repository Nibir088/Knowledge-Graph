"""python label_selection/kgcover_pick.py --graph GRAPH --out FOLDER [--alpha 0.5] [--no-lp] [--exact-lp]
       (other options: see experiment.py)

KG coverage pick: choose S, |S| = k, to maximise
  U(S) = alpha * Cov_F(S) + (1 - alpha) * Cov_G(S)
  Cov_F(S) = (1/N) sum_i max_{j in S} s(i, j)          feature coverage (as k-medoids), for model F
  Cov_G(S) = (1/N) #{i : S meets L(i)}                 network coverage, for the agent
  s(i, j)  = 1 - d(i, j) / d_max for the 50 nearest fields j of i (field i itself included, s = 1), else 0;
             d = Euclidean distance between the classifier inputs (standardised AlphaEarth + one-hot crop),
             d_max = the largest of those kept distances in the HUC8
  L(i)     = field i, the fields touching it, and the fields sharing a place of use with it (same HUC8):
             the two links the network agent trusted most (learned on the non-test HUC8s)
Integer program (same objective)
  max (alpha/N) sum_ij s_ij y_ij + ((1-alpha)/N) sum_i z_i
  s.t. sum_j x_j = k;  sum_j y_ij <= 1;  y_ij <= x_j;  z_i <= sum_{j in L(i)} x_j;  x, y, z in {0, 1}
Greedy (lazy): add the field with the largest gain in U, k times. U is monotone submodular, so the greedy
  value is at least (1 - 1/e) = 63% of the best possible (Nemhauser, Wolsey and Fisher 1978).
  Ties go to the lower row number, so the pick is the same for every seed (seeds then only change model F).
Bounds on the best possible value (written to kgcover_bound.md / .csv)
  LP bound    the same program with 0 <= x, y, z <= 1 (the LP relaxation), computed through its Lagrangian dual:
              the constraints y_ij <= x_j and z_i <= sum x_j get multipliers mu, nu >= 0; for any mu, nu
              the relaxed problem splits per field and per pick and its value is an upper bound; mu, nu are
              lowered by 2000 Adam steps and the smallest value is kept. Its best value equals the LP value;
              on a 800-field check it was within 1% above the exact LP (HiGHS). --exact-lp solves the LP
              with HiGHS instead (slow: minutes per budget for a large HUC8). Skipped with --no-lp.
  free bound  U(S) + the sum of the k largest gains still available at the greedy set S (valid for any
              monotone submodular U; costs nothing)
Writes kgcover.md / kgcover.csv (model F only, like the other picks) and kgcover_bound.md / .csv.
"""
from __future__ import annotations

import argparse
import heapq
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import edges

ALPHA, M, LP, EXACT = 0.5, 50, False, False
BOUNDS, _CACHE, _EDGES = [], {}, {}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _graph_edges(graph):
    if graph not in _EDGES:
        t = edges(graph, "adjacent_to", "field", "field")
        p = edges(graph, "covers", "place_of_use", "field")
        _EDGES[graph] = (t, p)
    return _EDGES[graph]


def network_links(graph, ids):
    """CSR (indptr, idx) of L(i): i itself, touching fields, fields sharing a place of use (local rows)."""
    n = len(ids)
    row = pd.Series(np.arange(n), index=ids.values)
    t, p = _graph_edges(graph)
    t = t[t.src.isin(row.index) & t.dst.isin(row.index)]
    a, b = row.loc[t.src].to_numpy(), row.loc[t.dst].to_numpy()
    codes = [a.astype(np.int64) * n + b, b.astype(np.int64) * n + a, np.arange(n, dtype=np.int64) * (n + 1)]
    p = p[p.dst.isin(row.index)]
    for _, m in p.groupby("src").dst:
        m = row.loc[m].to_numpy()
        if len(m) > 1:
            codes.append(np.repeat(m, len(m)).astype(np.int64) * n + np.tile(m, len(m)))
    c = np.unique(np.concatenate(codes))
    i, j = c // n, c % n
    return np.r_[0, np.cumsum(np.bincount(i, minlength=n))], j


def feature_pairs(X):
    """(i, j, s): the M nearest fields j of each field i (itself included) and their similarity s in [0, 1]."""
    Xt = torch.tensor(X, device=DEV)
    m = min(M, len(X))
    I, D = [], []
    for s in range(0, len(Xt), 2048):
        d, j = torch.cdist(Xt[s:s + 2048], Xt).topk(m, largest=False)
        I.append(j.cpu().numpy()), D.append(d.cpu().numpy())
    J, D = np.concatenate(I), np.concatenate(D)
    D[:, 0] = 0.0                                              # the field itself
    sim = 1 - D / D.max()
    i = np.repeat(np.arange(len(X)), m)
    return i, J.ravel(), sim.ravel()


def greedy(n, k, fi, fj, fs, Lp, Li):
    """Lazy greedy on U. Returns the picked rows, U, and the free bound."""
    order = np.argsort(fj, kind="stable")                      # pairs grouped by candidate j
    gi, gs = fi[order], fs[order]
    gp = np.r_[0, np.cumsum(np.bincount(fj, minlength=n))]
    cur, cov = np.zeros(n), np.zeros(n, bool)
    a, b = ALPHA / n, (1 - ALPHA) / n

    def gain(j):
        ii, ss = gi[gp[j]:gp[j + 1]], gs[gp[j]:gp[j + 1]]
        return a * np.maximum(ss - cur[ii], 0).sum() + b * (~cov[Li[Lp[j]:Lp[j + 1]]]).sum()

    g0 = a * np.bincount(fj, fs, minlength=n) + b * np.diff(Lp)
    heap = [(-g, j) for j, g in enumerate(g0)]
    heapq.heapify(heap)
    picked = []
    while len(picked) < k:
        _, j = heapq.heappop(heap)
        g = gain(j)
        if not heap or g >= -heap[0][0] - 1e-12:
            picked.append(j)
            ii, ss = gi[gp[j]:gp[j + 1]], gs[gp[j]:gp[j + 1]]
            cur[ii] = np.maximum(cur[ii], ss)
            cov[Li[Lp[j]:Lp[j + 1]]] = True
        else:
            heapq.heappush(heap, (-g, j))
    U = a * cur.sum() + b * cov.sum()
    Li_src = np.repeat(np.arange(n), np.diff(Lp))
    gains = a * np.bincount(fj, np.maximum(fs - cur[fi], 0), minlength=n) + \
        b * np.bincount(Li_src, (~cov[Li]).astype(float), minlength=n)   # L is symmetric
    gains[picked] = 0
    return np.array(picked), U, U + np.sort(gains)[::-1][:k].sum()


def lp_bound(n, k, fi, fj, fs, Lp, Li):
    """Value of the LP relaxation (an upper bound on the best possible U)."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, vstack
    P = len(fi)
    nv = n + P + n                                             # x, y, z
    c = np.r_[np.zeros(n), -ALPHA / n * fs, -(1 - ALPHA) / n * np.ones(n)]
    r1 = coo_matrix((np.ones(P), (fi, n + np.arange(P))), shape=(n, nv))           # sum_j y_ij <= 1
    r2 = coo_matrix((np.r_[np.ones(P), -np.ones(P)],
                     (np.r_[np.arange(P), np.arange(P)], np.r_[n + np.arange(P), fj])), shape=(P, nv))  # y <= x
    Li_src = np.repeat(np.arange(n), np.diff(Lp))
    r3 = coo_matrix((np.r_[np.ones(n), -np.ones(len(Li))],
                     (np.r_[np.arange(n), Li_src], np.r_[n + P + np.arange(n), Li])), shape=(n, nv))  # z <= sum x
    A = vstack([r1, r2, r3]).tocsr()
    b = np.r_[np.ones(n), np.zeros(P), np.zeros(n)]
    Aeq = coo_matrix((np.ones(n), (np.zeros(n), np.arange(n))), shape=(1, nv)).tocsr()
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[k], bounds=(0, 1), method="highs")
    return -res.fun if res.status == 0 else np.nan


def dual_bound(n, k, fi, fj, fs, Lp, Li, iters=2000):
    """Upper bound on the best possible U from the Lagrangian dual of the LP relaxation (objective scaled by n)."""
    a, b = ALPHA, 1 - ALPHA
    f64 = dict(dtype=torch.float64, device=DEV)
    fi_t, fj_t = torch.tensor(fi, device=DEV), torch.tensor(fj, device=DEV)
    fs_t = torch.tensor(fs, **f64)
    Li_src = torch.tensor(np.repeat(np.arange(n), np.diff(Lp)), device=DEV)
    Li_t = torch.tensor(Li, device=DEV)
    mu = torch.zeros(len(fi), **f64, requires_grad=True)       # for y_ij <= x_j
    nu = torch.zeros(n, **f64, requires_grad=True)             # for z_i <= sum_{j in L(i)} x_j
    opt = torch.optim.Adam([mu, nu], lr=0.01)
    best = np.inf
    for _ in range(iters):
        ypart = torch.zeros(n, **f64).scatter_reduce(0, fi_t, a * fs_t - mu, "amax", include_self=True).sum()
        zpart = torch.clamp(b - nu, min=0).sum()
        score = torch.zeros(n, **f64).index_add(0, fj_t, mu).index_add(0, Li_t, nu[Li_src])
        L = ypart + zpart + torch.topk(score, k).values.sum()
        best = min(best, L.item())
        opt.zero_grad()
        L.backward()
        opt.step()
        with torch.no_grad():
            mu.clamp_(min=0)
            nu.clamp_(min=0)
    return best / n


def pick(ctx, k, seed):
    ids = ctx["fields"].id
    key = (ids.iloc[0], len(ids), k)
    if key not in _CACHE:
        t0 = time.time()
        Lp, Li = network_links(ctx["graph"], ids)
        fi, fj, fs = feature_pairs(ctx["X"])
        sel, U, free = greedy(len(ids), k, fi, fj, fs, Lp, Li)
        tg = time.time() - t0
        lp = np.nan if not LP else (lp_bound if EXACT else dual_bound)(len(ids), k, fi, fj, fs, Lp, Li)
        BOUNDS.append({"huc8": ctx["fields"].huc8.iloc[0], "fields": len(ids), "k": k, "greedy": U,
                       "free_bound": free, "lp_bound": lp, "greedy_s": tg, "lp_s": time.time() - t0 - tg})
        print(flush=True, end="")
        print(f"[kgcover] huc8 {BOUNDS[-1]['huc8']} k {k}: U {U:.4f}, free bound {free:.4f}, LP bound {lp:.4f}", flush=True)
        _CACHE[key] = sel
    return _CACHE[key]


def main():
    global ALPHA, LP, EXACT
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--alpha", type=float, default=0.5)
    own.add_argument("--no-lp", action="store_true")
    own.add_argument("--exact-lp", action="store_true")
    o, rest = own.parse_known_args()
    ALPHA, LP, EXACT = o.alpha, not o.no_lp, o.exact_lp
    from experiment import run
    a = run("kgcover", "KG coverage pick",
            f"Fields picked by greedy on U = {ALPHA:g} x feature coverage + {1 - ALPHA:g} x network coverage "
            "(touching + same place of use);", pick, argv=rest)
    d = pd.DataFrame(BOUNDS)
    d["budget"] = (d.k / d.fields * 100).round(1)
    d["greedy_vs_lp"] = d.greedy / d.lp_bound
    d["greedy_vs_free"] = d.greedy / d.free_bound
    d.to_csv(a.out / "kgcover_bound.csv", index=False)
    lines = [f"# KG coverage pick: greedy value and bounds (alpha {ALPHA:g})", "",
             "U = alpha x feature coverage + (1 - alpha) x network coverage, both between 0 and 1.",
             "Best possible U is at most each bound; greedy / bound = how close greedy is to the best possible.", "",
             "| HUC8 | budget | k | greedy U | LP bound | greedy / LP | free bound | greedy / free | greedy s | LP s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, x in d.iterrows():
        lines.append(f"| {x.huc8} | {x.budget:g}% | {x.k} | {x.greedy:.4f} | {x.lp_bound:.4f} | {x.greedy_vs_lp:.1%} "
                     f"| {x.free_bound:.4f} | {x.greedy_vs_free:.1%} | {x.greedy_s:.0f} | {x.lp_s:.0f} |")
    (a.out / "kgcover_bound.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
