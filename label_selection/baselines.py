"""python label_selection/baselines.py --graph GRAPH --out FOLDER [--picks random kmedoids featprop] [--seeds 10]
       [--budgets 1 2 2.5 5 10 15 20 25] [--top N] [--resume] [--report-only]

Baselines for the paper: published methods vs F + G, on the same test zones, picks, budgets, seeds and scores.
Everything is trained only on the picked fields of the same HUC8 (no other HUC8's labels, no tuning: with k
labels there is nothing left to tune on, so every method uses fixed settings from its paper or library).

Graph used by the graph baselines: the same 6 link types G uses (touching, place_of_use, same_right,
same_source, delivery, map = the --map-k nearest fields on the map), added with equal weight:
  A = A_touching + A_map (made symmetric) + sum over group links of B W B^T without the diagonal
  (B = field x group membership, W = 1 / (group size - 1), so each group adds up to 1 per member, like a mean).
  S = D^-1/2 A D^-1/2 (symmetric normalisation), R = D^-1 A (mean over neighbours).
  G learns one weight per link type from the picks; the baselines get the plain sum (they have no such step).

Predictors (columns of the tables)
  F       model F (common.py): softmax regression on AlphaEarth + CropGroup
  F + G   ours (fg_network.py), gamma 1
  LGBM    gradient boosting (LightGBM) on the same inputs as F: 200 trees, learning rate 0.05, 15 leaves,
          at least 3 fields per leaf (small k). Left out if lightgbm is not installed.
  LP      label propagation (Zhou et al. 2004): Y <- alpha S Y + (1 - alpha) Y0, alpha 0.9, 50 rounds,
          Y0 = one-hot of the picked fields, 0 elsewhere. Uses the labels and the graph only.
  C&S     Correct and Smooth (Huang et al. 2021) on top of F: error on the picks spread with S
          (alpha 0.8, 50 rounds, autoscale), then the corrected predictions smoothed with the picks clamped
          (alpha 0.8, 50 rounds). The closest published method to F + G.
  GCN     2-layer GCN (Kipf and Welling 2017) on S with self-loops, hidden 64, dropout 0.5,
          Adam lr 0.01, weight decay 5e-4, 200 epochs.
  SAGE    2-layer GraphSAGE, mean aggregator (Hamilton et al. 2017) on R: h = ReLU(W1 x + W2 R x),
          same training settings as GCN.
Picks (rows)
  random, kmedoids (AlphaEarth k-medoids, ours as before), featprop (FeatProp, Wu et al. 2019:
  k-medoids on the graph-smoothed inputs S S X; a published graph active-learning pick that needs no labels
  and picks all k fields up front).
Scores (as everywhere): on the fields not picked; macro-F1 and minority F1 over classes with >= --min-class-fields
fields (minority = under --minor-share % of the HUC8), accuracy; mean over the HUC8s of the mean over seeds.
Significance: for each pick, budget and baseline, F + G vs the baseline per HUC8 (mean over seeds):
HUC8s where F + G is better, and the Wilcoxon signed-rank p-value over the HUC8s (two-sided; needs scipy).
Outputs in --out: baselines_<pick>.csv (one row per HUC8, budget, seed; written after each HUC8; --resume skips
HUC8s already in it) and baselines.md, made from every baselines_*.csv in --out. So each pick can run as its own
job (--picks random, --picks kmedoids, --picks featprop); the last job to finish writes the full table, and
--report-only rebuilds it at any time.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import common
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant")
from common import load_fields, region_inputs, train_proba
from fg_network import GRAPHS, neighbour_means, scores, train_g
from kg import groups, touching
from spatial_check import knn
from vote_test import LINKS, get_pick, region_links

DEV = "cuda" if torch.cuda.is_available() else "cpu"
try:
    import lightgbm
except ImportError:
    lightgbm = None
try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None


# ---------------------------------------------------------------- graph
def sp(i, j, w, n):
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([i, j])), torch.tensor(w, dtype=torch.float32),
                                   (n, n)).coalesce()


class Graph:
    """A = touching + map (symmetric) + group links; products with S = D^-1/2 A D^-1/2 and R = D^-1 A."""

    def __init__(self, links, Inb, n):
        ti, tj = links["touching"]
        mi, mj = np.repeat(np.arange(n), Inb.shape[1]), Inb.ravel()
        A = sp(np.r_[ti, mi, mj], np.r_[tj, mj, mi], np.r_[np.ones(len(ti)), np.full(2 * len(mi), 0.5)], n)
        self.groups = []
        deg = torch.sparse.sum(A, 1).to_dense()
        for name in LINKS[1:]:
            r, g = links[name]
            if not len(g):
                continue
            size = np.bincount(g).astype(np.float32)
            w = np.where(size > 1, 1 / np.maximum(size - 1, 1), 0).astype(np.float32)
            B = torch.sparse_coo_tensor(torch.tensor(np.vstack([r, g])), torch.ones(len(r)),
                                        (n, len(size))).coalesce()
            wt, self_w = torch.tensor(w), torch.zeros(n)
            self_w.index_add_(0, torch.tensor(r), torch.tensor(w[g]))      # the field itself, taken off again
            self.groups.append((B.to_sparse_csr().to(DEV), B.t().coalesce().to_sparse_csr().to(DEV), wt.to(DEV),
                                self_w.to(DEV)))
            deg += torch.tensor(np.bincount(r, weights=w[g] * (size[g] - 1), minlength=n), dtype=torch.float32)
        self.A = A.to_sparse_csr().to(DEV)
        self.deg = deg.to(DEV)
        self.dis = torch.where(deg > 0, deg.clamp(min=1e-12) ** -0.5, torch.zeros_like(deg)).to(DEV)
        self.dinv = torch.where(deg > 0, 1 / deg.clamp(min=1e-12), torch.zeros_like(deg)).to(DEV)

    def Ax(self, Z):
        """A Z; A is symmetric, so the gradient is A times the incoming gradient (done by hand: fast)."""
        return _Sym.apply(Z, self)

    def _ax(self, Z):
        out = self.A @ Z
        for B, Bt, w, s in self.groups:
            out = out + B @ (w[:, None] * (Bt @ Z)) - s[:, None] * Z
        return out

    def S(self, Z):
        return self.dis[:, None] * self.Ax(self.dis[:, None] * Z)

    def R(self, Z):
        return self.dinv[:, None] * self.Ax(Z)

    def S_loop(self, Z):
        """GCN operator: (D + I)^-1/2 (A + I) (D + I)^-1/2."""
        d = (self.deg + 1) ** -0.5
        return d[:, None] * (self.Ax(d[:, None] * Z) + d[:, None] * Z)


class _Sym(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Z, g):
        ctx.g = g
        with torch.no_grad():
            return g._ax(Z)

    @staticmethod
    def backward(ctx, grad):
        with torch.no_grad():
            return ctx.g._ax(grad), None


# ---------------------------------------------------------------- baselines
def t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV)


def label_prop(g, Y0, alpha=0.9, rounds=50):
    Y0 = t(Y0)
    Y = Y0.clone()
    with torch.no_grad():
        for _ in range(rounds):
            Y = alpha * g.S(Y) + (1 - alpha) * Y0
    return Y.cpu().numpy()


def correct_smooth(g, P, sel, Ysel, a1=0.8, a2=0.8, rounds=50):
    P = t(P)
    n, C = P.shape
    with torch.no_grad():
        E0 = torch.zeros(n, C, device=DEV)
        E0[sel] = t(Ysel) - P[sel]
        E = E0.clone()
        for _ in range(rounds):                                          # correct: spread the errors
            E = a1 * g.S(E) + (1 - a1) * E0
        scale = E0[sel].abs().sum(1).mean()                              # autoscale
        Z = P + scale * E / E.abs().sum(1, keepdim=True).clamp(min=1e-12)
        Z[sel] = t(Ysel)
        H0 = Z.clone()
        H = H0.clone()
        for _ in range(rounds):                                          # smooth, picks clamped
            H = a2 * g.S(H) + (1 - a2) * H0
            H[sel] = t(Ysel)
    return H.cpu().numpy()


class GNN(torch.nn.Module):
    def __init__(self, d, C, kind, h=64):
        super().__init__()
        self.kind = kind
        bias = kind != "gcn"                                 # GCN adds its bias after propagation
        self.l1, self.l2 = torch.nn.Linear(d, h, bias=bias), torch.nn.Linear(h, C, bias=bias)
        if kind == "gcn":
            self.b1, self.b2 = torch.nn.Parameter(torch.zeros(h)), torch.nn.Parameter(torch.zeros(C))
        if kind == "sage":
            self.n1, self.n2 = torch.nn.Linear(d, h, bias=False), torch.nn.Linear(h, C, bias=False)

    def forward(self, g, X):
        drop = (lambda Z: Z * (torch.rand_like(Z) > 0.5) * 2) if self.training else (lambda Z: Z)
        if self.kind == "gcn":
            h = torch.relu(g.S_loop(self.l1(drop(X))) + self.b1)
            return g.S_loop(self.l2(drop(h))) + self.b2
        Xd = drop(X)
        h = drop(torch.relu(self.l1(Xd) + self.n1(g.R(Xd))))
        return self.l2(h) + g.R(self.n2(h))                # R(h) W = R(h W): propagate C columns, not 64


def gnn(g, X, sel, ys, C, kind, seed):
    torch.manual_seed(seed)
    m = GNN(X.shape[1], C, kind).to(DEV)
    Xt, y, s = t(X), torch.tensor(ys, device=DEV), torch.tensor(sel, device=DEV)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        m.train()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(g, Xt)[s], y).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        return m(g, Xt).cpu().numpy()


def lgbm(X, sel, ys, seed):
    C = int(ys.max()) + 1
    prm = {"objective": "multiclass", "num_class": C, "learning_rate": 0.05, "num_leaves": 15,
           "min_data_in_leaf": 3, "seed": seed, "verbose": -1, "num_threads": 4}
    m = lightgbm.train(prm, lightgbm.Dataset(X[sel], ys, params={"verbose": -1}), num_boost_round=200)
    return m.predict(X)


def fg(links, Inb, Pk, sel, ys, seed):
    C = Pk.shape[1]
    Pc = Pk.astype(np.float64).copy()
    Pc[sel] = np.eye(C)[ys]
    nm = neighbour_means(links, Inb, Pc)
    G = train_g(np.stack([nm[x] for x in GRAPHS], 1), sel, ys, seed)[0]
    return np.log(np.clip(Pk, 1e-8, 1)) + np.log(np.clip(G, 1e-8, 1))


def featprop_pick(g, X):
    from kmedoids_pick import pick
    with torch.no_grad():
        Xs = g.S(g.S(t(X))).cpu().numpy()
    return lambda ctx, k, s: pick({"X": Xs}, k, s)


# ---------------------------------------------------------------- run
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--top", type=int, default=0, help="only the N largest test zones (0 = all)")
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids", "featprop"])
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild baselines.md from the csv files")
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        parts = sorted(a.out.glob("baselines_*.csv"))
        return report(pd.concat([pd.read_csv(x, dtype={"huc8": str}) for x in parts], ignore_index=True), a)
    if lightgbm is None:
        print("lightgbm not installed: LGBM left out (pip install lightgbm)")

    t0 = time.time()
    print("loading fields ...", flush=True)
    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    test = list(size[size >= a.min_fields].index)                          # largest first
    if a.top:
        test = test[:a.top]
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    rows, done = {p: [] for p in a.picks}, set()
    for p in a.picks:
        if a.resume and (a.out / f"baselines_{p}.csv").exists():
            old = pd.read_csv(a.out / f"baselines_{p}.csv", dtype={"huc8": str})
            rows[p] = old.to_dict("records")
            done |= {(h, p) for h in old.huc8.unique()}
            print(f"resume: {p}: {old.huc8.nunique()} HUC8s already done")
    test = [h for h in test if any((h, p) not in done for p in a.picks)]
    print(f"{len(test)} test zones to run: " + ", ".join(f"{h} ({size[h]})" for h in test)
          + f"; ready, {time.time() - t0:.0f} s", flush=True)

    for h8 in test:
        r = f[f.huc8 == h8]
        n = len(r)
        classes = np.unique(r.label)
        yi = np.searchsorted(classes, r.label.to_numpy())
        cnt = np.bincount(yi, minlength=len(classes))
        keep = set(np.flatnonzero(cnt >= a.min_class_fields))
        minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
        X = region_inputs(r)
        Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
        Pm = Pm - Pm.mean(0)
        Inb, _ = knn(Pm, Pm, a.map_k, np.arange(n))
        links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
        g = Graph(links, Inb, n)
        ctx = {"X": X}
        picks = {p: (featprop_pick(g, X) if p == "featprop" else get_pick(p)) for p in a.picks
                 if (h8, p) not in done}
        for pname, pick in picks.items():
            for b in a.budgets:
                k = max(1, round(b / 100 * n))
                for s in range(a.seeds):
                    sel = np.asarray(pick(ctx, k, s))
                    rest = np.ones(n, bool)
                    rest[sel] = False
                    seen, Pk = train_proba(X, yi, sel, s)
                    C = len(seen)
                    row = {"huc8": h8, "pick": pname, "budget": b, "k": k, "seed": s}
                    if C == 1:
                        preds = {m: np.zeros(n, int) for m in ["F", "FG", "LGBM", "LP", "CS", "GCN", "SAGE"]}
                    else:
                        ys = np.searchsorted(seen, yi[sel])
                        Ysel = np.eye(C)[ys]
                        Y0 = np.zeros((n, C))
                        Y0[sel] = Ysel
                        preds = {"F": Pk.argmax(1),
                                 "FG": fg(links, Inb, Pk, sel, ys, s).argmax(1),
                                 "LP": label_prop(g, Y0).argmax(1),
                                 "CS": correct_smooth(g, Pk, sel, Ysel).argmax(1),
                                 "GCN": gnn(g, X, sel, ys, C, "gcn", s).argmax(1),
                                 "SAGE": gnn(g, X, sel, ys, C, "sage", s).argmax(1)}
                        if lightgbm is not None:
                            preds["LGBM"] = lgbm(X, sel, ys, s).argmax(1)
                    for m, p in preds.items():
                        row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = \
                            scores(yi[rest], seen[p][rest], keep, minor)
                    rows[pname].append(row)
            print(f"huc8 {h8} {pname} done, {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows[pname]).to_csv(a.out / f"baselines_{pname}.csv", index=False)
    parts = sorted(a.out.glob("baselines_*.csv"))                          # also picks run by other jobs
    print("report from:", ", ".join(x.name for x in parts))
    report(pd.concat([pd.read_csv(x, dtype={"huc8": str}) for x in parts], ignore_index=True), a)


NAMES = ["F", "LGBM", "LP", "CS", "GCN", "SAGE", "FG"]
LABEL = {"F": "F", "LGBM": "LGBM", "LP": "LP", "CS": "C&S", "GCN": "GCN", "SAGE": "SAGE", "FG": "**F + G**"}


def report(d, a):
    names = [m for m in NAMES if f"f1_{m}" in d]
    d["huc8"] = d.huc8.astype(str)
    z = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True)
    hm = z.groupby(["pick", "budget"]).mean()
    order = [p for p in ["random", "kmedoids", "featprop"] if p in hm.index.get_level_values(0)]
    L = [f"# Baselines vs F + G, irrigation, {a.year}", "",
         f"{d.huc8.nunique()} test zones, {d.seed.nunique()} seeds. All methods trained only on the picked fields "
         "of the same HUC8, fixed settings. Scored on the fields not picked; mean over HUC8s of the mean over seeds. "
         "Best in each row in bold.", ""]
    for metric, title in [("f1", "Macro-F1"), ("minor", "Minority F1"), ("acc", "Accuracy")]:
        L += [f"## {title}", "", "| pick | budget | " + " | ".join(LABEL[m] for m in names) + " |",
              "|---|---:|" + "---:|" * len(names)]
        for p in order:
            for b, x in hm.loc[p].iterrows():
                v = [x[f"{metric}_{m}"] for m in names]
                best = np.nanmax(v)
                L.append(f"| {p} | {b:g}% | " + " | ".join(
                    (f"**{u:.3f}**" if u == best else f"{u:.3f}") for u in v) + " |")
        L.append("")
    L += ["## F + G vs each baseline: HUC8s where F + G is better / Wilcoxon p (macro-F1; minority F1)", "",
          "Per HUC8 = mean over seeds. p from the two-sided Wilcoxon signed-rank test over the HUC8s"
          + ("" if wilcoxon else " (scipy not installed: p left out)") + ".", "",
          "| pick | budget | " + " | ".join(LABEL[m] for m in names if m != "FG") + " |",
          "|---|---:|" + "---|" * (len(names) - 1)]
    for p in order:
        for b in sorted(z.loc[p].index.get_level_values(0).unique()):
            x = z.loc[(p, b)]
            cells = []
            for m in names:
                if m == "FG":
                    continue
                part = []
                for metric in ["f1", "minor"]:
                    dd = (x[f"{metric}_FG"] - x[f"{metric}_{m}"]).dropna()
                    pv = ""
                    if wilcoxon and len(dd) > 1 and (dd != 0).any():
                        pv = f" p {wilcoxon(dd).pvalue:.3f}"
                    part.append(f"{(dd > 0).sum()}/{len(dd)}{pv}")
                cells.append("; ".join(part))
            L.append(f"| {p} | {b:g}% | " + " | ".join(cells) + " |")
    (a.out / "baselines.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
