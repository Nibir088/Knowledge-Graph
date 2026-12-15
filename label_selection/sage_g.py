"""python label_selection/sage_g.py --graph GRAPH --out FOLDER [--picks kmedoids] [--seeds 10]
       [--budgets 1 2 2.5 5 10 15 20 25] [--top N] [--resume] [--report-only]

Can G improve on GraphSAGE, the best baseline (baselines.py)? And does a SAGE that knows the link types do better?
Same zones, picks, budgets, seeds and scores as baselines.py; everything trained only on the picked fields of the
same HUC8, fixed settings (those of baselines.py; nothing tuned).

Models (columns)
  F + G        ours so far (fg_network.py)
  SAGE         GraphSAGE as in baselines.py: all 6 link types added with equal weight
  SAGE + G     G on top of SAGE: G's inputs are the neighbours' SAGE probabilities (picked fields: their label),
               final = softmax(log P_SAGE + log G), gamma 1 as in F + G
  SAGE + G(F)  the same G as in F + G (neighbours' F probabilities), final = log P_SAGE + log G.
               Why both: SAGE's prediction for a neighbour j of a picked field i used i's features and was trained
               to fit i's label, so in SAGE + G the picked fields look easier to predict from their neighbours than
               the other fields are, and G may trust the neighbours too much. G(F) has no such link (F never sees
               neighbours).
  RSAGE        link-type-aware GraphSAGE: one neighbour weight matrix per link type instead of one for all,
               h = ReLU(W0 x + sum_l W_l mean_l(x)), out = V0 h + sum_l V_l mean_l(h), mean_l = mean over the
               field's neighbours of type l (field itself left out; 0 if none; as in G). Same training as SAGE
               (hidden 64, dropout 0.5, Adam lr 0.01, weight decay 5e-4, 200 epochs).
  RSAGE + G, RSAGE + G(F)   as for SAGE.
Significance: each model vs SAGE (the one to beat) per HUC8 (mean over seeds): HUC8s where it is better, and the
two-sided Wilcoxon signed-rank p over the HUC8s.
Outputs in --out: sage_g_<pick>.csv (written after each HUC8; --resume skips HUC8s in it), sage_g.md (from every
sage_g_*.csv in --out).
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import common
from baselines import DEV, GNN, Graph, gnn, t, wilcoxon
from common import load_fields, region_inputs, train_proba
from fg_network import GRAPHS, neighbour_means, scores, train_g
from kg import groups, touching
from spatial_check import knn
from vote_test import LINKS, get_pick, region_links

warnings.filterwarnings("ignore", message="Sparse")


# ---------------------------------------------------------------- mean over neighbours of one link type
def csr(i, j, n, m):
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([i, j])), torch.ones(len(i)), (n, m)).coalesce() \
        .to_sparse_csr().to(DEV)


class LinkMean:
    """mean_l(Z) = (A_l Z) / c_l, A_l = neighbour counts of link type l (field left out), c_l = row sums of A_l."""

    def __init__(self, kind, n, a, b=None):
        if kind == "pairs":                               # touching (both directions) or map (i -> its k nearest)
            self.M, self.Mt = csr(a, b, n, n), csr(b, a, n, n)
            c = np.bincount(a, minlength=n)
        else:                                             # group link: a = member row, b = group
            ng = b.max() + 1
            self.B, self.Bt = csr(a, b, n, ng), csr(b, a, ng, n)
            size = np.bincount(b, minlength=ng)
            self.self_cnt = torch.tensor(np.bincount(a, minlength=n), dtype=torch.float32, device=DEV)
            c = np.bincount(a, weights=size[b] - 1, minlength=n)
        self.kind = kind
        self.inv = torch.tensor(np.where(c > 0, 1 / np.maximum(c, 1), 0), dtype=torch.float32, device=DEV)

    def _a(self, Z, transpose=False):
        if self.kind == "pairs":
            return (self.Mt if transpose else self.M) @ Z
        return self.B @ (self.Bt @ Z) - self.self_cnt[:, None] * Z       # symmetric

    def fwd(self, Z):
        return self.inv[:, None] * self._a(Z)

    def bwd(self, G):
        return self._a(self.inv[:, None] * G, transpose=True)

    def __call__(self, Z):
        return _Op.apply(Z, self)


class _Op(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Z, op):
        ctx.op = op
        with torch.no_grad():
            return op.fwd(Z)

    @staticmethod
    def backward(ctx, grad):
        with torch.no_grad():
            return ctx.op.bwd(grad), None


def link_means(links, Inb, n):
    ops = [LinkMean("pairs", n, *links["touching"])]
    for name in LINKS[1:]:
        r, g = links[name]
        if len(g):
            ops.append(LinkMean("group", n, r, g))
    ops.append(LinkMean("pairs", n, np.repeat(np.arange(n), Inb.shape[1]), Inb.ravel()))
    return ops


class RSAGE(torch.nn.Module):
    def __init__(self, d, C, L, h=64):
        super().__init__()
        self.w0, self.v0 = torch.nn.Linear(d, h), torch.nn.Linear(h, C)
        self.w = torch.nn.ModuleList([torch.nn.Linear(d, h, bias=False) for _ in range(L)])
        self.v = torch.nn.ModuleList([torch.nn.Linear(h, C, bias=False) for _ in range(L)])

    def forward(self, ops, X):
        drop = (lambda Z: Z * (torch.rand_like(Z) > 0.5) * 2) if self.training else (lambda Z: Z)
        Xd = drop(X)
        h = self.w0(Xd)
        for op, w in zip(ops, self.w):
            h = h + w(op(Xd))
        h = drop(torch.relu(h))
        out = self.v0(h)
        for op, v in zip(ops, self.v):
            out = out + op(v(h))                           # mean(h) V = mean(h V): propagate C columns
        return out


def rsage(ops, X, sel, ys, C, seed):
    torch.manual_seed(seed)
    m = RSAGE(X.shape[1], C, len(ops)).to(DEV)
    Xt, y, s = t(X), torch.tensor(ys, device=DEV), torch.tensor(sel, device=DEV)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(200):
        m.train()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(ops, Xt)[s], y).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        return m(ops, Xt).cpu().numpy()


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def g_on(P, links, Inb, sel, ys, seed):
    """G trained on the picks, with the neighbours' probabilities P (picked fields: their label)."""
    Pc = P.astype(np.float64).copy()
    Pc[sel] = np.eye(P.shape[1])[ys]
    nm = neighbour_means(links, Inb, Pc)
    return train_g(np.stack([nm[x] for x in GRAPHS], 1), sel, ys, seed)[0]


def lg(P):
    return np.log(np.clip(P, 1e-8, 1))


# ---------------------------------------------------------------- run
NAMES = ["FG", "SAGE", "SAGEG", "SAGEGF", "RSAGE", "RSAGEG", "RSAGEGF"]
LABEL = {"FG": "F + G", "SAGE": "SAGE", "SAGEG": "SAGE + G", "SAGEGF": "SAGE + G(F)", "RSAGE": "RSAGE",
         "RSAGEG": "RSAGE + G", "RSAGEGF": "RSAGE + G(F)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--top", type=int, default=0, help="only the N largest test zones (0 = all)")
    ap.add_argument("--picks", nargs="+", default=["kmedoids"])
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild sage_g.md from the csv files")
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report(a)

    t0 = time.time()
    print("loading fields ...", flush=True)
    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    test = list(size[size >= a.min_fields].index)
    if a.top:
        test = test[:a.top]
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    rows, done = {p: [] for p in a.picks}, set()
    for p in a.picks:
        if a.resume and (a.out / f"sage_g_{p}.csv").exists():
            old = pd.read_csv(a.out / f"sage_g_{p}.csv", dtype={"huc8": str})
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
        ops = link_means(links, Inb, n)
        for pname in [p for p in a.picks if (h8, p) not in done]:
            pick = get_pick(pname)
            for b in a.budgets:
                k = max(1, round(b / 100 * n))
                for s in range(a.seeds):
                    sel = np.asarray(pick({"X": X}, k, s))
                    rest = np.ones(n, bool)
                    rest[sel] = False
                    seen, Pk = train_proba(X, yi, sel, s)
                    C = len(seen)
                    row = {"huc8": h8, "pick": pname, "budget": b, "k": k, "seed": s}
                    if C == 1:
                        preds = {m: np.zeros(n, int) for m in NAMES}
                    else:
                        ys = np.searchsorted(seen, yi[sel])
                        GF = g_on(Pk, links, Inb, sel, ys, s)
                        PS = softmax(gnn(g, X, sel, ys, C, "sage", s))
                        PR = softmax(rsage(ops, X, sel, ys, C, s))
                        preds = {"FG": (lg(Pk) + lg(GF)).argmax(1),
                                 "SAGE": PS.argmax(1),
                                 "SAGEG": (lg(PS) + lg(g_on(PS, links, Inb, sel, ys, s))).argmax(1),
                                 "SAGEGF": (lg(PS) + lg(GF)).argmax(1),
                                 "RSAGE": PR.argmax(1),
                                 "RSAGEG": (lg(PR) + lg(g_on(PR, links, Inb, sel, ys, s))).argmax(1),
                                 "RSAGEGF": (lg(PR) + lg(GF)).argmax(1)}
                    for m, p in preds.items():
                        row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = \
                            scores(yi[rest], seen[p][rest], keep, minor)
                    rows[pname].append(row)
            print(f"huc8 {h8} {pname} done, {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows[pname]).to_csv(a.out / f"sage_g_{pname}.csv", index=False)
    report(a)


def report(a):
    parts = sorted(a.out.glob("sage_g_*.csv"))
    print("report from:", ", ".join(x.name for x in parts))
    d = pd.concat([pd.read_csv(x, dtype={"huc8": str}) for x in parts], ignore_index=True)
    z = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True)
    hm = z.groupby(["pick", "budget"]).mean()
    L = [f"# Can G improve GraphSAGE? Irrigation, {a.year}", "",
         f"{d.huc8.nunique()} test zones, {d.seed.nunique()} seeds. All models trained only on the picked fields of "
         "the same HUC8, fixed settings. Scored on the fields not picked; mean over HUC8s of the mean over seeds. "
         "Best in each row in bold. G(F) = the G of F + G (neighbours' F probabilities); G = G on the model's own "
         "probabilities.", ""]
    for metric, title in [("f1", "Macro-F1"), ("minor", "Minority F1"), ("acc", "Accuracy")]:
        L += [f"## {title}", "", "| pick | budget | " + " | ".join(LABEL[m] for m in NAMES) + " |",
              "|---|---:|" + "---:|" * len(NAMES)]
        for (p, b), x in hm.iterrows():
            v = [x[f"{metric}_{m}"] for m in NAMES]
            best = np.nanmax(v)
            L.append(f"| {p} | {b:g}% | " + " | ".join((f"**{u:.3f}**" if u == best else f"{u:.3f}") for u in v)
                     + " |")
        L.append("")
    others = [m for m in NAMES if m != "SAGE"]
    L += ["## Each model vs SAGE: HUC8s where the model is better / Wilcoxon p (macro-F1; minority F1)", "",
          "Per HUC8 = mean over seeds; p two-sided over the HUC8s" + ("" if wilcoxon else " (scipy missing)") + ".",
          "", "| pick | budget | " + " | ".join(LABEL[m] for m in others) + " |",
          "|---|---:|" + "---|" * len(others)]
    for (p, b) in hm.index:
        x = z.loc[(p, b)]
        cells = []
        for m in others:
            part = []
            for metric in ["f1", "minor"]:
                dd = (x[f"{metric}_{m}"] - x[f"{metric}_SAGE"]).dropna()
                pv = f" p {wilcoxon(dd).pvalue:.3f}" if wilcoxon and len(dd) > 1 and (dd != 0).any() else ""
                part.append(f"{(dd > 0).sum()}/{len(dd)}{pv}")
            cells.append("; ".join(part))
        L.append(f"| {p} | {b:g}% | " + " | ".join(cells) + " |")
    (a.out / "sage_g.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
