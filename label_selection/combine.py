"""python label_selection/combine.py --graph GRAPH --out FOLDER [--picks random kmedoids kgcover clustercover vopt_rff]
       [--train-picks random kmedoids] [--load] [--name combine] [--year 2023] [--min-fields 5000]
       [--train-min-fields 300] [--budgets 1 2 2.5 5 10 15 20 25] [--seeds 10] [--train-seeds 2]
       [--train-max-fields 1000] [--alpha 0.8] [--steps 10] [--knn 10] [--minor-share 10] [--min-class-fields 20]

Two ways to use the network beyond the one-hop vote, for the fields not picked. Same picks, budgets, seeds and
model F as the pick methods and the agent; only the picked fields' labels are used in a test zone.

Spreading over several hops (no learning)
  Graphs: the 5 link types (touching, place_of_use, same_right, same_source, delivery, see vote_test.py) and the
  --knn nearest fields in the model inputs (AlphaEarth + crop). A group link (place of use, right, source,
  delivery area) works as: field -> mean of its group -> mean over the field's groups of that type.
  Label spread, per graph: L = labels (one-hot) on the picked fields, 0 elsewhere; --steps times
  L <- alpha x (mean of the neighbours' L), the picked fields kept at their labels. L of a field = label evidence
  that reached it over 1, 2, 3 .. hops (weaker with each hop).
  'spread' (a method on its own): Q starts at F's probabilities; --steps times
  Q <- alpha x (mean over the graphs that reach the field of the neighbours' Q) + (1 - alpha) x F's probabilities,
  the picked fields kept at their labels; answer = the most likely class of Q.

Class agent (learnt)
  Scores every class of a field and answers the highest score (softmax over the classes of the HUC8), so it can
  answer a class that neither F nor any single vote gives (e.g. F 30% Sub-irrigated + 2 touching votes for it).
  Inputs for (field, class c):
    budget; F's probability of c (and its log), whether c is F's answer, F's top probability;
    share of c among the picked fields (log);
    for each link type: share of c in the one-hop vote, number of votes for c (log), all votes (log), reached or not;
    for each graph (5 link types + nearest fields): share of c in the spread labels L, L of c (log), all L (log);
    which class c is (one-hot over the classes of the state).
  The same small network (inputs -> 64 -> 64 -> 1, ReLU) scores each class.
  'class agent, 1 hop': without the spread inputs. 'class agent': with them.
  Loss: cross-entropy weighted by 1 / share of the field's true class among the fields not picked (scaled to mean 1),
  as in macro-F1. Adam lr 1e-3, 20 epochs.
  Trained on the HUC8s that are NOT test zones (at least --train-min-fields fields), picks --train-picks,
  seeds 100 .. 100 + train-seeds - 1, at most --train-max-fields fields not picked per episode (random sample).
Also shown: F alone, and the saved network agent (agent_policy.pt in --out, see agent.py) when it is there.
Outputs in --out: <name>.md, <name>.csv, <name>_models.pt (--load: use the saved models, no training)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

import common
from common import class_f1, load_fields, macro, region_inputs, train_proba
from kg import groups, touching
from vote_test import LINKS, get_pick, region_links, votes

DEV = "cuda" if torch.cuda.is_available() else "cpu"
GRAPHS = LINKS + ["nearest"]
ALPHA, STEPS, KNN = 0.8, 10, 10


# ---------------------------------------------------------------- graphs and spreading
def knn_pairs(X, k):
    """(i, j): the k nearest rows j of each row i (Euclidean, self left out)."""
    Xt = torch.tensor(X, device=DEV)
    n = len(Xt)
    k = min(k, n - 1)
    out = []
    for s in range(0, n, 2048):
        d = torch.cdist(Xt[s:s + 2048], Xt)
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
        out.append(d.topk(k, largest=False).indices.cpu().numpy())
    j = np.concatenate(out)
    return np.repeat(np.arange(n), k), j.ravel()


def operators(links, X, n):
    """{graph: (function Q -> mean of the neighbours' Q, rows that have neighbours)}."""
    ops = {}

    def pair_op(i, j):
        A = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        deg = np.asarray(A.sum(1)).ravel()
        A = sp.diags(1 / np.maximum(deg, 1)) @ A
        return (lambda Q, A=A: A @ Q), deg > 0

    ops["touching"] = pair_op(*links["touching"])
    for name in LINKS[1:]:
        r, g = links[name]
        if len(g) == 0:
            ops[name] = (lambda Q: np.zeros_like(Q)), np.zeros(n, bool)
            continue
        B = sp.csr_matrix((np.ones(len(r)), (r, g)), shape=(n, g.max() + 1))
        df, dg = np.asarray(B.sum(1)).ravel(), np.asarray(B.sum(0)).ravel()
        Bf = sp.diags(1 / np.maximum(df, 1)) @ B
        Bg = sp.diags(1 / np.maximum(dg, 1)) @ B.T.tocsr()
        ops[name] = (lambda Q, Bf=Bf, Bg=Bg: Bf @ (Bg @ Q)), df > 0
    ops["nearest"] = pair_op(*knn_pairs(X, KNN))
    return ops


def label_spread(ops, lab, yi, C):
    """{graph: n x C label evidence spread from the picked fields over STEPS hops}."""
    Y = np.zeros((len(lab), C))
    Y[lab, yi[lab]] = 1
    out = {}
    for name, (op, _) in ops.items():
        L = Y.copy()
        for _ in range(STEPS):
            L = ALPHA * op(L)
            L[lab] = Y[lab]
        out[name] = L
    return out


def spread(ops, P, lab, yi):
    """F's probabilities smoothed over all graphs, the picked fields kept at their labels."""
    Y = np.zeros_like(P)
    Y[lab, yi[lab]] = 1
    Q = np.where(lab[:, None], Y, P)
    for _ in range(STEPS):
        M, cnt = np.zeros_like(P), np.zeros(len(P))
        for op, has in ops.values():
            M += op(Q) * has[:, None]
            cnt += has
        M = np.where(cnt[:, None] > 0, M / np.maximum(cnt, 1)[:, None], Q)
        Q = ALPHA * M + (1 - ALPHA) * P
        Q[lab] = Y[lab]
    return Q


# ---------------------------------------------------------------- inputs of the class agent
N_BASE = 6 + 4 * len(LINKS)          # inputs without the spread labels
N_SPREAD = 3 * len(GRAPHS)


def class_inputs(P, V, L, prior, budget, gid, G):
    """n x C x d inputs for every (field, class of the HUC8)."""
    n, C = P.shape
    top = P.max(1, keepdims=True)
    f = [np.full((n, C), budget / 100), P, np.log(P + 1e-4), (P >= top).astype(float),
         np.broadcast_to(top, (n, C)), np.broadcast_to(np.log(prior + 1e-3), (n, C))]
    for name in LINKS:
        v = V[name]
        tot = v.sum(1, keepdims=True)
        f += [v / np.maximum(tot, 1), np.log1p(v), np.broadcast_to(np.log1p(tot), (n, C)),
              np.broadcast_to((tot > 0).astype(float), (n, C))]
    for name in GRAPHS:
        s = L[name].sum(1, keepdims=True)
        f += [L[name] / np.maximum(s, 1e-6), np.log(L[name] + 1e-4), np.broadcast_to(np.log(s + 1e-4), (n, C))]
    oh = np.zeros((n, C, G))
    oh[:, np.arange(C), gid] = 1
    return np.concatenate([np.stack(f, 2), oh], 2).astype(np.float32)


class Scorer(torch.nn.Module):
    def __init__(self, cols, mean, std):
        super().__init__()
        self.register_buffer("cols", torch.tensor(cols))
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))
        self.net = torch.nn.Sequential(torch.nn.Linear(len(cols), 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                       torch.nn.ReLU(), torch.nn.Linear(64, 1))

    def forward(self, x, mask):
        """x: b x G x d (all inputs), mask: b x G classes of the HUC8 -> b x G log-probabilities."""
        z = self.net((x[..., self.cols] - self.mean) / self.std).squeeze(-1)
        return torch.log_softmax(z.masked_fill(~mask, -1e9), 1)


def train_scorer(X, M, Y, W, cols, epochs=20, seed=0):
    torch.manual_seed(seed)
    sub = np.random.default_rng(seed).permutation(len(X))[:200_000]
    xs = X[sub][..., cols][M[sub]]
    model = Scorer(cols, xs.mean(0), xs.std(0) + 1e-6).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, Mt, Yt, Wt = (torch.tensor(a) for a in (X, M, Y, W))
    for e in range(epochs):
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for s in range(0, len(Xt), 4096):
            b = perm[s:s + 4096]
            lp = model(Xt[b].to(DEV), Mt[b].to(DEV))
            loss = -(lp[torch.arange(len(b)), Yt[b].to(DEV)] * Wt[b].to(DEV)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if (e + 1) % 5 == 0:
            print(f"[class agent {len(cols)} inputs] epoch {e + 1}: weighted loss {tot / len(Xt):.3f}")
    return model.cpu()


def predict(model, x, mask):
    with torch.no_grad():
        out = []
        for s in range(0, len(x), 8192):
            out.append(model(torch.tensor(x[s:s + 8192]), torch.tensor(mask[s:s + 8192])).argmax(1).numpy())
        return np.concatenate(out)


# ---------------------------------------------------------------- one pick in one region
def episode(reg, pick, k, seed, budget, G):
    """Everything about the fields not picked: inputs (padded to the G classes of the state), F, spread, truth."""
    ctx, links, ops, yi, gid = reg["ctx"], reg["links"], reg["ops"], reg["yi"], reg["gid"]
    n, C = len(yi), len(gid)
    sel = np.asarray(pick(ctx, k, seed))
    lab = np.zeros(n, bool)
    lab[sel] = True
    seen, Pk = train_proba(ctx["X"], yi, sel, seed)
    P = np.zeros((n, C))
    P[:, seen] = Pk
    prior = np.bincount(yi[sel], minlength=C) / len(sel)
    V = votes(links, lab, yi, C)
    L = label_spread(ops, lab, yi, C)
    Q = spread(ops, P, lab, yi)
    rest = ~lab
    xc = class_inputs(P[rest], {m: V[m][rest] for m in V}, {m: L[m][rest] for m in L}, prior, budget, gid, G)
    x = np.zeros((rest.sum(), G, xc.shape[2]), np.float32)
    x[:, gid] = xc
    mask = np.zeros((rest.sum(), G), bool)
    mask[:, gid] = True
    return {"x": x, "mask": mask, "y": gid[yi[rest]], "F": gid[P[rest].argmax(1)], "spread": gid[Q[rest].argmax(1)]}


def weights(y):
    cnt = np.bincount(y)
    w = len(y) / (cnt[y] * (cnt > 0).sum())
    return w.astype(np.float32)


def regions(f, h8s, ti, tj, gr, graph, glob):
    for h8 in h8s:
        r = f[f.huc8 == h8]
        links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
        classes = np.unique(r.label)
        X = region_inputs(r)
        ctx = {"X": X, "fields": r.drop(columns="label").reset_index(drop=True), "extra": None, "graph": graph}
        yield h8, r, {"ctx": ctx, "links": links, "ops": operators(links, X, len(r)), "classes": classes,
                      "yi": np.searchsorted(classes, r.label.to_numpy()), "gid": np.searchsorted(glob, classes)}


def main(argv=None):
    global ALPHA, STEPS, KNN
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--picks", nargs="+", default=["random", "kmedoids", "kgcover", "clustercover", "vopt_rff"])
    a.add_argument("--train-picks", nargs="+", default=["random", "kmedoids"])
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000)
    a.add_argument("--train-min-fields", type=int, default=300)
    a.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--train-seeds", type=int, default=2)
    a.add_argument("--train-max-fields", type=int, default=1000)
    a.add_argument("--alpha", type=float, default=ALPHA)
    a.add_argument("--steps", type=int, default=STEPS)
    a.add_argument("--knn", type=int, default=KNN)
    a.add_argument("--minor-share", type=float, default=10)
    a.add_argument("--min-class-fields", type=int, default=20)
    a.add_argument("--load", action="store_true")
    a.add_argument("--name", default="combine")
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    ALPHA, STEPS, KNN = a.alpha, a.steps, a.knn
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    glob = np.unique(f.label)
    G = len(glob)
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    train = sorted(size[(size < a.min_fields) & (size >= a.train_min_fields)].index)
    print(f"{len(test)} test zones; {len(train)} training HUC8s ({int(size[train].sum())} fields); classes {list(glob)}")
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    cols = {"class agent, 1 hop": list(range(N_BASE)) + list(range(N_BASE + N_SPREAD, N_BASE + N_SPREAD + G)),
            "class agent": list(range(N_BASE + N_SPREAD + G))}

    # ---- class agents: trained on the non-test HUC8s, or the saved ones
    path = a.out / f"{a.name}_models.pt"
    if a.load:
        st = torch.load(path)
        models = {}
        for m, c in cols.items():
            models[m] = Scorer(c, np.zeros(len(c), np.float32), np.ones(len(c), np.float32))
            models[m].load_state_dict(st[m])
        trained = f"the saved models in {path.name}, not retrained"
    else:
        Xs, Ms, Ys, Ws = [], [], [], []
        t0 = time.time()
        rng = np.random.default_rng(0)
        tpicks = {p: get_pick(p) for p in a.train_picks}
        for h8, r, reg in regions(f, train, ti, tj, gr, a.graph, glob):
            for pick in tpicks.values():
                for b in a.budgets:
                    k = max(1, round(b / 100 * len(r)))
                    if k >= len(r) - 1:
                        continue
                    for s in range(100, 100 + a.train_seeds):
                        ep = episode(reg, pick, k, s, b, G)
                        w = weights(ep["y"])
                        keep = rng.permutation(len(w))[:a.train_max_fields]
                        Xs.append(ep["x"][keep]), Ms.append(ep["mask"][keep]), Ys.append(ep["y"][keep]), Ws.append(w[keep])
            print(f"[train data] huc8 {h8} ({len(r)} fields) done, {time.time() - t0:.0f} s")
        X, M, Y, W = np.concatenate(Xs), np.concatenate(Ms), np.concatenate(Ys), np.concatenate(Ws)
        del Xs, Ms
        print(f"[class agent] {len(X):,} training fields, {X.shape[2]} inputs per class")
        models = {m: train_scorer(X, M, Y, W, c) for m, c in cols.items()}
        torch.save({m: v.state_dict() for m, v in models.items()}, path)
        trained = f"{len(X):,} training fields (picks {', '.join(a.train_picks)})"
        del X, M, Y, W

    # ---- the saved network agent, if any
    agent_pol = None
    if (a.out / "agent_policy.pt").exists():
        import agent as ag
        st = torch.load(a.out / "agent_policy.pt")
        agent_pol = ag.Policy(st["mean"].shape[0], st["mean"].numpy(), st["std"].numpy())
        agent_pol.load_state_dict(st)
    methods = ["F"] + (["agent"] if agent_pol is not None else []) + ["spread", *cols]

    # ---- test zones
    picks = {p: get_pick(p) for p in a.picks}
    rows = []
    for h8, r, reg in regions(f, test, ti, tj, gr, a.graph, glob):
        yi, classes = reg["yi"], reg["classes"]
        cnt = np.bincount(yi, minlength=len(classes))
        keep = set(reg["gid"][cnt >= a.min_class_fields])
        minor = set(reg["gid"][cnt / len(yi) * 100 < a.minor_share]) & keep
        if agent_pol is not None:
            sizes = ag.link_sizes(reg["links"], len(r))
        for pname, pick in picks.items():
            for b in a.budgets:
                k = max(1, round(b / 100 * len(r)))
                for s in range(a.seeds):
                    ep = episode(reg, pick, k, s, b, G)
                    pred = {"F": ep["F"], "spread": ep["spread"]}
                    for m, model in models.items():
                        pred[m] = predict(model, ep["x"], ep["mask"])
                    if agent_pol is not None:
                        e2 = ag.episode(reg["ctx"], reg["links"], sizes, yi, len(classes), pick, k, s, b)
                        with torch.no_grad():
                            act = agent_pol(torch.tensor(e2["x"]), torch.tensor(e2["avail"])).argmax(1).numpy()
                        pred["agent"] = reg["gid"][e2["ans"][np.arange(len(act)), act]]
                    row = {"pick": pname, "huc8": h8, "budget": b, "k": k, "seed": s}
                    for m in methods:
                        fc = class_f1(ep["y"], pred[m])
                        row[f"acc|{m}"] = np.mean(pred[m] == ep["y"])
                        row[f"f1|{m}"] = macro(fc, keep)
                        row[f"minor|{m}"] = macro(fc, minor)
                        if m in ("F", "class agent"):
                            for c, v in fc.items():
                                row[f"{m}|{glob[c]}"] = v
                    rows.append(row)
            print(f"[test] huc8 {h8} {pname} done")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / f"{a.name}.csv", index=False)

    sd = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True)
    hm = sd.groupby(level=[0, 1]).mean()
    head = "| pick | budget | " + " | ".join(methods) + " |"
    rule = "|---|---:|" + "---:|" * len(methods)
    lines = [f"# Spreading over the network and the class agent, irrigation, {a.year}", "",
             f"Class agents trained on {len(train)} non-test HUC8s ({trained}); tested on the {len(test)} test zones. "
             "Same picks, budgets, seeds and model F as before; only the picked fields' labels are used in a test zone. "
             "Mean over the test HUC8s.",
             f"spread = F's probabilities smoothed over the 5 link types and the {KNN} nearest fields "
             f"(alpha {ALPHA}, {STEPS} steps). class agent = scores every class from F, the one-hop votes and the spread "
             "labels (1 hop: without the spread labels). agent = the saved network agent (agent.py).",
             f"Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out of macro-F1 and minority F1.",
             "Best value of each row in bold."]
    for title, key in [("Macro-F1", "f1"), ("Minority F1", "minor"), ("Accuracy", "acc")]:
        lines += ["", f"## {title}", "", head, rule]
        for (p, b), x in hm.iterrows():
            v = [x[f"{key}|{m}"] for m in methods]
            best = np.nanmax(v)
            lines.append(f"| {p} | {b:g}% | " + " | ".join(
                (f"**{u:.3f}**" if u == best else f"{u:.3f}") for u in v) + " |")
    lines += ["", "## Macro-F1, HUC8s where the class agent beats F and the best other method", "",
              "| pick | budget | class agent > F | class agent > " + " and > ".join(m for m in methods if m not in ("F", "class agent")) + " |",
              "|---|---:|---:|---:|"]
    others = [m for m in methods if m not in ("F", "class agent")]
    for (p, b), g in sd.groupby(level=[0, 1]):
        w1 = (g["f1|class agent"] > g["f1|F"]).sum()
        w2 = (g["f1|class agent"] > g[[f"f1|{m}" for m in others]].max(1)).sum()
        lines.append(f"| {p} | {b:g}% | {w1} of {len(g)} | {w2} of {len(g)} |")
    cls = [c for c in glob if f"F|{c}" in d.columns]
    lines += ["", "## F1 of each class: F -> class agent", "", "| pick | budget | " + " | ".join(cls) + " |",
              "|---|---:|" + "---:|" * len(cls)]
    for (p, b), x in hm.iterrows():
        lines.append(f"| {p} | {b:g}% | " + " | ".join(
            f"{x[f'F|{c}']:.3f} -> {x[f'class agent|{c}']:.3f}" if pd.notna(x[f"F|{c}"]) else "" for c in cls) + " |")
    lines += ["", "## Macro-F1 per HUC8 (F -> class agent)", "", "| pick | budget | " + " | ".join(test) + " |",
              "|---|---:|" + "---:|" * len(test)]
    for (p, b), g in sd.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        lines.append(f"| {p} | {b:g}% | " + " | ".join(
            f"{g.loc[h, 'f1|F']:.3f} -> {g.loc[h, 'f1|class agent']:.3f}" for h in test) + " |")
    (a.out / f"{a.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
