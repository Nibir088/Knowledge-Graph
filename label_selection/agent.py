"""python label_selection/agent.py --graph GRAPH --out FOLDER [--picks random kmedoids kgcover]
       [--load] [--name agent] [--year 2023] [--min-fields 5000] [--train-min-fields 300] [--budgets 1 2 2.5 5 10 15 20 25]
       [--seeds 10] [--train-seeds 3] [--minor-share 10]

Network agent: for each field not picked, choose whom to trust (one decision per field = contextual bandit).
Actions (6)
  F             model F's prediction (AlphaEarth + crop, trained on the picked fields; always available)
  touching, place_of_use, same_right, same_source, delivery
                the vote of that link type (most common label among the linked picked fields, see vote_test.py);
                only available when that link reaches the field
What the agent sees for a field (no hidden label is used)
  budget; F's top probability, margin between its top two classes, share of F's class among the picked fields;
  for each link type: reached or not, number of votes, agreement (share of the top label), whether the vote
  equals F's class, F's probability of the vote's class, share of the vote's class among the picked fields,
  size of the link (touching neighbours, or mean size of the field's groups of that type).
Reward
  1 / (share of the field's true class among the fields not picked) if the chosen answer is right, else 0
  (scaled to mean 1): a right rare-class answer is worth more, as in macro-F1.
  The reward of every action is known, so the policy is trained on the expected reward directly
  (full-information bandit): loss = - sum over actions of policy(action) x reward(action).
Policy
  small network: features -> 64 -> 64 -> 6 (ReLU), unavailable actions masked; Adam lr 1e-3, 30 epochs.
Training data
  the HUC8s that are NOT test zones, with at least --train-min-fields fields (their labels are allowed for training).
  In each: the same picks (random, kmedoids, kgcover), the same budgets, seeds 100 .. 100 + train-seeds - 1.
  The test zones' labels are never used for training; at test time only their picked fields' labels are used,
  exactly as for F.
Test
  the test zones, same picks, budgets and seeds 0 .. seeds-1 as before. Compared with F alone and F + vote
  (best link, as in vote_test.py), and with the best possible choice (an action that is right whenever any is:
  the room any chooser has).
Outputs in --out: agent.md, agent.csv, agent_policy.pt
--load: no training; use the agent saved in --out/agent_policy.pt (to test new picks with the same agent).
--name: output names (<name>.md, <name>.csv); default agent.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import common
from common import class_f1, load_fields, macro, region_inputs, train_proba
from kg import groups, touching
from vote_test import LINKS, get_pick, region_links, votes

ACTIONS = ["F"] + LINKS


def link_sizes(links, n):
    """Per field and link type: log(1 + touching neighbours or mean size of the field's groups)."""
    out = []
    i, _ = links["touching"]
    out.append(np.bincount(i, minlength=n))
    for name in LINKS[1:]:
        r, g = links[name]
        if len(g) == 0:
            out.append(np.zeros(n))
            continue
        gs = np.bincount(g)[g]
        tot, cnt = np.bincount(r, gs, minlength=n), np.bincount(r, minlength=n)
        out.append(np.where(cnt > 0, tot / np.maximum(cnt, 1), 0))
    return np.log1p(np.stack(out, 1))


def episode(ctx, links, sizes, yi, C, pick, k, seed, budget):
    """One pick in one region: features, answers of each action and truth for the fields not picked."""
    n = len(yi)
    sel = np.asarray(pick(ctx, k, seed))
    lab = np.zeros(n, bool)
    lab[sel] = True
    seen, Pk = train_proba(ctx["X"], yi, sel, seed)
    P = np.zeros((n, C), dtype=np.float32)
    P[:, seen] = Pk
    pf = P.argmax(1)
    tie = np.zeros((n, C))
    tie[np.arange(n), pf] = 1e-3
    prior = np.bincount(yi[sel], minlength=C) / k
    V = votes(links, lab, yi, C)
    srt = np.sort(P, 1)
    feats = [np.full(n, budget / 100), srt[:, -1], srt[:, -1] - (srt[:, -2] if C > 1 else 0),
             np.log(prior[pf] + 1e-3)]
    ans = [pf]
    avail = [np.ones(n, bool)]
    for li, name in enumerate(LINKS):
        v = V[name]
        tot = v.sum(1)
        reach = tot > 0
        vc = (v + tie).argmax(1)
        feats += [reach.astype(float), np.log1p(tot), np.where(reach, v.max(1) / np.maximum(tot, 1), 0),
                  (reach & (vc == pf)).astype(float), np.where(reach, P[np.arange(n), vc], 0),
                  np.where(reach, np.log(prior[vc] + 1e-3), 0), sizes[:, li]]
        ans.append(vc)
        avail.append(reach)
    best = np.full(n, -1)                                      # best link vote, as in vote_test.py
    for li in reversed(range(len(LINKS))):
        best[avail[li + 1]] = ans[li + 1][avail[li + 1]]
    rest = ~lab
    return {"x": np.stack(feats, 1)[rest].astype(np.float32), "ans": np.stack(ans, 1)[rest],
            "avail": np.stack(avail, 1)[rest], "y": yi[rest], "f": pf[rest],
            "fv": np.where(best >= 0, best, pf)[rest]}


def reward(ep, C):
    """Class-weighted reward of every action: 1 / share of the true class if right (mean weight 1)."""
    cnt = np.bincount(ep["y"], minlength=C).astype(float)
    w = np.where(cnt > 0, len(ep["y"]) / (np.maximum(cnt, 1) * (cnt > 0).sum()), 0)[ep["y"]]
    return ((ep["ans"] == ep["y"][:, None]) & ep["avail"]) * w[:, None]


class Policy(torch.nn.Module):
    def __init__(self, d, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))
        self.net = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                       torch.nn.ReLU(), torch.nn.Linear(64, len(ACTIONS)))

    def forward(self, x, avail):
        z = self.net((x - self.mean) / self.std)
        return torch.softmax(z.masked_fill(~avail, -1e9), 1)


def train_policy(X, A, R, epochs=30, seed=0):
    torch.manual_seed(seed)
    mean, std = X.mean(0), X.std(0) + 1e-6
    pol = Policy(X.shape[1], mean, std)
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    Xt, At, Rt = torch.tensor(X), torch.tensor(A), torch.tensor(R, dtype=torch.float32)
    for e in range(epochs):
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for s in range(0, len(Xt), 4096):
            b = perm[s:s + 4096]
            loss = -(pol(Xt[b], At[b]) * Rt[b]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += -loss.item() * len(b)
        if (e + 1) % 10 == 0:
            print(f"[agent] epoch {e + 1}: mean expected reward {tot / len(Xt):.3f}")
    return pol


def regions(f, h8s, ti, tj, gr, graph):
    for h8 in h8s:
        r = f[f.huc8 == h8]
        links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
        classes = np.unique(r.label)
        ctx = {"X": region_inputs(r), "fields": r.drop(columns="label").reset_index(drop=True), "extra": None,
               "graph": graph}
        yield h8, r, links, link_sizes(links, len(r)), classes, np.searchsorted(classes, r.label.to_numpy()), ctx


def train_agent(f, train, ti, tj, gr, a, picks):
    Xs, As, Rs = [], [], []
    t0 = time.time()
    for h8, r, links, sizes, classes, yi, ctx in regions(f, train, ti, tj, gr, a.graph):
        for pick in picks.values():
            for b in a.budgets:
                k = max(1, round(b / 100 * len(r)))
                if k >= len(r) - 1:
                    continue
                for s in range(100, 100 + a.train_seeds):
                    ep = episode(ctx, links, sizes, yi, len(classes), pick, k, s, b)
                    Xs.append(ep["x"]), As.append(ep["avail"]), Rs.append(reward(ep, len(classes)))
        print(f"[train data] huc8 {h8} ({len(r)} fields) done, {time.time() - t0:.0f} s")
    X, A, R = np.concatenate(Xs), np.concatenate(As), np.concatenate(Rs)
    print(f"[agent] {len(X):,} training decisions")
    return train_policy(X, A, R), len(X)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--graph", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--picks", nargs="+", default=["random", "kmedoids", "kgcover"])
    a.add_argument("--year", type=int, default=2023)
    a.add_argument("--min-fields", type=int, default=5000)
    a.add_argument("--train-min-fields", type=int, default=300)
    a.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    a.add_argument("--seeds", type=int, default=10)
    a.add_argument("--train-seeds", type=int, default=3)
    a.add_argument("--minor-share", type=float, default=10)
    a.add_argument("--min-class-fields", type=int, default=20)
    a.add_argument("--load", action="store_true")
    a.add_argument("--name", default="agent")
    a = a.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    size = f.huc8.value_counts()
    test = sorted(size[size >= a.min_fields].index)
    train = sorted(size[(size < a.min_fields) & (size >= a.train_min_fields)].index)
    print(f"{len(test)} test zones; {len(train)} training HUC8s ({int(size[train].sum())} fields)")
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    picks = {p: get_pick(p) for p in a.picks}

    # ---- the agent: trained on the non-test HUC8s, or the saved one
    if a.load:
        st = torch.load(a.out / "agent_policy.pt")
        pol = Policy(st["mean"].shape[0], st["mean"].numpy(), st["std"].numpy())
        pol.load_state_dict(st)
        trained = "the saved agent in agent_policy.pt, not retrained; picks not in its training run are new to it"
    else:
        pol, n = train_agent(f, train, ti, tj, gr, a, picks)
        torch.save(pol.state_dict(), a.out / "agent_policy.pt")
        trained = f"{n:,} decisions"

    # ---- test zones
    rows = []
    for h8, r, links, sizes, classes, yi, ctx in regions(f, test, ti, tj, gr, a.graph):
        share = np.bincount(yi, minlength=len(classes)) / len(yi) * 100
        keep = set(np.flatnonzero(np.bincount(yi, minlength=len(classes)) >= a.min_class_fields))
        minor = set(np.flatnonzero(share < a.minor_share)) & keep
        for pname, pick in picks.items():
            for b in a.budgets:
                k = max(1, round(b / 100 * len(r)))
                for s in range(a.seeds):
                    ep = episode(ctx, links, sizes, yi, len(classes), pick, k, s, b)
                    with torch.no_grad():
                        act = pol(torch.tensor(ep["x"]), torch.tensor(ep["avail"])).argmax(1).numpy()
                    pa = ep["ans"][np.arange(len(act)), act]
                    right = (ep["ans"] == ep["y"][:, None]) & ep["avail"]
                    po = np.where(right.any(1), ep["y"], ep["f"])           # best possible choice
                    row = {"pick": pname, "huc8": h8, "budget": b, "k": k, "seed": s}
                    for name, p in [("F", ep["f"]), ("F_vote", ep["fv"]), ("agent", pa), ("best_choice", po)]:
                        fc = class_f1(ep["y"], p)
                        row[f"acc_{name}"] = np.mean(p == ep["y"])
                        row[f"f1_{name}"] = macro(fc, keep)
                        row[f"minor_{name}"] = macro(fc, minor)
                        if name in ("F", "agent"):
                            for c, v in fc.items():
                                row[f"{name}|{classes[c]}"] = v
                    for ai, an in enumerate(ACTIONS):
                        row[f"chose_{an}"] = np.mean(act == ai)
                    rows.append(row)
            print(f"[test] huc8 {h8} {pname} done")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / f"{a.name}.csv", index=False)

    hm = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True).groupby(["pick", "budget"]).mean()
    sd = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True)
    lines = [f"# Network agent, irrigation, {a.year}", "",
             f"Trained on {len(train)} non-test HUC8s ({trained}); tested on the {len(test)} test zones. "
             "Same picks, budgets, seeds and model F as before. Mean over the test HUC8s.",
             "Best choice = right whenever F or any reached link vote is right (the room any chooser has).",
             f"Classes with fewer than {a.min_class_fields} fields in the HUC8 are left out of macro-F1 and minority F1.", "",
             "## Macro-F1", "", "| pick | budget | F | F + vote | agent | best choice | agent better than F in |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for (p, b), x in hm.iterrows():
        wins = (sd.loc[(p, b)].f1_agent > sd.loc[(p, b)].f1_F).sum()
        lines.append(f"| {p} | {b:g}% | {x.f1_F:.3f} | {x.f1_F_vote:.3f} | **{x.f1_agent:.3f}** | {x.f1_best_choice:.3f} "
                     f"| {wins} of {len(test)} HUC8 |")
    lines += ["", "## Minority F1 and accuracy", "",
              "| pick | budget | minority F | minority F + vote | minority agent | accuracy F | accuracy F + vote | accuracy agent |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (p, b), x in hm.iterrows():
        lines.append(f"| {p} | {b:g}% | {x.minor_F:.3f} | {x.minor_F_vote:.3f} | {x.minor_agent:.3f} "
                     f"| {x.acc_F:.3f} | {x.acc_F_vote:.3f} | {x.acc_agent:.3f} |")
    cls = sorted(c[2:] for c in d.columns if c.startswith("F|"))
    lines += ["", "## F1 of each class: F -> agent", "", "| pick | budget | " + " | ".join(cls) + " |",
              "|---|---:|" + "---:|" * len(cls)]
    for (p, b), x in hm.iterrows():
        lines.append(f"| {p} | {b:g}% | " + " | ".join(
            f"{x[f'F|{c}']:.3f} -> {x[f'agent|{c}']:.3f}" if pd.notna(x[f"F|{c}"]) else "" for c in cls) + " |")
    lines += ["", "## Whom the agent trusted (share of fields)", "", "| pick | budget | " + " | ".join(ACTIONS) + " |",
              "|---|---:|" + "---:|" * len(ACTIONS)]
    for (p, b), x in hm.iterrows():
        lines.append(f"| {p} | {b:g}% | " + " | ".join(f"{x[f'chose_{an}']:.2f}" for an in ACTIONS) + " |")
    lines += ["", "## Macro-F1 per HUC8 (F -> agent)", "", "| pick | budget | " + " | ".join(test) + " |",
              "|---|---:|" + "---:|" * len(test)]
    for (p, b), g in sd.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        lines.append(f"| {p} | {b:g}% | " + " | ".join(
            f"{g.loc[h, 'f1_F']:.3f} -> {g.loc[h, 'f1_agent']:.3f}" for h in test) + " |")
    (a.out / f"{a.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
