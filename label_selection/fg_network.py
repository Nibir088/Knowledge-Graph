"""python label_selection/fg_network.py --graph GRAPH --out FOLDER [--top 3] [--picks random kmedoids] [--seeds 10]

F + G: model F (AlphaEarth) and a network model G learned in each HUC8 from its own picked labels only.
No other HUC8's labels are used (the saved agent is shown only for comparison).

F   model F as everywhere (common.py), trained on the picked fields: P_i = its class probabilities.
G   predicts a field from its NEIGHBOURS only (its own P_i is not an input, so G cannot fall back on F):
      G_i = softmax( sum_l a_l * M_l(i) + b )
      M_l(i) = mean over the field's neighbours j of type l of Pc_j, the field itself always left out;
               Pc_j = one-hot of the true label if j is picked, else P_j (F's prediction)
      l = touching, place_of_use, same_right, same_source, delivery (kg.py), map (the --map-k nearest fields
          on the map, field centroids in km); a field with no neighbour of type l gets M_l = 0
    Trained on the picked fields: min over a (one weight per link type) and b (one per class) of the
    class-weighted cross-entropy (weight of class c = 1 / its count among the picks), Adam lr 0.05,
    300 steps, weight decay 1e-3. Classes = those seen in the pick (as F).
    A picked field's neighbours are mostly fields not picked, whose P_j F never trained on.
F + G   final_i = softmax( log P_i + gamma * log G_i ); gamma = 1 fixed beforehand (F and G count equally;
        G's weight can never fall to 0). Where the neighbours disagree, G_i is near uniform and F decides.
        gamma 0.5 and 2 are reported only to show how sensitive the result is.
Agent   the saved agent (--out/agent_policy.pt, trained on the other HUC8s by agent.py), if present.
Test zones: the --top largest test zones (>= --min-fields fields). Same picks, budgets, seeds and scoring as
before (fields not picked; classes with fewer than --min-class-fields fields left out of macro-F1 and
minority F1; minority = under --minor-share % of the HUC8's fields).
Outputs in --out: fg_network.md, fg_network.csv (one row per HUC8, pick, budget, seed).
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
from agent import ACTIONS, Policy, episode, link_sizes
from common import class_f1, load_fields, macro, region_inputs, train_proba
from kg import groups, touching
from spatial_check import knn
from vote_test import LINKS, get_pick, region_links

GRAPHS = LINKS + ["map"]
GAMMAS = [0.5, 1.0, 2.0]


def neighbour_means(links, Inb, Pc):
    """{link: n x C mean of Pc over each field's neighbours of that type (field itself left out; 0 if none)}."""
    n, C = Pc.shape
    out = {}
    i, j = links["touching"]
    S, c = np.zeros((n, C)), np.zeros(n)
    np.add.at(S, i, Pc[j]), np.add.at(c, i, 1)
    out["touching"] = S / np.maximum(c, 1)[:, None]
    for name in LINKS[1:]:
        r, g = links[name]
        S, c = np.zeros((n, C)), np.zeros(n)
        if len(g):
            gs, gc = np.zeros((g.max() + 1, C)), np.bincount(g).astype(float)
            np.add.at(gs, g, Pc[r])
            np.add.at(S, r, gs[g] - Pc[r]), np.add.at(c, r, gc[g] - 1)
        out[name] = S / np.maximum(c, 1)[:, None]
    out["map"] = Pc[Inb].mean(1)
    return out


def train_g(M, sel, ys, seed):
    """M: n x L x C neighbour means; ys: class (0..C-1) of each picked field. Returns (G for all fields, a)."""
    torch.manual_seed(seed)
    Mt = torch.tensor(M, dtype=torch.float32)
    y = torch.tensor(ys)
    C = M.shape[2]
    cnt = torch.bincount(y, minlength=C).float()
    w = torch.where(cnt > 0, 1 / cnt.clamp(min=1), torch.zeros(C))
    w = w / w[y].mean()
    a = torch.zeros(M.shape[1], requires_grad=True)
    b = torch.zeros(C, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        z = (Mt[sel] * a[None, :, None]).sum(1) + b
        torch.nn.functional.cross_entropy(z, y, weight=w).backward()
        opt.step()
    with torch.no_grad():
        return torch.softmax((Mt * a[None, :, None]).sum(1) + b, 1).numpy(), a.numpy().copy()


def scores(y, p, keep, minor):
    f = class_f1(y, p)
    return macro(f, keep), macro(f, minor), float(np.mean(y == p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--top", type=int, default=3, help="the largest test zones only")
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids"])
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--min-fields", type=int, default=5000)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 2, 2.5, 5, 10, 15, 20, 25])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--map-k", type=int, default=10)
    ap.add_argument("--minor-share", type=float, default=10)
    ap.add_argument("--min-class-fields", type=int, default=20)
    a = ap.parse_args(argv)
    common.MIN_CLASS = a.min_class_fields
    a.out.mkdir(parents=True, exist_ok=True)

    f = load_fields(a.graph, a.year, a.out / f"aef_{a.year}.parquet")
    ll = pq.read_table(a.graph / "nodes" / "field.parquet", columns=["id", "year", "lon", "lat"]).to_pandas()
    ll = ll[ll.year == a.year].drop_duplicates("id")[["id", "lon", "lat"]]
    f = f.merge(ll, on="id", how="left")
    f = f[f.lon.notna() & f.lat.notna()].reset_index(drop=True)
    lat0 = np.deg2rad(f.lat.mean())
    size = f.huc8.value_counts()
    test = list(size[size >= a.min_fields].index[:a.top])                  # value_counts: largest first
    print("test zones:", ", ".join(f"{h} ({size[h]} fields)" for h in test))
    ti, tj = touching(a.graph, f.id)
    gr = groups(a.graph, f.id)
    picks = {p: get_pick(p) for p in a.picks}
    pol = None
    if (a.out / "agent_policy.pt").exists():
        st = torch.load(a.out / "agent_policy.pt")
        pol = Policy(st["mean"].shape[0], st["mean"].numpy(), st["std"].numpy())
        pol.load_state_dict(st)
    else:
        print("no agent_policy.pt in --out: the agent is left out")

    rows = []
    t0 = time.time()
    for h8 in test:
        r = f[f.huc8 == h8]
        n = len(r)
        classes = np.unique(r.label)
        C = len(classes)
        yi = np.searchsorted(classes, r.label.to_numpy())
        cnt = np.bincount(yi, minlength=C)
        keep = set(np.flatnonzero(cnt >= a.min_class_fields))
        minor = set(np.flatnonzero(cnt / n * 100 < a.minor_share)) & keep
        X = region_inputs(r)
        Pm = np.c_[r.lon * 111.32 * np.cos(lat0), r.lat * 110.57]
        Pm = Pm - Pm.mean(0)
        Inb, _ = knn(Pm, Pm, a.map_k, np.arange(n))
        links = region_links(r.index.to_numpy(), len(f), ti, tj, gr)
        sizes = link_sizes(links, n)
        ctx = {"X": X, "fields": r.drop(columns=["label", "lon", "lat"]).reset_index(drop=True), "extra": None,
               "graph": a.graph}
        for pname, pick in picks.items():
            for b in a.budgets:
                k = max(1, round(b / 100 * n))
                for s in range(a.seeds):
                    sel = np.asarray(pick(ctx, k, s))
                    rest = np.ones(n, bool)
                    rest[sel] = False
                    seen, Pk = train_proba(X, yi, sel, s)                    # F (columns = classes seen)
                    ys = np.searchsorted(seen, yi[sel])
                    Pc = Pk.astype(np.float64).copy()
                    Pc[sel] = np.eye(len(seen))[ys]
                    nm = neighbour_means(links, Inb, Pc)
                    M = np.stack([nm[g] for g in GRAPHS], 1)
                    if len(seen) > 1:
                        G, wts = train_g(M, sel, ys, s)
                    else:
                        G, wts = np.ones_like(Pk), np.zeros(len(GRAPHS))
                    lP, lG = np.log(np.clip(Pk, 1e-8, 1)), np.log(np.clip(G, 1e-8, 1))
                    preds = {"F": Pk.argmax(1), "G": G.argmax(1)}
                    for gm in GAMMAS:
                        preds[f"FG{gm:g}"] = (lP + gm * lG).argmax(1)
                    row = {"huc8": h8, "pick": pname, "budget": b, "k": k, "seed": s,
                           **{f"a_{g}": w for g, w in zip(GRAPHS, wts)}}
                    for name, p in preds.items():
                        row[f"f1_{name}"], row[f"minor_{name}"], row[f"acc_{name}"] = \
                            scores(yi[rest], seen[p][rest], keep, minor)
                    if pol is not None:
                        ep = episode(ctx, links, sizes, yi, C, lambda c_, k_, s_: sel, k, s, b)
                        with torch.no_grad():
                            act = pol(torch.tensor(ep["x"]), torch.tensor(ep["avail"])).argmax(1).numpy()
                        pa = ep["ans"][np.arange(len(act)), act]
                        row["f1_agent"], row["minor_agent"], row["acc_agent"] = scores(ep["y"], pa, keep, minor)
                    rows.append(row)
            print(f"huc8 {h8} {pname} done, {time.time() - t0:.0f} s")
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "fg_network.csv", index=False)

    names = ["F", "G", "FG1", "FG0.5", "FG2"] + (["agent"] if pol is not None else [])
    label = {"F": "F", "G": "G", "FG1": "**F + G**", "FG0.5": "F + 0.5 G", "FG2": "F + 2 G", "agent": "agent"}
    hm = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True).groupby(["pick", "budget"]).mean()
    L = [f"# F + G: AlphaEarth model + network model learned in each HUC8, irrigation, {a.year}", "",
         f"Test zones: the {len(test)} largest ({', '.join(test)}). G is trained only on the picked fields of the "
         "same HUC8 and sees only the neighbours of a field. F + G = log P + gamma log G, gamma = 1 fixed "
         "(0.5 and 2 shown for sensitivity). Agent = the saved agent (trained on other HUC8s), for comparison.",
         f"Scored on the fields not picked; mean over the HUC8s of the mean over {a.seeds} seeds.", ""]
    for metric, title in [("f1", "Macro-F1"), ("minor", "Minority F1"), ("acc", "Accuracy")]:
        L += [f"## {title}", "", "| pick | budget | " + " | ".join(label[x] for x in names) + " |",
              "|---|---:|" + "---:|" * len(names)]
        for (p, b), x in hm.iterrows():
            L.append(f"| {p} | {b:g}% | " + " | ".join(f"{x[f'{metric}_{m}']:.3f}" for m in names) + " |")
        L.append("")
    L += ["## Weights G learned for each link type (mean over HUC8s and seeds)", "",
          "| pick | budget | " + " | ".join(GRAPHS) + " |", "|---|---:|" + "---:|" * len(GRAPHS)]
    for (p, b), x in hm.iterrows():
        L.append(f"| {p} | {b:g}% | " + " | ".join(f"{x[f'a_{g}']:.2f}" for g in GRAPHS) + " |")
    sd = d.groupby(["pick", "budget", "huc8"]).mean(numeric_only=True).reset_index()
    L += ["", "## Per HUC8: macro-F1 / minority F1 (F, F + G" + (", agent" if pol is not None else "") + ")", "",
          "| HUC8 | pick | budget | F | F + G" + (" | agent" if pol is not None else "") + " |",
          "|---|---|---:|---|---" + ("|---" if pol is not None else "") + "|"]
    for _, x in sd.iterrows():
        L.append(f"| {x.huc8} | {x.pick} | {x.budget:g}% | {x.f1_F:.3f} / {x.minor_F:.3f} "
                 f"| {x.f1_FG1:.3f} / {x.minor_FG1:.3f}"
                 + (f" | {x.f1_agent:.3f} / {x.minor_agent:.3f}" if pol is not None else "") + " |")
    (a.out / "fg_network.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
