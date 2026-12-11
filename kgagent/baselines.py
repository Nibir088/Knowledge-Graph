"""Step 2b: how much can the network statistics improve the out-of-fold AlphaEarth predictions, inside TRAINING?

Every number is on training field-years, scored out of fold (learned on K-1 folds, scored on the held-out fold;
the same folds as step 1):
  aef               out-of-fold AlphaEarth prediction (step 1)
  vote_adjacent     majority TRUE label of the adjacent training fields (same year); AlphaEarth where none
  selector          per field, keep AlphaEarth or take vote_adjacent. A logistic regression learns, on the fields
                    where exactly one of the two is right, which one to trust from: AlphaEarth confidence and margin,
                    the vote's share and number of neighbours, and the two predicted classes. Vote when p > 0.5.
  stats:<block>     correction model on log p_AlphaEarth + one block of statistics (evidence.py)
  stats:none        the same model with no block (control: refitting alone; should be close to aef)
  stats:<path> 1-k  the first k hops of one path together (adjacency 1-2, 1-3; water 1-2, 1-3; area 1-2)
  stats:hop1        every first hop + delivery + facts (what the first version used)
  stats:all         all blocks together (every hop)
Correction model (--model): mlp = log p + block -> 64 -> 64 -> classes (ReLU), Adam, early stopping on a random
10% of the fit rows; lr = logistic regression. No class weighting.
A block's gain = its macro-F1 minus stats:none.
--partners pred: partners' labels as at test (evidence.fold_shares)
--partners prob: partners give only their predicted probabilities, never a label (evidence.prob_shares)
writes <work>/baselines.md, baselines.csv (with --partners pred: baselines_pred.md, baselines_pred.csv)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .context import Context
from .evidence import BLOCKS, CHAINS, HOP1, PARTNER_NOTE, block_matrix, make_shares


def f1s(y, p, C):
    out = []
    for c in range(C):
        tp = ((p == c) & (y == c)).sum()
        pr, rc = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return np.array(out)


def macro_f1(y, p, C):
    present = np.bincount(y, minlength=C) > 0
    return float(f1s(y, p, C)[present].mean())


def _standardise(X):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    return mu, sd


def fit_lr(X, y, C, l2=1e-4, device="cpu"):
    """Multinomial logistic regression, full batch L-BFGS, no class weighting."""
    mu, sd = _standardise(X)
    Xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, device=device)
    lin = nn.Linear(X.shape[1], C).to(device)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lin(Xt), yt) + l2 * (lin.weight ** 2).sum()
        loss.backward()
        return loss
    opt.step(step)
    return lambda Z: _apply(lin, Z, mu, sd, device)


def fit_mlp(X, y, C, device="cpu", seed=0, epochs=60, patience=4, batch=8192):
    """Small MLP, no class weighting; early stopping on a random 10% of the fit rows."""
    torch.manual_seed(seed)
    mu, sd = _standardise(X)
    Xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(len(Xt), generator=g, device=device)
    nv = max(1, len(Xt) // 10)
    vi, ti = perm[:nv], perm[nv:]
    m = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, C)).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        m.train()
        for idx in ti[torch.randperm(len(ti), generator=g, device=device)].split(batch):
            opt.zero_grad()
            nn.functional.cross_entropy(m(Xt[idx]), yt[idx]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = float(nn.functional.cross_entropy(m(Xt[vi]), yt[vi]))
        if v < best - 1e-4:
            best, state, bad = v, {k: t.detach().clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    m.eval()
    return lambda Z: _apply(m, Z, mu, sd, device)


def _apply(m, Z, mu, sd, device):
    with torch.no_grad():
        out = []
        for i in range(0, len(Z), 262144):
            z = torch.as_tensor((Z[i:i + 262144] - mu) / sd, dtype=torch.float32, device=device)
            out.append(torch.softmax(m(z), -1).cpu().numpy())
        return np.concatenate(out)


def selector_features(P, vote_share, n, vote, C):
    """What the selector sees for each field."""
    s = np.sort(P, 1)
    conf, margin = s[:, -1], s[:, -1] - s[:, -2]
    top_share = vote_share.max(1)
    a = np.eye(C, dtype=np.float32)[P.argmax(1)]
    v = np.eye(C, dtype=np.float32)[vote]
    return np.c_[conf, margin, top_share, np.log1p(n), P[np.arange(len(P)), vote], a, v].astype(np.float32)


def run_baselines(work, model="mlp", device=None, partners="true", log=print):
    sfx = "" if partners == "true" else f"_{partners}"
    work = Path(work)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fit = fit_mlp if model == "mlp" else lambda X, y, C, device: fit_lr(X, y, C, device=device)
    st = json.loads((work / "settings.json").read_text())
    tasks = [p.stem[4:] for p in sorted(work.glob("oof_*.parquet"))]
    L = ["# Inside training: can network statistics improve the out-of-fold AlphaEarth predictions?", "",
         f"settings: `{json.dumps(st)}`; correction model: {model} (no class weighting); partners: {partners}", "",
         PARTNER_NOTE[partners], "",
         "All numbers are on TRAINING field-years, out of fold. Labels read: true labels of OTHER training "
         "field-years of the SAME year only. selector = per field, AlphaEarth or vote_adjacent (learned which to trust). "
         "stats:<block> = correction model on log p_AlphaEarth + block; gain = macro-F1 minus stats:none. "
         "flips = predictions changed vs AlphaEarth (right = now correct, wrong = was correct before). "
         "coverage = share with at least one labelled partner / with the facts.", ""]
    rows, ctx, facts = [], None, {}
    for t in tasks:
        d = pd.read_parquet(work / f"oof_{t}.parquet")
        if ctx is None:
            ids = d["id"].reset_index(drop=True)
            ctx = Context(Path(st["graph"]), ids, d["year"].values, log)
            facts = {"water_facts": ctx.water_right(), "catchment": ctx.catchment_facts()}
            order = d["id"].values
        d = d.set_index("id").loc[order]
        pcols = [c for c in d.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        y = d["label"].map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int).values
        P = d[pcols].to_numpy(np.float32)
        fold = d["fold"].values
        ok = y >= 0
        p0 = P.argmax(1)
        # each field sees the other training fields' labels (or predicted classes), never its own
        shares = make_shares(partners, ctx, y, P, fold, C)
        base = np.log(np.clip(P, 1e-6, 1))
        res = {}

        def score(name, q, cover):
            fl = ok & (q != p0)
            r = {"task": t, "method": name, "n": int(ok.sum()), "accuracy": float((q[ok] == y[ok]).mean()),
                 "macro_f1": macro_f1(y[ok], q[ok], C), "flips": int(fl.sum()), "right": int((fl & (q == y)).sum()),
                 "wrong": int((fl & (p0 == y)).sum()), "coverage": float(cover[ok].mean())}
            rows.append(r)
            res[name] = q
            return r

        score("aef", p0, np.ones(len(y), bool))
        s, n = shares["adjacent"]
        has = n > 0
        vote = np.where(has, s.argmax(1), p0)
        score("vote_adjacent", vote, has)
        # selector: learn when to take the vote instead of AlphaEarth
        F = selector_features(P, s, n, vote, C)
        one = ok & has & (vote != p0) & ((vote == y) ^ (p0 == y))      # exactly one of the two is right
        target = (vote == y).astype(int)
        take = np.zeros(len(y), bool)
        for k in np.unique(fold):
            fr = one & (fold != k)
            hold = (fold == k) & has & (vote != p0)
            if fr.sum() > 10 and len(np.unique(target[fr])) == 2 and hold.any():
                take[hold] = fit_lr(F[fr], target[fr], 2, device=device)(F[hold])[:, 1] > 0.5
        score("selector", np.where(take, vote, p0), has)
        sets = {"none": [], **{b: [b] for b in BLOCKS}}
        for path, chain in CHAINS.items():
            for k in range(2, len(chain) + 1):
                sets[f"{path} 1-{k}"] = chain[:k]
        sets["hop1"], sets["all"] = HOP1, BLOCKS
        for name, use in sets.items():
            X = np.hstack([base] + [block_matrix(b, shares, facts) for b in use])
            lab = [b for b in use if b in shares]
            if name in ("none", "hop1", "all") or not use:
                cover = np.ones(len(y), bool)
            elif lab:
                cover = np.any([shares[b][1] > 0 for b in lab], 0)
            else:
                B = facts[use[0]]
                cover = B[:, 0] > 0 if use[0] == "water_facts" else B[:, -1] == 0
            Q = np.zeros_like(P)
            for k in np.unique(fold):
                fit_rows, hold = ok & (fold != k), fold == k
                Q[hold] = fit(X[fit_rows], y[fit_rows], C, device=device)(X[hold])
            score(f"stats:{name}", Q.argmax(1), cover)
        R = pd.DataFrame([r for r in rows if r["task"] == t]).set_index("method")
        ref = R.loc["stats:none", "macro_f1"]
        L += [f"## {t} ({C} classes, {int(ok.sum()):,} training field-years)", "",
              "| method | accuracy | macro-F1 | gain vs stats:none | flips (right / wrong) | coverage |",
              "|---|---:|---:|---:|---:|---:|"]
        for m, r in R.iterrows():
            g = f"{r['macro_f1'] - ref:+.3f}" if m.startswith("stats:") and m != "stats:none" else ""
            L.append(f"| {m} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {g} | {r['flips']:,} ({r['right']:,} / "
                     f"{r['wrong']:,}) | {r['coverage']:.1%} |")
        L += ["", "Do further hops help? macro-F1 of the correction model (gain over the line above):", "",
              "| path | hop 1 | hops 1-2 | hops 1-3 |", "|---|---:|---:|---:|"]
        for path, chain in CHAINS.items():
            v = [R.loc[f"stats:{chain[0]}", "macro_f1"]] + [R.loc[f"stats:{path} 1-{k}", "macro_f1"]
                                                           for k in range(2, len(chain) + 1)]
            cells = [f"{v[0]:.3f}"] + [f"{v[i]:.3f} ({v[i] - v[i - 1]:+.3f})" for i in range(1, len(v))]
            L.append(f"| {path} | " + " | ".join(cells + [""] * (3 - len(cells))) + " |")
        a1, aa = R.loc["stats:hop1", "macro_f1"], R.loc["stats:all", "macro_f1"]
        L.append(f"| every path | {a1:.3f} (stats:hop1) | {aa:.3f} (stats:all, {aa - a1:+.3f}) | |")
        cols = ("aef", "vote_adjacent", "selector", "stats:none", "stats:hop1", "stats:all")
        L += ["", "F1 per class:", "", "| class | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
        Fc = {m: f1s(y[ok], res[m][ok], C) for m in cols}
        for c, name in enumerate(classes):
            L.append(f"| {name} | {int((y[ok] == c).sum()):,} | " + " | ".join(f"{Fc[m][c]:.3f}" for m in cols) + " |")
        L.append("")
        log(f"[baselines {t}] macro-F1: aef {R.loc['aef', 'macro_f1']:.3f}, vote {R.loc['vote_adjacent', 'macro_f1']:.3f}, "
            f"selector {R.loc['selector', 'macro_f1']:.3f}, stats:none {ref:.3f}, stats:hop1 {R.loc['stats:hop1', 'macro_f1']:.3f}, stats:all {R.loc['stats:all', 'macro_f1']:.3f}")
    pd.DataFrame(rows).to_csv(work / f"baselines{sfx}.csv", index=False)
    (work / f"baselines{sfx}.md").write_text("\n".join(L) + "\n")
    log(f"[baselines] {work / f'baselines{sfx}.md'}")
