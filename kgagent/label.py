"""Step: which test fields should a person label so that the graph fixes the most predictions? (simulation)

The test split is treated as a new region. A budget of b % of its field-years gets its TRUE label "from a person"
(here: read from the data). The graph then carries these labels to the other test fields: the decision model D reads
the labels of a field's partners (adjacent rings, place of use, water right, diversion point, delivery area,
HUC12, HUC10) plus the field's AlphaEarth probabilities, and gives the class.
D is a correction ON TOP of AlphaEarth: logits = log p_AlphaEarth + correction(evidence), the correction starting
at 0, so with no labelled partner D stays close to AlphaEarth. The field's own water-right and catchment facts are
left out by default (--facts to add them): with few labels D leaned on them, and they do not transfer to the test
regions (first huc8 run: D with no test label 0.375 vs AlphaEarth 0.434, crop).

D per budget: trained on ALL training field-years (no folds), where only a random b % of the training fields'
labels may be read as partners' labels (so D learns how much to trust few labelled neighbours, as at test).
At test, every training field's label may be read too (training fields are known); test fields read only the
labels of the picked test fields. A field never reads its own label.

How to pick the fields to label (only test field-years that have a label can be picked):
  random        at random (reference)
  uncertain     lowest AlphaEarth confidence (max probability)
  huc12         the same share in every HUC12 (of the year), the least confident first in each
  connected     greedy, in 20 steps: score = own uncertainty + uncertainty of the adjacent fields not yet covered
                (uncertainty = 1 - AlphaEarth confidence); after each step the picked field's uncertainty -> 0
                and its neighbours' uncertainty is halved, so the picks spread out over uncertain areas
  adaptive      like connected, in --rounds rounds: after each round D is applied with the labels so far, and the
                next round uses D's confidence instead of AlphaEarth's (the "agent" loop: label, update, pick again)
  errors first  the fields AlphaEarth gets WRONG first (not possible in practice: an upper reference)

Evidence D reads from the labelled partners (--evidence, both by default, to compare):
  plain         per block: class shares of the labelled partners, log(1 + number), no-partner flag
  matched       plain + the same over only the labelled partners that AlphaEarth gave the SAME class as this field
                ("fields AlphaEarth called Pasture here are really Hay"): AlphaEarth's errors cluster in space, so a
                labelled neighbour's correction is the strongest evidence for this field's correction.
                AlphaEarth class of training fields: out of fold; of test fields: the kgclassify model.

Scores (macro-F1 over all labelled test field-years unless said otherwise)
  none            reference row: no test field labelled; D reads only the graph facts and training labels (D0)
  no graph        picked fields get their true label, all others keep AlphaEarth (what the labels fix directly)
  with graph      picked fields: true label; all others: D with the picked labels as partners
  unlabelled      on the NOT picked fields only: AlphaEarth, D0 (no test label), D (with the picked labels)
                  -> D - D0 is what the picked labels add through the graph
  fixed / broken  not-picked fields that the picked labels turn from wrong to right / right to wrong (D vs D0)
  net per label   (fixed - broken) / number of picked fields: extra fields corrected per field labelled
writes <work>/label.md, label.csv, label_<task>.parquet (per test field-year: AlphaEarth, confidence, and for each
strategy at the middle budget: picked (round) and D's class)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .agent import MASKS, StateBuilder, mlp
from .baselines import macro_f1
from .context import Context
from .evidence import BLOCKS, LABEL_BLOCKS, block_matrix, label_shares, matched_shares

STRATEGIES = ["random", "uncertain", "huc12", "connected", "adaptive", "errors first"]
FULL = len(MASKS) - 1


class Residual(torch.nn.Module):
    """logits = log p_AlphaEarth + correction(evidence); the correction starts at 0, so with no evidence the
    model starts as AlphaEarth and moves away only where the training data says so."""

    def __init__(self, S, C):
        super().__init__()
        self.S, self.net = S, mlp(S.dim, C)
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, idx):
        x = self.S(idx, torch.full((len(idx),), FULL, device=idx.device))
        return self.S.base[idx] + self.net(x)


def train_residual(S, rows, y, C, device, seed=0, epochs=40, patience=4, batch=8192):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    rows = torch.as_tensor(rows, device=device)
    yt = torch.as_tensor(np.array(y), device=device)
    perm = rows[torch.randperm(len(rows), generator=g, device=device)]
    nv = max(1, len(perm) // 10)
    vr, tr = perm[:nv], perm[nv:]
    M = Residual(S, C).to(device)
    opt = torch.optim.Adam(M.net.parameters(), lr=1e-3)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        M.train()
        for idx in tr[torch.randperm(len(tr), generator=g, device=device)].split(batch):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(M(idx), yt[idx]).backward()
            opt.step()
        M.eval()
        with torch.no_grad():
            v = float(torch.nn.functional.cross_entropy(M(vr), yt[vr]))
        if v < best - 1e-4:
            best, state, bad = v, {k: t.detach().clone() for k, t in M.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    M.load_state_dict(state)
    M.eval()
    return M


@torch.no_grad()
def d_prob(M, S, rows, device, batch=65536):
    M.S = S
    out = []
    for i in range(0, len(rows), batch):
        idx = torch.as_tensor(rows[i:i + batch], device=device)
        out.append(torch.softmax(M(idx), 1).cpu().numpy())
    return np.concatenate(out)


def greedy_connected(cand, u, adj, k, steps=20):
    """pick k of the candidate rows: own uncertainty + uncertainty of not-yet-covered adjacent fields."""
    u = u.copy()
    i, j = adj
    picked = np.zeros(len(u), bool)
    out = []
    for s in range(steps):
        n = (k * (s + 1)) // steps - len(out)
        if n <= 0:
            continue
        score = u + np.bincount(i, weights=u[j], minlength=len(u))
        sc = np.full(len(u), -np.inf)
        sc[cand] = score[cand]
        sc[picked] = -np.inf
        top = np.argsort(-sc, kind="stable")[:n]
        out += top.tolist()
        picked[top] = True
        nb = j[np.isin(i, top)]
        u[nb] *= 0.5
        u[top] = 0.0
    return np.array(out, dtype=np.int64)


def pick_fields(strategy, cand, k, conf, huc_key, adj, wrong, rng):
    """the k rows to label (one-shot strategies)."""
    if strategy == "random":
        return rng.choice(cand, k, replace=False)
    if strategy == "uncertain":
        return cand[np.argsort(conf[cand], kind="stable")[:k]]
    if strategy == "huc12":
        d = pd.DataFrame({"r": cand, "g": huc_key[cand], "c": conf[cand]})
        d["rel"] = d.groupby("g")["c"].rank(method="first") / d.groupby("g")["c"].transform("size")
        return d.sort_values(["rel", "c"])["r"].values[:k]
    if strategy == "connected":
        return greedy_connected(cand, 1 - conf, adj, k)
    if strategy == "errors first":
        w = cand[wrong[cand]]
        r = cand[~wrong[cand]]
        return np.r_[rng.permutation(w), rng.permutation(r)][:k]
    raise ValueError(strategy)


def run_label(work, budgets=(0.01, 0.02, 0.05, 0.1, 0.2), strategies=None, rounds=3, device=None,
              evidence=("plain", "matched"), use_facts=False, log=print):
    work = Path(work)
    strategies = strategies or STRATEGIES
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((work / "settings.json").read_text())
    tasks = [p.stem[4:] for p in sorted(work.glob("oof_*.parquet"))]
    budgets = sorted(budgets)
    mid = budgets[len(budgets) // 2]
    L = ["# Which test fields to label? (simulation on the TEST split)", "",
         f"settings: `{json.dumps(st)}`; budgets {budgets}; strategies {strategies}; adaptive rounds {rounds}; evidence {list(evidence)}; "
         f"facts blocks: {use_facts}", "",
         "A budget of b % of the test field-years gets its true label; the graph (decision model D, trained with b % "
         "of training labels visible) carries them to the other test fields. "
         "**no graph** = picked fields right, others AlphaEarth; **with graph** = picked fields right, others D. "
         "**unlabelled** = the not-picked fields only (AlphaEarth -> D). **net / label** = (fixed - broken) on "
         "not-picked fields per picked field. Strategies are described in label.py.", ""]
    rows_out, ctx, facts = [], None, {}
    for t in tasks:
        tr = pd.read_parquet(work / f"oof_{t}.parquet")
        pcols = [c for c in tr.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        te = pd.read_parquet(Path(st["pred"]) / f"pred_{t}.parquet")
        te = te[te["split"] == "test"]
        if ctx is None:
            order_tr, order_te = tr["id"].values, te["id"].values
            ids = pd.Series(np.r_[order_tr, order_te])
            years = np.r_[tr.set_index("id").loc[order_tr, "year"].values, te.set_index("id").loc[order_te, "year"].values]
            ctx = Context(Path(st["graph"]), ids, years, log)
            facts = {"water_facts": ctx.water_right(), "catchment": ctx.catchment_facts()}
            ntr, N = len(order_tr), len(ids)
            huc_key = pd.Series(ctx.huc12).astype(str).values + "|" + years.astype(str)
            nadj = np.bincount(ctx.adj[0], minlength=N)
        tr = tr.set_index("id").loc[order_tr]
        te = te.set_index("id").reindex(order_te)
        cmap = {c: i for i, c in enumerate(classes)}
        y = np.r_[tr["label"].map(cmap).fillna(-1).astype(int).values, te["label"].map(cmap).fillna(-1).astype(int).values]
        P = np.r_[tr[pcols].to_numpy(np.float32), te[pcols].to_numpy(np.float32)]
        base = np.log(np.clip(P, 1e-6, 1)).astype(np.float32)
        p0, conf = P.argmax(1), P.max(1)
        wrong = p0 != y
        rtr = np.flatnonzero(y[:ntr] >= 0)
        rte = np.arange(ntr, N)
        cand = rte[y[rte] >= 0]                           # test field-years that can be labelled and scored
        yc = y[cand]
        a0 = macro_f1(yc, p0[cand], C)
        L += [f"## {t} ({C} classes; {len(cand):,} labelled test field-years; AlphaEarth macro-F1 {a0:.3f})", "",
              "| budget | fields | evidence | strategy | no graph | with graph | gain of graph | unlabelled: aef | unlabelled: D0 | unlabelled: D | "
              "fixed | broken | net / label | picked: aef wrong | picked: conf | picked: neighbours |",
              "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        keep = pd.DataFrame({"id": order_te, "year": te["year"].values, "label": te["label"].values,
                             "pred_aef": np.array(classes, dtype=object)[p0[rte]], "conf_aef": conf[rte]})
        y_train_all = np.where(np.arange(N) < ntr, y, -1)

        def blocks(y_vis, ev):
            sh = label_shares(ctx, y_vis, C)
            use = BLOCKS if use_facts else LABEL_BLOCKS
            out = [block_matrix(b, sh, facts) for b in use]
            if ev == "matched":
                ms = matched_shares(ctx, y_vis, p0, C)
                out = [np.c_[m, block_matrix(b, ms, facts)] if b in LABEL_BLOCKS else m for b, m in zip(use, out)]
            return out

        for b, ev in [(b, ev) for b in budgets for ev in evidence]:
            k = max(1, int(round(b * len(cand))))
            # D for this budget: random b of training labels visible as partners
            vis = np.zeros(N, bool)
            vis[np.random.default_rng(int(b * 1e4)).choice(rtr, max(1, int(round(b * len(rtr)))), replace=False)] = True
            S_tr = StateBuilder(base, blocks(np.where(vis, y, -1), ev), device)
            D = train_residual(S_tr, rtr, y, C, device, seed=0)

            def apply(pick):
                y_vis = y_train_all.copy()
                y_vis[pick] = y[pick]
                S = StateBuilder(base, blocks(y_vis, ev), device, norm=S_tr.norm)
                Pr = np.zeros((N, C), np.float32)
                Pr[cand] = d_prob(D, S, cand, device)
                return Pr

            q0 = apply(np.zeros(0, np.int64)).argmax(1)          # D with no test label (graph facts + training labels)
            for s in ["none"] + list(strategies):
                rng = np.random.default_rng(1)
                if s == "none":
                    pick, rnd = np.zeros(0, np.int64), np.zeros(N, int)
                    Pr = np.eye(C, dtype=np.float32)[q0]
                elif s == "adaptive":
                    pick, rnd = np.zeros(0, np.int64), np.zeros(N, int)
                    c_now = conf.copy()
                    for r in range(1, rounds + 1):
                        n = (k * r) // rounds - len(pick)
                        left = np.setdiff1d(cand, pick)
                        u = 1 - c_now
                        u[pick] = 0.0
                        new = greedy_connected(left, u, ctx.adj, n)
                        pick = np.r_[pick, new]
                        rnd[new] = r
                        Pr = apply(pick)
                        c_now = np.where(np.isin(np.arange(N), cand), Pr.max(1), conf)
                else:
                    pick = pick_fields(s, cand, k, conf, huc_key, ctx.adj, wrong, rng)
                    rnd = np.zeros(N, int)
                    rnd[pick] = 1
                    Pr = apply(pick)
                qd = Pr.argmax(1)
                ispick = np.zeros(N, bool)
                ispick[pick] = True
                q_ng = np.where(ispick, y, p0)[cand]
                q_g = np.where(ispick, y, qd)[cand]
                un = cand[~ispick[cand]]
                fixed = int(((q0[un] != y[un]) & (qd[un] == y[un])).sum())     # by the labels: vs D without them
                broken = int(((q0[un] == y[un]) & (qd[un] != y[un])).sum())
                kk = max(len(pick), 1)
                r = {"task": t, "budget": b, "fields": k, "evidence": ev, "strategy": s,
                     "no_graph": macro_f1(yc, q_ng, C), "with_graph": macro_f1(yc, q_g, C),
                     "unl_aef": macro_f1(y[un], p0[un], C), "unl_D0": macro_f1(y[un], q0[un], C),
                     "unl_D": macro_f1(y[un], qd[un], C),
                     "fixed": fixed, "broken": broken, "net_per_label": (fixed - broken) / kk if len(pick) else np.nan,
                     "pick_aef_wrong": float(wrong[pick].mean()) if len(pick) else np.nan,
                     "pick_conf": float(conf[pick].mean()) if len(pick) else np.nan,
                     "pick_neighbours": float(nadj[pick].mean()) if len(pick) else np.nan}
                r["fields"] = len(pick)
                rows_out.append(r)
                L.append(f"| {b:.0%} | {len(pick):,} | {ev} | {s} | {r['no_graph']:.3f} | {r['with_graph']:.3f} | "
                         f"{r['with_graph'] - r['no_graph']:+.3f} | {r['unl_aef']:.3f} | {r['unl_D0']:.3f} | "
                         f"{r['unl_D']:.3f} | {fixed:,} | {broken:,} | " +
                         (f"{r['net_per_label']:+.2f} | {r['pick_aef_wrong']:.0%} | {r['pick_conf']:.2f} | "
                          f"{r['pick_neighbours']:.1f} |" if len(pick) else " | | | |"))
                log(f"[label {t}] {b:.0%} {ev} {s}: no graph {r['no_graph']:.3f}, with graph {r['with_graph']:.3f}, "
                    f"unlabelled aef {r['unl_aef']:.3f} / D0 {r['unl_D0']:.3f} / D {r['unl_D']:.3f}, net/label {r['net_per_label']:+.2f}")
                if b == mid:
                    keep[f"{s}: picked round"] = rnd[rte]
                    keep[f"{s}: D {ev}"] = np.array(classes, dtype=object)[qd[rte]]
        L.append("")
        keep.to_parquet(work / f"label_{t}.parquet", index=False)
    pd.DataFrame(rows_out).to_csv(work / "label.csv", index=False)
    (work / "label.md").write_text("\n".join(L) + "\n")
    log(f"[label] {work / 'label.md'}")
