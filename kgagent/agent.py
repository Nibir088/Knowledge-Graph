"""Step 3: the agent. For each training field it queries blocks of network evidence one at a time, then stops
and decides the class. Everything is learned on K-1 folds and scored on the held-out fold (folds of step 1).

Episode (one field-year)
  start     the field's out-of-fold AlphaEarth probabilities; no evidence seen
  actions   query one block not yet seen (evidence.py; a query reveals that block's statistics), or STOP.
            11 blocks on 5 paths; a further hop only after the hop before it on its path:
              adjacency  adjacent > adjacent_2 > adjacent_3
              water      place_of_use > same_right > same_source
              area       huc12 > huc10
              delivery, water_facts, catchment
            So the agent also decides how far to go along each path.
  STOP      the decision model D gives the class from AlphaEarth + the blocks seen so far
  reward    w_y * [D is right] - lambda * (number of queries)
            w_y = sqrt(balanced class weight), mean 1: a right answer on a rarer class is worth a little more (macro-F1)

Decision model D
  MLP (log p_AlphaEarth + every block, a hidden block set to 0 + a 0/1 flag per block -> 128 -> 128 -> classes),
  trained with random sets of hidden blocks, so it can decide from any subset. No class weighting.

Policy (offline reinforcement learning: fitted Q-iteration)
  With the hop order there are 384 possible sets of seen blocks (states); D's answer is computed for every field
  and every state.
  Q(state, action) = expected reward of taking the action and then acting well. A network predicts Q for all 7
  actions from what the agent has seen (AlphaEarth, the seen blocks, the flags and D's current probabilities).
    iteration 0: Q(s, block b) is fitted to the reward of stopping right after b (one step ahead)
    iteration k: Q(s, b) is fitted to the reward reached by querying b and then following the policy of Q_{k-1};
                 Q(s, STOP) to the reward of stopping now
  The agent then starts with nothing seen and takes argmax_a Q until STOP (or every block is seen).
  One policy per lambda (--lambdas): lambda = 0 queries whenever it helps at all; larger lambda queries less.

--partners pred: partners' labels as at test (evidence.fold_shares)
--partners prob: partners give only their predicted probabilities, never a label (evidence.prob_shares); outputs get the suffix _pred
writes <work>/agent.md, agent.csv, agent_<task>.parquet (held-out prediction and the query sequence per lambda)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .baselines import f1s, macro_f1
from .context import Context
from .evidence import BLOCKS, PARTNER_NOTE, PREREQ, block_matrix, make_shares

K_BLOCKS = len(BLOCKS)
STOP = K_BLOCKS


def _states():
    """every set of seen blocks that respects the hop order (as bit masks), its bits, and the transitions."""
    pre = [BLOCKS.index(PREREQ[b]) if b in PREREQ else -1 for b in BLOCKS]
    masks = [m for m in range(2 ** K_BLOCKS)
             if all(not (m >> b) & 1 or pre[b] < 0 or (m >> pre[b]) & 1 for b in range(K_BLOCKS))]
    index = {m: i for i, m in enumerate(masks)}
    bits = ((np.array(masks)[:, None] >> np.arange(K_BLOCKS)) & 1).astype(np.float32)
    nxt = np.full((len(masks), K_BLOCKS), -1, np.int64)       # state after querying block b (-1: not allowed)
    for i, m in enumerate(masks):
        for b in range(K_BLOCKS):
            if not (m >> b) & 1 and (m | 1 << b) in index:
                nxt[i, b] = index[m | 1 << b]
    return np.array(masks), bits, nxt


MASKS, BITS, NEXT = _states()       # state 0 = nothing seen; the last state = everything seen
NQ = BITS.sum(1)


class StateBuilder:
    """What the agent / D sees for rows `idx` under seen-block masks `m` (ints)."""

    def __init__(self, base, blocks, device, norm=None):
        """norm = (mean, sd) of the blocks to reuse (test: the training values); default: from these blocks."""
        self.base = torch.as_tensor(base, device=device)
        B = np.hstack(blocks).astype(np.float32)
        mu, sd = norm if norm is not None else (B.mean(0), B.std(0) + 1e-6)
        self.norm = (mu, sd)
        self.B = torch.as_tensor((B - mu) / sd, device=device)
        self.col = torch.as_tensor(np.concatenate([np.full(b.shape[1], k) for k, b in enumerate(blocks)]), device=device)
        self.bits = torch.as_tensor(BITS, device=device)
        self.dim = base.shape[1] + B.shape[1] + K_BLOCKS

    def __call__(self, idx, m):
        f = self.bits[m]                                   # n x 6 flags
        return torch.cat([self.base[idx], self.B[idx] * f[:, self.col], f], 1)


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def train_D(S, rows, y, C, device, seed=0, epochs=40, patience=4, batch=8192):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    rows = torch.as_tensor(rows, device=device)
    yt = torch.as_tensor(np.array(y), device=device)
    perm = rows[torch.randperm(len(rows), generator=g, device=device)]
    nv = max(1, len(perm) // 10)
    vr, tr = perm[:nv], perm[nv:]
    vm = torch.randint(0, len(MASKS), (nv,), generator=g, device=device)      # random states
    D = mlp(S.dim, C).to(device)
    opt = torch.optim.Adam(D.parameters(), lr=1e-3)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        D.train()
        for idx in tr[torch.randperm(len(tr), generator=g, device=device)].split(batch):
            m = torch.randint(0, len(MASKS), (len(idx),), generator=g, device=device)
            opt.zero_grad()
            nn.functional.cross_entropy(D(S(idx, m)), yt[idx]).backward()
            opt.step()
        D.eval()
        with torch.no_grad():
            v = float(nn.functional.cross_entropy(D(S(vr, vm)), yt[vr]))
        if v < best - 1e-4:
            best, state, bad = v, {k: t.detach().clone() for k, t in D.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    D.load_state_dict(state)
    D.eval()
    return D


@torch.no_grad()
def d_table(D, S, rows, device, batch=65536):
    """D's predicted class for every row x every state."""
    n = len(rows)
    pred = np.zeros((n, len(MASKS)), np.int16)
    for m in range(len(MASKS)):
        for i in range(0, n, batch):
            idx = torch.as_tensor(rows[i:i + batch], device=device)
            pred[i:i + batch, m] = D(S(idx, torch.full((len(idx),), int(m), device=device))).argmax(1).cpu().numpy()
    return pred


class QNet(nn.Module):
    def __init__(self, S, D, C):
        super().__init__()
        self.S, self.D = S, D
        self.net = mlp(S.dim + C, K_BLOCKS + 1)

    def forward(self, idx, m):
        x = self.S(idx, m)
        with torch.no_grad():
            p = torch.softmax(self.D(x), -1)
        return self.net(torch.cat([x, p], 1))


_NEXT = {}


def next_t(device):
    if str(device) not in _NEXT:
        _NEXT[str(device)] = torch.as_tensor(NEXT, device=device)
    return _NEXT[str(device)]


def valid_actions(s, device):
    """n x (K+1): True where the action is allowed (a block allowed from state s, or STOP)."""
    return torch.cat([next_t(device)[s] >= 0, torch.ones(len(s), 1, dtype=torch.bool, device=device)], 1)


def step(s, a, device):
    """state after action a (STOP or a not-allowed block: unchanged)."""
    nx = next_t(device)[s, a.clamp(max=K_BLOCKS - 1)]
    return torch.where((a != STOP) & (nx >= 0), nx, s)


@torch.no_grad()
def follow(Q, idx, s):
    """Run the greedy policy of Q from state s until STOP (or nothing left to query). Returns the final state."""
    if Q is None:
        return s
    device = s.device
    active = valid_actions(s, device)[:, :K_BLOCKS].any(1)
    for _ in range(K_BLOCKS):
        if not active.any():
            break
        a = Q(idx, s).masked_fill(~valid_actions(s, device), -1e9).argmax(1)
        go = active & (a != STOP)
        s = torch.where(go, step(s, a, device), s)
        active = go & valid_actions(s, device)[:, :K_BLOCKS].any(1)
    return s


def train_Q(S, D, C, rows, tab, y, w, lam, device, iters=3, epochs=3, seed=0, batch=4096):
    """Fitted Q-iteration with rollout targets. Reward of stopping in state s for local row j:
    w[y_j] * [tab[j, s] == y_j] - lam * (blocks seen in s).
    Q_k(s, b) is fitted to the reward reached by querying b and then following the policy of Q_{k-1}
    (Q_0: stop right after b); Q_k(s, STOP) to the reward of stopping now. Using the reward actually reached,
    not max of Q_{k-1}, avoids the upward bias of taking a max over noisy estimates."""
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    tab_t = torch.as_tensor(tab, device=device)
    y_t = torch.as_tensor(np.array(y), device=device)
    wy = torch.as_tensor(np.asarray(w, np.float32), device=device)[y_t]
    nq = torch.as_tensor(NQ, device=device)
    rows_t = torch.as_tensor(rows, device=device)
    n = len(rows)

    def reward(j, s):
        return (tab_t[j, s] == y_t[j]).float() * wy[j] - lam * nq[s]

    prev = None
    for it in range(iters):
        Q = QNet(S, D, C).to(device)
        opt = torch.optim.Adam(Q.net.parameters(), lr=1e-3)
        for _ in range(epochs):
            for j in torch.randperm(n, generator=g, device=device).split(batch):
                s = torch.randint(0, len(MASKS), (len(j),), generator=g, device=device)
                idx = rows_t[j]
                ok = valid_actions(s, device)
                tgt = torch.zeros(len(j), K_BLOCKS + 1, device=device)
                tgt[:, STOP] = reward(j, s)
                # every block at once: K copies of the batch
                jj, ii = j.repeat(K_BLOCKS), idx.repeat(K_BLOCKS)
                bb = torch.arange(K_BLOCKS, device=device).repeat_interleave(len(j))
                s2 = step(s.repeat(K_BLOCKS), bb, device)
                tgt[:, :K_BLOCKS] = reward(jj, follow(prev, ii, s2)).view(K_BLOCKS, len(j)).T
                opt.zero_grad()
                out = Q(idx, s)
                loss = ((out - tgt) ** 2 * ok).sum() / ok.sum()
                loss.backward()
                opt.step()
        Q.eval()
        prev = Q
    return prev


@torch.no_grad()
def rollout(Q, rows, device, batch=65536):
    """Run the policy from 'nothing seen'. Returns the final state and the query order per row."""
    n = len(rows)
    final = np.zeros(n, np.int64)
    order = np.full((n, K_BLOCKS), -1, np.int8)
    for i in range(0, n, batch):
        idx = torch.as_tensor(rows[i:i + batch], device=device)
        s = torch.zeros(len(idx), dtype=torch.long, device=device)
        active = torch.ones(len(idx), dtype=torch.bool, device=device)
        sub = order[i:i + batch]
        for k in range(K_BLOCKS):
            q = Q(idx, s).masked_fill(~valid_actions(s, device), -1e9)
            a = q.argmax(1)
            go = active & (a != STOP)
            g = go.cpu().numpy()
            sub[g, k] = a[go].cpu().numpy()
            s = torch.where(go, step(s, a, device), s)
            active = go & valid_actions(s, device)[:, :K_BLOCKS].any(1)
            if not active.any():
                break
        final[i:i + batch] = s.cpu().numpy()
    return final, order


def trace_text(order_row):
    return ">".join(BLOCKS[k] for k in order_row if k >= 0) or "(none)"


def run_agent(work, lambdas=(0.0, 0.01, 0.05), device=None, partners="true", log=print):
    sfx = "" if partners == "true" else f"_{partners}"
    work = Path(work)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((work / "settings.json").read_text())
    tasks = [p.stem[4:] for p in sorted(work.glob("oof_*.parquet"))]
    base_csv = pd.read_csv(work / f"baselines{sfx}.csv") if (work / f"baselines{sfx}.csv").exists() else None
    L = ["# The agent: query network evidence one block at a time, then decide", "",
         f"settings: `{json.dumps(st)}`; lambdas {list(lambdas)}; partners: {partners}", "", PARTNER_NOTE[partners], "",
         "Training field-years, out of fold (learned on 4 folds, scored on the 5th). Labels read: true labels of OTHER "
         "training field-years of the SAME year only. queries / field = blocks the agent looked at; "
         "flips = predictions changed vs AlphaEarth (right = now correct, wrong = was correct before). "
         "D(none) / D(all) = the decision model with no block / every block (no agent).", ""]
    rows_out, ctx, facts = [], None, {}
    for t in tasks:
        d = pd.read_parquet(work / f"oof_{t}.parquet")
        if ctx is None:
            ctx = Context(Path(st["graph"]), d["id"].reset_index(drop=True), d["year"].values, log)
            facts = {"water_facts": ctx.water_right(), "catchment": ctx.catchment_facts()}
            order_ids = d["id"].values
        d = d.set_index("id").loc[order_ids]
        pcols = [c for c in d.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        y = d["label"].map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int).values
        P = d[pcols].to_numpy(np.float32)
        fold = d["fold"].values
        ok = y >= 0
        shares = make_shares(partners, ctx, y, P, fold, C)
        blocks = [block_matrix(b, shares, facts) for b in BLOCKS]
        S = StateBuilder(np.log(np.clip(P, 1e-6, 1)).astype(np.float32), blocks, device)
        p0 = P.argmax(1)
        N = len(y)
        res = {"D(none)": np.zeros(N, int), "D(all)": np.zeros(N, int)}
        for lam in lambdas:
            res[lam] = (np.zeros(N, int), np.zeros(N, np.int64), np.full((N, K_BLOCKS), -1, np.int8))
        for k in np.unique(fold):
            fit_rows = np.flatnonzero(ok & (fold != k))
            hold = np.flatnonzero(fold == k)
            D = train_D(S, fit_rows, y, C, device, seed=int(k))
            tab_fit = d_table(D, S, fit_rows, device)
            tab_hold = d_table(D, S, hold, device)
            res["D(none)"][hold] = tab_hold[:, 0]
            res["D(all)"][hold] = tab_hold[:, -1]
            cnt = np.bincount(y[fit_rows], minlength=C).astype(float)
            w = np.sqrt(cnt.sum() / (C * np.maximum(cnt, 1)))
            w = w / (w[y[fit_rows]].mean())
            for lam in lambdas:
                Qn = train_Q(S, D, C, fit_rows, tab_fit, y[fit_rows], w, lam, device, seed=int(k))
                final, order = rollout(Qn, hold, device)
                res[lam][0][hold] = tab_hold[np.arange(len(hold)), final]
                res[lam][1][hold] = final
                res[lam][2][hold] = order
            log(f"[agent {t}] fold {k} done")
        L += [f"## {t} ({C} classes, {int(ok.sum()):,} training field-years)", "",
              "| method | accuracy | macro-F1 | queries / field | flips (right / wrong) |", "|---|---:|---:|---:|---:|"]

        def line(name, q, nq=None):
            fl = ok & (q != p0)
            r = {"task": t, "method": name, "accuracy": float((q[ok] == y[ok]).mean()), "macro_f1": macro_f1(y[ok], q[ok], C),
                 "queries": float(nq[ok].mean()) if nq is not None else np.nan, "flips": int(fl.sum()),
                 "right": int((fl & (q == y)).sum()), "wrong": int((fl & (p0 == y)).sum())}
            rows_out.append(r)
            qtxt = f"{r['queries']:.2f}" if nq is not None else ""
            L.append(f"| {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {qtxt} | {r['flips']:,} ({r['right']:,} / {r['wrong']:,}) |")

        line("aef", p0, np.zeros(N))
        if base_csv is not None:
            for m in ("selector", "stats:adjacent", "stats:hop1", "stats:all"):
                b = base_csv[(base_csv["task"] == t) & (base_csv["method"] == m)]
                if len(b):
                    b = b.iloc[0]
                    L.append(f"| baseline {m} | {b['accuracy']:.3f} | {b['macro_f1']:.3f} | | {int(b['flips']):,} "
                             f"({int(b['right']):,} / {int(b['wrong']):,}) |")
        line("D(none)", res["D(none)"], np.zeros(N))
        line("D(all)", res["D(all)"], np.full(N, K_BLOCKS, float))
        for lam in lambdas:
            line(f"agent lambda={lam}", res[lam][0], BITS[res[lam][1]].sum(1))
        L += ["", "share of fields that query each block:", "",
              "| lambda | " + " | ".join(BLOCKS) + " | no query |", "|---|" + "---:|" * (K_BLOCKS + 1)]
        for lam in lambdas:
            Bm = BITS[res[lam][1]][ok]
            L.append(f"| {lam} | " + " | ".join(f"{v:.1%}" for v in Bm.mean(0)) + f" | {(Bm.sum(1) == 0).mean():.1%} |")
        lam_show = lambdas[len(lambdas) // 2]
        q = res[lam_show][0]
        Fc = {"aef": f1s(y[ok], p0[ok], C), "D(all)": f1s(y[ok], res["D(all)"][ok], C), "agent": f1s(y[ok], q[ok], C)}
        L += ["", f"F1 per class (agent lambda={lam_show}):", "", "| class | n | aef | D(all) | agent |", "|---|---:|---:|---:|---:|"]
        for c, name in enumerate(classes):
            L.append(f"| {name} | {int((y[ok] == c).sum()):,} | {Fc['aef'][c]:.3f} | {Fc['D(all)'][c]:.3f} | {Fc['agent'][c]:.3f} |")
        # examples of the agent's reasoning: fields it changed to the right class
        ex = np.flatnonzero(ok & (q != p0) & (q == y))
        ex = np.random.default_rng(0).choice(ex, min(8, len(ex)), replace=False) if len(ex) else []
        s_adj, n_adj = shares["adjacent"]
        L += ["", f"examples (agent lambda={lam_show}, changed to the right class):", ""]
        for i in ex:
            top = s_adj[i].argmax()
            L.append(f"- {order_ids[i]}: AlphaEarth {classes[p0[i]]} ({P[i].max():.2f}); queried {trace_text(res[lam_show][2][i])}; "
                     f"adjacent: {int(n_adj[i])} {'partners, mean predicted' if partners == 'prob' else 'labelled,'} {s_adj[i][top]:.0%} {classes[top]} -> {classes[q[i]]} (true {classes[y[i]]})")
        L.append("")
        out = pd.DataFrame({"id": order_ids, "year": d["year"].values, "fold": fold, "label": d["label"].values,
                            "pred_aef": np.array(classes, dtype=object)[p0]})
        for lam in lambdas:
            out[f"pred_l{lam}"] = np.array(classes, dtype=object)[res[lam][0]]
            out[f"queries_l{lam}"] = [trace_text(o) for o in res[lam][2]]
        out.to_parquet(work / f"agent{sfx}_{t}.parquet", index=False)
        log(f"[agent {t}] " + ", ".join(f"lambda {lam}: macro-F1 {macro_f1(y[ok], res[lam][0][ok], C):.3f}, "
                                        f"{BITS[res[lam][1]][ok].sum(1).mean():.2f} queries" for lam in lambdas))
    pd.DataFrame(rows_out).to_csv(work / f"agent{sfx}.csv", index=False)
    (work / f"agent{sfx}.md").write_text("\n".join(L) + "\n")
    log(f"[agent] {work / f'agent{sfx}.md'}")
