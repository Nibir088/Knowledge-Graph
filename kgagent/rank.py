"""Step rank: active learning over the knowledge graph. Rank every field of a NEW region (the test split) by how much
labelling it would help the predictions of the OTHER fields; then label the top k and measure the gain.
Tasks: fallow (LU_Group) and irrigation (IRR_Method). One visit to a field gives both labels, so there is ONE ranking.

What is known for every field (no label of this year), all read from the knowledge graph except AlphaEarth:
  AlphaEarth probabilities (training fields: out of fold; test fields: the kgclassify model)
  yearly water and weather of this year and earlier years (netfeat groups, --groups; default supply_year, climate,
  season): catchment precipitation (water year, growing season), growing-season temperature and reference ET as
  ratio / anomaly to the catchment's normal, this year and the 2 years before; SNOTEL snow and precipitation,
  reservoir storage, stream flow of the year; the field's own monthly ET and NDVI this year and its ET / NDVI peak
  in earlier years (Field nodes, attach_yearly.py)
  crop HISTORY: the crop (CropGroup) of the same field in every EARLIER year (previous_year edges, followed back to
  the first year): last year's crop, share of each crop over the earlier years, number of earlier years
  (first year: no history -> "unknown"). This year's crop is never used: it gives the answer away (crop Fallow/Idle
  = LU Idle/Fallow, and every Dry Crop field is Dry Ag).

1. Predictor D (one per task) = a correction on top of AlphaEarth: logits = log p_AlphaEarth + net(x), net starts at 0.
   x = AlphaEarth, crop history, and the evidence of labelled partners per graph path (adjacent rings 1-3, same place
   of use, water right, diversion point, delivery area, HUC12, HUC10): class shares of the labelled partners,
   log(1 + number), no-partner flag; and the same over only the labelled partners with the SAME last-year crop.
   D0 = D with no labelled test field (reads training labels and the crop history only).

2. Ranker R (the active-learning strategy), learned by simulation on the TRAINING regions:
   episode = one fold of training units treated as a new region (its labels hidden; the other folds labelled), a
   predictor D_j trained without that fold, and a set B of fields "labelled" there (round 1: at random; round 2: picked
   by the ranker of round 1). Value of a labelled field b = the fields of the fold (not in B) that D_j turns from wrong
   to right minus right to wrong once B is labelled, weighted by class (rare classes count more, as in macro-F1),
   summed over the 2 tasks; each changed field gives its credit to the labelled fields it read, in proportion to
   their weight in its evidence (1 / number of labelled partners on that path).
   State of a field (no label needed, only WHERE labels are): own uncertainty (1 - max probability of D0, per task),
   AlphaEarth confidence, crop history, whether it has a labelled partner; per path: number of partners, of labelled
   partners, mean uncertainty of the partners, share of partners with no labelled partner yet, disagreement of the
   partners' predictions (entropy of their mean probabilities, per task).
   R = MLP state -> value. Ranking = greedy in steps: score every field, take the best, mark them as labelled (their
   label is not needed), recompute the states (so the next picks go where labels are still missing), repeat up to the
   largest budget; the rest follows by the last score.

3. Test: every ranking (learned, random, uncertain, connected) is cut at each budget (--budgets, share of test
   field-years); the top k get their true label; D (trained with the same share of training labels visible) predicts
   the rest. Scores (macro-F1) on the NOT labelled fields: AlphaEarth, D0, D. "error AUC" = how well D's uncertainty
   finds its own errors on the unlabelled fields (0.5 = no better than chance): where errors remain.
writes <work>/rank.md, rank.csv, rank_test.parquet (every test field-year: the rank of each method, labels, predictions)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .agent import mlp
from .baselines import macro_f1
from .context import Context, group_mean, pair_mean
from .netfeat import build_netfeat
from .evidence import LABEL_BLOCKS, block_matrix, label_shares, matched_shares, partners

TASKS = ["fallow", "irrigation"]
LOCAL = ["adjacent", "adjacent_2", "adjacent_3", "place_of_use", "same_right", "same_source", "delivery"]


# ------------------------------------------------------------------------------------------------ crop history
def crop_history(graph: Path, ids: pd.Series):
    """features from the crop of the same field in every earlier year, and last year's crop as a code."""
    f = pd.read_parquet(graph / "nodes" / "field.parquet", columns=["id", "CropGroup"]).drop_duplicates("id")
    crop = f.set_index("id")["CropGroup"]
    e = pd.read_parquet(graph / "edges" / "previous_year.parquet", columns=["src", "dst"])
    prev = e.drop_duplicates("src").set_index("src")["dst"]
    cur, hist = pd.Series(ids.values), []
    for _ in range(50):
        cur = cur.map(prev)
        if cur.notna().sum() == 0:
            break
        c = cur.map(crop)
        hist.append(np.where(cur.isna(), "", np.where(c.isna(), "None", c.astype(str))))
    names = sorted({v for h in hist for v in np.unique(h) if v})
    K, N = len(names), len(ids)
    code = {n: i for i, n in enumerate(names)}
    last = np.full(N, K)                                       # K = unknown (no earlier year)
    share = np.zeros((N, K), np.float32)
    n = np.zeros(N, np.float32)
    for h_i, h in enumerate(hist):
        ok = h != ""
        idx = np.array([code[v] for v in h[ok]], dtype=int)
        share[np.flatnonzero(ok), idx] += 1
        n += ok
        if h_i == 0:
            last[ok] = idx
    share /= np.maximum(n, 1)[:, None]
    H = np.c_[np.eye(K + 1, dtype=np.float32)[last], share, np.log1p(n)].astype(np.float32)
    return H, last, names


# ------------------------------------------------------------------------------------------------ predictor D
class Corr(nn.Module):
    def __init__(self, d, C):
        super().__init__()
        self.net = mlp(d, C)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base, x):
        return base + self.net(x)


def evidence(ctx, y_vis, key, C):
    sh, ms = label_shares(ctx, y_vis, C), matched_shares(ctx, y_vis, key, C)
    return np.hstack([block_matrix(b, sh, {}) for b in LABEL_BLOCKS] + [block_matrix(b, ms, {}) for b in LABEL_BLOCKS])


class Predictor:
    """D for one task: fit on `rows` with the partners' labels y_vis; predict with any y_vis."""

    def __init__(self, ctx, base, H, key, C, device):
        self.ctx, self.base, self.H, self.key, self.C, self.device = ctx, base, H, key, C, device

    def x(self, y_vis):
        return np.c_[self.base, self.H, evidence(self.ctx, y_vis, self.key, self.C)].astype(np.float32)

    def fit(self, rows, y, y_vis, seed=0, epochs=40, patience=4, batch=8192):
        dev = self.device
        X = self.x(y_vis)
        self.mu, self.sd = X[rows].mean(0), X[rows].std(0) + 1e-6
        Xt = torch.as_tensor((X - self.mu) / self.sd, device=dev)
        B = torch.as_tensor(self.base, device=dev)
        yt = torch.as_tensor(y, device=dev)
        torch.manual_seed(int(seed))
        g = torch.Generator(device=dev).manual_seed(int(seed))
        r = torch.as_tensor(rows, device=dev)
        r = r[torch.randperm(len(r), generator=g, device=dev)]
        nv = max(1, len(r) // 10)
        vr, tr = r[:nv], r[nv:]
        M = Corr(X.shape[1], self.C).to(dev)
        opt = torch.optim.Adam(M.parameters(), lr=1e-3)
        best, state, bad = np.inf, None, 0
        for _ in range(epochs):
            M.train()
            for idx in tr[torch.randperm(len(tr), generator=g, device=dev)].split(batch):
                opt.zero_grad()
                nn.functional.cross_entropy(M(B[idx], Xt[idx]), yt[idx]).backward()
                opt.step()
            M.eval()
            with torch.no_grad():
                v = float(nn.functional.cross_entropy(M(B[vr], Xt[vr]), yt[vr]))
            if v < best - 1e-4:
                best, state, bad = v, {k: t.detach().clone() for k, t in M.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        M.load_state_dict(state)
        self.M = M.eval()
        return self

    @torch.no_grad()
    def prob(self, y_vis, rows, batch=65536):
        X = (self.x(y_vis)[rows] - self.mu) / self.sd
        out = []
        for i in range(0, len(rows), batch):
            xb = torch.as_tensor(X[i:i + batch], device=self.device)
            bb = torch.as_tensor(self.base[rows[i:i + batch]], device=self.device)
            out.append(torch.softmax(self.M(bb, xb), 1).cpu().numpy())
        return np.concatenate(out)


# ------------------------------------------------------------------------------------------------ ranker state
def entropy(p):
    p = np.clip(p, 1e-9, 1)
    return -(p * np.log(p)).sum(1) / np.log(p.shape[1])


def state(ctx, L, U, P0, conf_aef, H):
    """features of every row given WHERE labels are (L: bool), not their values.
    U: (N, 2) uncertainty of D0 per task; P0: list of (N, C_t) D0 probabilities; conf_aef: (N, 2)."""
    N = ctx.N
    parts = partners(ctx)
    labn = {}
    for k, (kind, v) in parts.items():
        m, n = pair_mean(*v, L[:, None].astype(float), N) if kind == "pairs" else group_mean(*v, L[:, None].astype(float), N)
        labn[k] = m[:, 0] * n
    covered = np.zeros(N, bool)
    for k in LOCAL:
        covered |= labn[k] > 0
    Z = np.c_[L, U, ~covered, *P0].astype(float)
    cols = [L[:, None].astype(np.float32), U, conf_aef, H, covered[:, None].astype(np.float32)]
    c0 = 1 + U.shape[1] + 1
    for k, (kind, v) in parts.items():
        m, n = pair_mean(*v, Z, N) if kind == "pairs" else group_mean(*v, Z, N)
        ents, s = [], c0
        for p in P0:
            ents.append(entropy(m[:, s:s + p.shape[1]] + 1e-9))
            s += p.shape[1]
        cols.append(np.c_[np.log1p(n), np.log1p(labn[k]), m[:, 1:1 + U.shape[1]], m[:, 1 + U.shape[1]],
                          np.stack(ents, 1)].astype(np.float32))
    return np.hstack(cols).astype(np.float32)


def greedy_rank(score, ctx, cand, L0, k_max, U, P0, conf_aef, H, steps=20):
    """rank the candidate rows: in steps, score, take the best, mark them labelled, recompute the state."""
    L = L0.copy()
    order = []
    sc = None
    for s in range(steps):
        n = (k_max * (s + 1)) // steps - len(order)
        if n <= 0:
            continue
        sc = score(state(ctx, L, U, P0, conf_aef, H)[cand])
        sc[L[cand]] = -np.inf
        top = cand[np.argsort(-sc, kind="stable")[:n]]
        order += top.tolist()
        L[top] = True
    picked = np.zeros(ctx.N, bool)
    picked[order] = True
    rest = cand[~picked[cand]]
    if sc is not None:
        rest = rest[np.argsort(-sc[~picked[cand]], kind="stable")]
    return np.r_[np.array(order, dtype=np.int64), rest]


def credit(ctx, B, changed, delta, lab):
    """value of each labelled row in B: each changed row gives delta to the labelled partners it read, in proportion
    to 1 / (labelled partners on that path), normalised over its paths."""
    N = ctx.N
    inB = np.zeros(N, bool)
    inB[B] = True
    isch = np.zeros(N, bool)
    isch[changed] = True
    dl = np.zeros(N)
    dl[changed] = delta
    pairs_u, pairs_b, pairs_w = [], [], []
    for k, (kind, v) in partners(ctx).items():
        if kind == "pairs":
            i, j = v
            m = isch[i] & inB[j]
            u, b = i[m], j[m]
        else:
            r, key = v
            d = pd.DataFrame({"r": r, "k": key})
            a = d[isch[d.r.values]].drop_duplicates()
            c = d[inB[d.r.values]].drop_duplicates()
            j = a.merge(c, on="k", suffixes=("_u", "_b"))
            j = j[j.r_u != j.r_b].drop_duplicates(["r_u", "r_b"])
            u, b = j.r_u.values, j.r_b.values
        w = 1.0 / np.maximum(lab[k][u], 1)
        pairs_u.append(u), pairs_b.append(b), pairs_w.append(w)
    u, b, w = np.concatenate(pairs_u), np.concatenate(pairs_b), np.concatenate(pairs_w)
    tot = np.bincount(u, weights=w, minlength=N)
    val = np.bincount(b, weights=dl[u] * w / np.maximum(tot[u], 1e-9), minlength=N)
    return val[B]


def fit_ranker(F, v, device, seed=0, epochs=60, patience=5, batch=4096):
    mu, sd = F.mean(0), F.std(0) + 1e-6
    vs = v.std() + 1e-9
    X = torch.as_tensor((F - mu) / sd, device=device)
    y = torch.as_tensor(v / vs, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(len(X), generator=g, device=device)
    nv = max(1, len(X) // 10)
    vr, tr = perm[:nv], perm[nv:]
    M = mlp(X.shape[1], 1, h=64).to(device)
    opt = torch.optim.Adam(M.parameters(), lr=1e-3, weight_decay=1e-5)
    best, state_, bad = np.inf, None, 0
    for _ in range(epochs):
        M.train()
        for idx in tr[torch.randperm(len(tr), generator=g, device=device)].split(batch):
            opt.zero_grad()
            nn.functional.huber_loss(M(X[idx])[:, 0], y[idx]).backward()
            opt.step()
        M.eval()
        with torch.no_grad():
            l = float(nn.functional.huber_loss(M(X[vr])[:, 0], y[vr]))
        if l < best - 1e-5:
            best, state_, bad = l, {k: t.detach().clone() for k, t in M.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    M.load_state_dict(state_)
    M.eval()

    @torch.no_grad()
    def score(Fq):
        return M(torch.as_tensor((Fq - mu) / sd, device=device))[:, 0].cpu().numpy()
    with torch.no_grad():
        pr = M(X[vr])[:, 0].cpu().numpy()
    yv = y[vr].cpu().numpy()
    corr = float(np.corrcoef(pr, yv)[0, 1]) if len(yv) > 2 else np.nan
    return score, corr


def auc(score, positive):
    """probability that a random positive row scores higher than a random negative one."""
    pos, neg = positive.sum(), (~positive).sum()
    if pos == 0 or neg == 0:
        return np.nan
    r = pd.Series(score).rank().values
    return float((r[positive].sum() - pos * (pos + 1) / 2) / (pos * neg))


def class_weight(y, rows, C):
    cnt = np.bincount(y[rows], minlength=C).astype(float)
    w = np.sqrt(cnt.sum() / (C * np.maximum(cnt, 1)))
    return w / w[y[rows]].mean()


# ------------------------------------------------------------------------------------------------ run
def run_rank(work, budgets=(0.01, 0.02, 0.05), iters=2, groups=("supply_year", "climate", "season"), device=None,
             log=print):
    work = Path(work)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((work / "settings.json").read_text())
    budgets = sorted(budgets)
    graph = Path(st["graph"])
    tr0 = pd.read_parquet(work / f"oof_{TASKS[0]}.parquet")
    te0 = pd.read_parquet(Path(st["pred"]) / f"pred_{TASKS[0]}.parquet")
    te0 = te0[te0["split"] == "test"]
    order_tr, order_te = tr0["id"].values, te0["id"].values
    ids = pd.Series(np.r_[order_tr, order_te])
    years = np.r_[tr0["year"].values, te0["year"].values]
    ctx = Context(graph, ids, years, log)
    ntr, N = len(order_tr), len(ids)
    fold = np.r_[tr0["fold"].values, np.full(N - ntr, -1)]
    H, last, crop_names = crop_history(graph, ids)
    log(f"[rank] crop history: {len(crop_names)} crops; field-years with an earlier year: {(last < len(crop_names)).mean():.1%}")
    gcols = []
    if groups:
        gp = work / "netfeat_groups.json"
        newer = max((graph / "nodes" / f"{n}.parquet").stat().st_mtime for n in ("field", "catchment"))
        if not gp.exists() or (any(g not in json.loads(gp.read_text()) for g in groups)
                               and (work / "netfeat.parquet").stat().st_mtime < newer):
            build_netfeat(graph, work, log)          # (re)build: a group is missing and the graph changed since
        G = json.loads(gp.read_text())
        miss = [g for g in groups if g not in G]
        if miss:
            log(f"[rank] not in the graph, left out: {miss}")
        gcols = [c for g in groups if g in G for c in G[g]]
        NF = pd.read_parquet(work / "netfeat.parquet", columns=["id"] + gcols).drop_duplicates("id").set_index("id")
        W = NF.reindex(ids.values).fillna(0).to_numpy(np.float32)
        H = np.c_[H, W].astype(np.float32)
        log(f"[rank] graph features: {len(gcols)} columns from groups {[g for g in groups if g in G]}")

    T = {}
    for t in TASKS:
        tr = pd.read_parquet(work / f"oof_{t}.parquet").set_index("id").reindex(order_tr)
        te = pd.read_parquet(Path(st["pred"]) / f"pred_{t}.parquet")
        te = te[te["split"] == "test"].set_index("id").reindex(order_te)
        pcols = [c for c in tr.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        cmap = {c: i for i, c in enumerate(classes)}
        y = np.r_[tr["label"].map(cmap).fillna(-1).astype(int).values, te["label"].map(cmap).fillna(-1).astype(int).values]
        P = np.r_[tr[pcols].to_numpy(np.float32), te[pcols].to_numpy(np.float32)]
        P = np.where(np.isnan(P), 1.0 / C, P)
        base = np.log(np.clip(P, 1e-6, 1)).astype(np.float32)
        T[t] = dict(classes=classes, C=C, y=y, P=P, base=base, p0=P.argmax(1),
                    D=Predictor(ctx, base, H, last, C, device))
    both = np.all([T[t]["y"] >= 0 for t in TASKS], axis=0)
    rtr = np.flatnonzero(both[:ntr])
    cand_te = ntr + np.flatnonzero(both[ntr:])
    conf_aef = np.stack([T[t]["P"].max(1) for t in TASKS], 1).astype(np.float32)
    istrain = np.arange(N) < ntr
    L = ["# Active learning over the knowledge graph: which fields to label (fallow + irrigation)", "",
         f"settings: `{json.dumps(st)}`; budgets {budgets}; ranker rounds {iters}; graph feature groups "
         f"{list(groups)} ({len(gcols)} columns)", "",
         f"training field-years with both labels: {len(rtr):,}; test field-years with both labels: {len(cand_te):,}; "
         f"crop history from earlier years for {(last < len(crop_names)).mean():.1%} of field-years", ""]

    # ---------------- simulation on training folds -> ranker
    F_all, v_all, score = [], [], None
    folds = sorted(np.unique(fold[fold >= 0]))
    sim = {}
    for j in folds:
        in_j = fold == j
        rows_fit = np.flatnonzero(istrain & ~in_j & (T[TASKS[0]]["y"] >= 0))
        rng = np.random.default_rng(100 + j)
        vis_fit = np.zeros(N, bool)
        vis_fit[rng.choice(rows_fit, max(1, int(0.02 * len(rows_fit))), replace=False)] = True
        Dj, y_bg, U, P0, q0 = {}, {}, [], [], {}
        for t in TASKS:
            y = T[t]["y"]
            Dj[t] = Predictor(ctx, T[t]["base"], H, last, T[t]["C"], device).fit(
                np.flatnonzero(istrain & ~in_j & (y >= 0)), y, np.where(vis_fit, y, -1), seed=j)
            y_bg[t] = np.where(istrain & ~in_j, y, -1)                   # other folds labelled, fold j hidden
            pr = np.full((N, T[t]["C"]), 1.0 / T[t]["C"], np.float32)
            pr[in_j] = Dj[t].prob(y_bg[t], np.flatnonzero(in_j))
            P0.append(pr)
            U.append(1 - pr.max(1))
            q0[t] = pr.argmax(1)
        sim[j] = (Dj, y_bg, np.stack(U, 1).astype(np.float32), P0, q0)
        log(f"[rank] fold {j}: predictors trained without the fold")

    for it in range(1, iters + 1):
        for j in folds:
            Dj, y_bg, U, P0, q0 = sim[j]
            cand = np.flatnonzero((fold == j) & both)
            L0 = istrain & (fold != j)
            for b in budgets:
                k = max(1, int(round(b * len(cand))))
                rng = np.random.default_rng(1000 * it + 10 * j + int(b * 1000))
                if it == 1 or score is None:
                    B = rng.choice(cand, k, replace=False)
                else:
                    B = greedy_rank(score, ctx, cand, L0, k, U, P0, conf_aef, H, steps=10)[:k]
                val = np.zeros(len(B))
                Lb = L0.copy()
                Lb[B] = True
                for ti, t in enumerate(TASKS):
                    y = T[t]["y"]
                    yv = y_bg[t].copy()
                    yv[B] = y[B]
                    q1 = Dj[t].prob(yv, cand).argmax(1)
                    q0c = q0[t][cand]
                    w = class_weight(y, cand, T[t]["C"])
                    notB = ~np.isin(cand, B)
                    fixed = notB & (q0c != y[cand]) & (q1 == y[cand])
                    broken = notB & (q0c == y[cand]) & (q1 != y[cand])
                    ch = fixed | broken
                    delta = np.where(fixed[ch], 1.0, -1.0) * w[y[cand][ch]]
                    sh = label_shares(ctx, np.where(Lb, 0, -1), 1)
                    lab = {kk: n for kk, (_, n) in sh.items()}
                    val += credit(ctx, B, cand[ch], delta, lab)
                F_all.append(state(ctx, Lb, U, P0, conf_aef, H)[B])
                v_all.append(val)
                log(f"[rank] round {it} fold {j} budget {b:.0%}: {len(B)} labelled, mean value {val.mean():+.3f}")
        score, corr = fit_ranker(np.vstack(F_all), np.concatenate(v_all), device)
        log(f"[rank] ranker round {it}: {sum(len(v) for v in v_all):,} labelled examples; "
            f"correlation predicted vs simulated value (held-out 10%) {corr:.2f}")
        L.append(f"ranker round {it}: {sum(len(v) for v in v_all):,} simulated labelled fields; correlation of predicted "
                 f"and simulated value on a held-out 10%: {corr:.2f}")
    L.append("")

    # ---------------- test: D0 and the rankings
    y_train = {t: np.where(istrain, T[t]["y"], -1) for t in TASKS}
    rng = np.random.default_rng(7)
    D0p, U_te, P0_te = {}, [], []
    D_mid = {}
    Dfit = {}
    for b in budgets:
        vis = np.zeros(N, bool)
        vis[np.random.default_rng(int(b * 1e4)).choice(rtr, max(1, int(round(b * len(rtr)))), replace=False)] = True
        for t in TASKS:
            y = T[t]["y"]
            Dfit[(t, b)] = Predictor(ctx, T[t]["base"], H, last, T[t]["C"], device).fit(
                np.flatnonzero(istrain & (y >= 0)), y, np.where(vis, y, -1), seed=0)
    bmid = budgets[len(budgets) // 2]
    for t in TASKS:
        pr = np.full((N, T[t]["C"]), 1.0 / T[t]["C"], np.float32)
        pr[cand_te] = Dfit[(t, bmid)].prob(y_train[t], cand_te)
        P0_te.append(pr)
        U_te.append(1 - pr.max(1))
    U_te = np.stack(U_te, 1).astype(np.float32)
    kmax = max(1, int(round(budgets[-1] * len(cand_te))))
    Lte = istrain.copy()
    from .label import greedy_connected
    rankings = {
        "random": rng.permutation(cand_te),
        "uncertain": cand_te[np.argsort(-U_te[cand_te].sum(1), kind="stable")],
        "connected": None,
        "learned (graph ranker)": greedy_rank(score, ctx, cand_te, Lte, kmax, U_te, P0_te, conf_aef, H),
    }
    conn = greedy_connected(cand_te, U_te.mean(1), ctx.adj, kmax)
    rest = np.setdiff1d(cand_te, conn)
    rankings["connected"] = np.r_[conn, rest[np.argsort(-U_te[rest].sum(1), kind="stable")]]
    log("[rank] test rankings ready")

    out = pd.DataFrame({"id": ids.values[cand_te], "year": years[cand_te]})
    for name, order in rankings.items():
        pos = pd.Series(np.arange(len(order)), index=order)
        out[f"rank {name}"] = pos.reindex(cand_te).values
    rows_out = []
    for t in TASKS:
        y, C, classes = T[t]["y"], T[t]["C"], T[t]["classes"]
        out[f"{t} label"] = np.array(classes, dtype=object)[y[cand_te]]
        out[f"{t} AlphaEarth"] = np.array(classes, dtype=object)[T[t]["p0"][cand_te]]
        L += [f"## {t} ({C} classes; AlphaEarth macro-F1 on all test field-years "
              f"{macro_f1(y[cand_te], T[t]['p0'][cand_te], C):.3f})", "",
              "| budget | fields | ranking | all fields: labels only | all fields: labels + D | unlabelled: AlphaEarth | "
              "unlabelled: D0 | unlabelled: D | D - AlphaEarth | error AUC |",
              "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for b in budgets:
            k = max(1, int(round(b * len(cand_te))))
            D = Dfit[(t, b)]
            q0 = D.prob(y_train[t], cand_te).argmax(1)
            for name, order in rankings.items():
                pick = order[:k]
                yv = y_train[t].copy()
                yv[pick] = y[pick]
                pr = D.prob(yv, cand_te)
                q = pr.argmax(1)
                isp = np.isin(cand_te, pick)
                un = ~isp
                yc = y[cand_te]
                r = {"task": t, "budget": b, "fields": k, "ranking": name,
                     "all_labels_only": macro_f1(yc, np.where(isp, yc, T[t]["p0"][cand_te]), C),
                     "all_with_D": macro_f1(yc, np.where(isp, yc, q), C),
                     "unl_aef": macro_f1(yc[un], T[t]["p0"][cand_te][un], C),
                     "unl_D0": macro_f1(yc[un], q0[un], C), "unl_D": macro_f1(yc[un], q[un], C),
                     "error_auc": auc(1 - pr.max(1)[un], q[un] != yc[un])}
                rows_out.append(r)
                L.append(f"| {b:.0%} | {k:,} | {name} | {r['all_labels_only']:.3f} | {r['all_with_D']:.3f} | "
                         f"{r['unl_aef']:.3f} | {r['unl_D0']:.3f} | {r['unl_D']:.3f} | {r['unl_D'] - r['unl_aef']:+.3f} | "
                         f"{r['error_auc']:.2f} |")
                log(f"[rank {t}] {b:.0%} {name}: unlabelled AlphaEarth {r['unl_aef']:.3f} / D0 {r['unl_D0']:.3f} / "
                    f"D {r['unl_D']:.3f}; all fields {r['all_with_D']:.3f}; error AUC {r['error_auc']:.2f}")
                if b == bmid:
                    out[f"{t} D ({name}, {b:.0%})"] = np.array(classes, dtype=object)[q]
                    out[f"{t} D uncertainty ({name}, {b:.0%})"] = 1 - pr.max(1)
        L.append("")
    out.to_parquet(work / "rank_test.parquet", index=False)
    pd.DataFrame(rows_out).to_csv(work / "rank.csv", index=False)
    (work / "rank.md").write_text("\n".join(L) + "\n")
    log(f"[rank] {work / 'rank.md'}")
