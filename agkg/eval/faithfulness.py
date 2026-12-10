"""Explanation tests for the additive attributions (results/faithfulness.md).

deletion    for fields where the agent asked >= 2 checks: remove the check with the largest attribution toward
            the predicted class, or a random asked check; a faithful attribution makes the first removal drop
            p(predicted class) more and flip the label more often
planted     semi-synthetic: add a random binary check X and relabel a share of the X = 1 training rows to one
            class; retrain the update model; the planted check should get a large attribution toward that class
            on X = 1 rows, about zero on X = 0 rows, and the real checks' attributions should barely change
aggregate   mean attribution of each check toward each class (where asked) and how often it is asked, overall
            and in dry / wet basin-years
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..config import SEED, TASKS
from ..pipeline import MAIN, md_table


def deletion(w, method=MAIN, split="test_time", seed=SEED):
    rng = np.random.default_rng(seed)
    s = w.system()
    pred = w.predictions(method)
    probs = {t: pred[f"probs_{t}"] for t in w.tasks}
    f = w.fields
    rows = []
    for t in w.tasks:
        mk = pred[f"masks_{t}"].astype(np.float32)
        r = np.flatnonzero((f["split"].values == split) & (mk.sum(1) >= 2))
        if len(r) == 0:
            continue
        env = s.episodes(t, probs, r, observed=w.observed)
        m = torch.tensor(mk[r])
        with torch.no_grad():
            lg = env.logits(m)
            c = lg.argmax(1)
            a = s.tms[t].model.attributions(env.ck, env.cp, m)
            toward = a.gather(2, c.view(-1, 1, 1).expand(-1, a.shape[1], 1)).squeeze(2)
            toward = toward.masked_fill(m == 0, -1e9)
            top = toward.argmax(1)
            rnd = torch.tensor([rng.choice(np.flatnonzero(x)) for x in m.numpy()])
            p_full = torch.softmax(lg, 1).gather(1, c[:, None]).squeeze(1)
            out = {}
            for name, k in (("top", top), ("random", rnd)):
                m2 = m.clone()
                m2[torch.arange(len(r)), k] = 0
                l2 = env.logits(m2)
                p2 = torch.softmax(l2, 1).gather(1, c[:, None]).squeeze(1)
                out[name] = ((p_full - p2).mean().item(), (l2.argmax(1) != c).float().mean().item())
        rows.append({"task": t, "fields": len(r), "drop_top": out["top"][0], "drop_random": out["random"][0],
                     "flip_top": out["top"][1], "flip_random": out["random"][1]})
    return pd.DataFrame(rows)


def planted(w, t="fallow", share=0.3, strength=0.5, seed=SEED):
    from ..models.features import blocks
    from ..models.update import train_update
    rng = np.random.default_rng(seed)
    f = w.fields
    tm = w.task_models()[t]
    probs = {k: torch.softmax(torch.tensor(w.base(k)), -1).numpy() for k in w.tasks}
    ph = blocks(tm.names, t, tm.enc, w.checks(), w.ctx(), probs, w.observed)
    y = f[f"label_{t}"].values.copy()
    target = len(TASKS[t].classes) - 1 if t == "fallow" else 0
    X = rng.random(len(f)) < share
    flip = X & (rng.random(len(f)) < strength) & (y >= 0)
    y2 = np.where(flip, target, y)
    planted_block = np.zeros((len(f), 3), np.float32)
    planted_block[np.arange(len(f)), X.astype(int)] = 1
    names = tm.names + ["planted"]
    dims = [p.shape[1] for p in ph] + [3]
    tr = (f["split"].values == "train") & (y2 >= 0)
    va = (f["split"].values == "val") & (y2 >= 0)
    m = train_update(names, dims, len(TASKS[t].classes), w.base(t), ph + [planted_block], np.maximum(y2, 0), tr, va)
    ev = np.flatnonzero((f["split"].values == "test_time") & (y >= 0))
    if len(ev) == 0:
        ev = np.flatnonzero(va)
    with torch.no_grad():
        P = [torch.tensor(p[ev]) for p in ph + [planted_block]]
        ck, cp = m.parts(P)
        a = m.attributions(ck, cp, torch.ones(len(ev), len(names)))[:, :, target].numpy()
        ck0, cp0 = tm.model.parts(P[:-1])
        a0 = tm.model.attributions(ck0, cp0, torch.ones(len(ev), len(tm.names)))[:, :, target].numpy()
    x = X[ev]
    # attributions are relative to the X = 0 slot: report the planted effect as the X=1 vs X=0 difference
    eff = a[x, -1].mean() - a[~x, -1].mean()
    mabs = np.abs(a[x]).mean(0)
    rank = 1 + int((mabs[:-1] > mabs[-1]).sum())
    others = float(np.corrcoef(a[:, :-1].ravel(), a0.ravel())[0, 1]) if a0.size > 1 else np.nan
    return {"task": t, "target_class": TASKS[t].classes[target], "planted_effect_logit": float(eff),
            "rank_by_mean_abs_attribution_on_X1": rank, "n_checks": len(names),
            "corr_other_attributions_with_original": others}


def aggregate(w, method=MAIN, split="test_time"):
    pred = w.predictions(method)
    f = w.fields
    ny = pd.read_parquet(w.p("node_year.parquet"))
    si = ny[ny["attribute"] == "supply_index_apr1"].set_index(["node", "year"])["value"]
    supply = pd.Series(list(zip("huc8:" + f["huc8"].fillna(""), f["year"]))).map(si).values
    out = []
    for t in w.tasks:
        if f"attr_{t}" not in pred:
            continue
        names = w.task_models()[t].names
        A = pred[f"attr_{t}"].astype(np.float32)
        M = pred[f"masks_{t}"].astype(bool)
        for cond, sel in (("all", np.ones(len(f), bool)), ("dry", supply < 85), ("wet", supply >= 100)):
            r = (f["split"].values == split) & sel
            if not r.any():
                continue
            for k, n in enumerate(names):
                asked = M[r, k]
                row = {"task": t, "condition": cond, "check": n, "asked_share": float(asked.mean())}
                for c, cname in enumerate(TASKS[t].classes):
                    row[cname] = float(A[r][asked, k, c].mean()) if asked.any() else np.nan
                out.append(row)
    return pd.DataFrame(out)


def run_faithfulness(w, log=print):
    lines = ["# Explanation tests", ""]
    d = deletion(w)
    lines += ["## Deletion test", "", "Remove the asked check with the largest attribution toward the predicted class "
              "vs a random asked check (drop in p(predicted class); share of labels that flip).", "",
              md_table(d) if len(d) else "(no fields with two or more asked checks)", ""]
    lines += ["## Planted effect", ""]
    for t in w.tasks:
        p = planted(w, t)
        lines += [f"- {t}: " + ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in p.items())]
    a = aggregate(w)
    lines += ["", "## Aggregate attribution (mean push on each class logit where asked)", ""]
    for t, g in (a.groupby("task", sort=False) if len(a) else []):
        lines += [f"### {t}", "", md_table(g.drop(columns="task").dropna(axis=1, how="all")), ""]
    w.p("results/faithfulness.md").write_text("\n".join(lines) + "\n")
    log(f"[faithfulness] {w.p('results/faithfulness.md')}")
