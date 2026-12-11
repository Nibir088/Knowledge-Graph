"""Step 4: the agent on the TEST split (field-years of the split's test units; their labels are used only to score).

Training: the decision model D and one agent per lambda are trained on ALL training field-years (no folds), exactly
as in agent.py (input: the out-of-fold AlphaEarth probabilities + the blocks; labels of other training fields).
Test field-years start from the AlphaEarth probabilities of the kgclassify model (trained on train, calibrated on val).

The graph used: training + test field-years (validation field-years are left out). Adjacency rings, groups, etc. are
built over both, so a test field's partners are test fields and the few training fields nearby.

What a test field may read as "labels" of its partners:
  A  labels only       the true labels of TRAINING partners. Test partners count as unlabelled. Same rule as in
                       training, so this is the honest score of the agent as it is. Most test fields have no
                       labelled partner (their neighbours are test fields), so expect little gain.
  B  + predictions     training partners: true labels; test partners: their PREDICTED class used in place of a label.
                       round 1: the AlphaEarth prediction of the test partners
                       round r: the prediction of the same method (D(all) or the agent) in round r - 1
                       The models are NOT retrained for this: they were trained on true labels, and here read
                       predictions. A test field never reads its own label or its own prediction as a partner.

--partners pred: the models are trained with partners' labels as at test (evidence.fold_shares: own-fold partners
  give their predicted class, other folds their true label), i.e. the way B reads them; outputs get the suffix _pred
--partners prob: no partner label anywhere. Every partner (training: out-of-fold AlphaEarth; test: AlphaEarth of the
  kgclassify model) gives its predicted probabilities; the models are trained and applied on the same blocks
  (setting "prob", no A / B, no rounds); outputs get the suffix _prob
writes <work>/test.md, test.csv, test_<task>.parquet
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .agent import BITS, K_BLOCKS, StateBuilder, d_table, rollout, train_D, train_Q, trace_text
from .baselines import f1s, macro_f1
from .context import Context
from .evidence import BLOCKS, PARTNER_NOTE, block_matrix, fold_shares, label_shares, prob_shares


def run_test(work, lambdas=(0.0, 0.01, 0.05), rounds=3, device=None, partners="true", log=print):
    sfx = "" if partners == "true" else f"_{partners}"
    work = Path(work)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = json.loads((work / "settings.json").read_text())
    tasks = [p.stem[4:] for p in sorted(work.glob("oof_*.parquet"))]
    L = ["# The agent on the TEST split", "", f"settings: `{json.dumps(st)}`; lambdas {list(lambdas)}; rounds {rounds}; partners in training: {partners}", "",
         "Training: " + PARTNER_NOTE[partners], "",
         "Models trained on all training field-years; scored on test field-years. "
         "A = partners' labels from training fields only (test partners unlabelled). "
         "B = training partners' labels + test partners' predicted class in place of a label "
         "(round 1: AlphaEarth; round r: the same method's prediction in round r-1). "
         "labelled adjacent = share of test field-years with at least one adjacent partner that has a label "
         "(A: a training field; B: any; prob: any adjacent partner, since none has a label). "
         "queries / field = blocks the agent looked at.", ""]
    rows_out, ctx, facts = [], None, {}
    for t in tasks:
        tr = pd.read_parquet(work / f"oof_{t}.parquet")
        pcols = [c for c in tr.columns if c.startswith("p_")]
        classes = [c[2:] for c in pcols]
        C = len(classes)
        te = pd.read_parquet(Path(st["pred"]) / f"pred_{t}.parquet")
        te = te[te["split"] == "test"]
        if ctx is None:
            order_tr = tr["id"].values
            order_te = te["id"].values
            ids = pd.Series(np.r_[order_tr, order_te])
            years = np.r_[tr.set_index("id").loc[order_tr, "year"].values, te.set_index("id").loc[order_te, "year"].values]
            ctx = Context(Path(st["graph"]), ids, years, log)
            facts = {"water_facts": ctx.water_right(), "catchment": ctx.catchment_facts()}
            ntr, N = len(order_tr), len(ids)
        tr = tr.set_index("id").loc[order_tr]
        te = te.set_index("id").reindex(order_te)
        cmap = {c: i for i, c in enumerate(classes)}
        y = np.r_[tr["label"].map(cmap).fillna(-1).astype(int).values, te["label"].map(cmap).fillna(-1).astype(int).values]
        P = np.r_[tr[pcols].to_numpy(np.float32), te[pcols].to_numpy(np.float32)]
        base = np.log(np.clip(P, 1e-6, 1)).astype(np.float32)
        p0 = P.argmax(1)
        rtr = np.flatnonzero(y[:ntr] >= 0)
        rte = np.arange(ntr, N)
        ok = y[rte] >= 0
        yt = y[rte]

        def blocks_for(y_vis, sh=None):
            sh = sh if sh is not None else label_shares(ctx, y_vis, C)
            return [block_matrix(b, sh, facts) for b in BLOCKS], sh

        # ---- train on all training field-years (labels of other training fields, or as at test with --partners pred)
        y_train_vis = np.where(np.arange(N) < ntr, y, -1)
        if partners == "true":
            B_tr, _ = blocks_for(y_train_vis)
        elif partners == "prob":
            B_tr, sh_prob = blocks_for(None, prob_shares(ctx, P))      # every partner: predicted probabilities
        else:
            fold = np.r_[tr["fold"].values, np.full(N - ntr, -1)]
            B_tr, _ = blocks_for(None, fold_shares(ctx, y_train_vis, p0, fold, C))
        S_tr = StateBuilder(base, B_tr, device)
        D = train_D(S_tr, rtr, y, C, device, seed=0)
        tab = d_table(D, S_tr, rtr, device)
        cnt = np.bincount(y[rtr], minlength=C).astype(float)
        w = np.sqrt(cnt.sum() / (C * np.maximum(cnt, 1)))
        w = w / w[y[rtr]].mean()
        agents = {lam: train_Q(S_tr, D, C, rtr, tab, y[rtr], w, lam, device, seed=0) for lam in lambdas}
        log(f"[test {t}] trained D and {len(agents)} agents on {len(rtr):,} training field-years")

        def apply(y_vis, sh=None):
            """D(all) and every agent on the test rows, partners' labels = y_vis (or the given blocks sh)."""
            B, sh = blocks_for(y_vis, sh)
            S = StateBuilder(base, B, device, norm=S_tr.norm)
            full = d_table(D, S, rte, device)
            out = {"D(all)": (full[:, -1].astype(int), np.full(len(rte), K_BLOCKS), None)}
            for lam, Qn in agents.items():
                Qn.S = S
                final, order = rollout(Qn, rte, device)
                out[f"agent lambda={lam}"] = (full[np.arange(len(rte)), final].astype(int), BITS[final].sum(1), order)
            for Qn in agents.values():
                Qn.S = S_tr
            return out, sh

        L += [f"## {t} ({C} classes; test: {int(ok.sum()):,} labelled field-years; train: {len(rtr):,})", "",
              "| setting | method | accuracy | macro-F1 | gain vs aef | queries / field | labelled adjacent |",
              "|---|---|---:|---:|---:|---:|---:|"]
        a0 = macro_f1(yt[ok], p0[rte][ok], C)

        def line(setting, name, q, nq, sh):
            nlab = sh["adjacent"][1][rte]
            r = {"task": t, "setting": setting, "method": name, "accuracy": float((q[ok] == yt[ok]).mean()),
                 "macro_f1": macro_f1(yt[ok], q[ok], C), "queries": float(np.mean(nq[ok])) if nq is not None else np.nan,
                 "labelled_adjacent": float((nlab[ok] > 0).mean())}
            rows_out.append(r)
            qtxt = f"{r['queries']:.2f}" if nq is not None else ""
            L.append(f"| {setting} | {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['macro_f1'] - a0:+.3f} | "
                     f"{qtxt} | {r['labelled_adjacent']:.1%} |")

        if partners == "prob":
            line("-", "aef", p0[rte], np.zeros(len(rte)), sh_prob)
            resP, _ = apply(None, sh_prob)
            for name, (q, nq, _) in resP.items():
                line("prob", name, q, nq, sh_prob)
            lam_show = f"agent lambda={lambdas[len(lambdas) // 2]}"
            qP = resP[lam_show][0]
            F = {"aef": f1s(yt[ok], p0[rte][ok], C), "D(all)": f1s(yt[ok], resP["D(all)"][0][ok], C),
                 "agent": f1s(yt[ok], qP[ok], C)}
            L += ["", f"F1 per class ({lam_show}):", "", "| class | n | aef | D(all) | agent |", "|---|---:|---:|---:|---:|"]
            for c, name in enumerate(classes):
                L.append(f"| {name} | {int((yt[ok] == c).sum()):,} | {F['aef'][c]:.3f} | {F['D(all)'][c]:.3f} | "
                         f"{F['agent'][c]:.3f} |")
            L.append("")
            out = pd.DataFrame({"id": order_te, "year": te["year"].values, "label": te["label"].values,
                                "pred_aef": np.array(classes, dtype=object)[p0[rte]]})
            for name, (q, _, order) in resP.items():
                out[name] = np.array(classes, dtype=object)[q]
                if order is not None:
                    out[f"{name} queries"] = [trace_text(o) for o in order]
            out.to_parquet(work / f"test{sfx}_{t}.parquet", index=False)
            R = pd.DataFrame([r for r in rows_out if r["task"] == t])
            log(f"[test {t}] macro-F1 aef {a0:.3f}; " + ", ".join(f"{m} {v:.3f}" for m, v in
                                                               zip(R.method[1:], R.macro_f1[1:])))
            continue
        _, sh0 = blocks_for(y_train_vis)
        line("-", "aef", p0[rte], np.zeros(len(rte)), sh0)
        # A: labels of training partners only
        resA, shA = apply(y_train_vis)
        for name, (q, nq, _) in resA.items():
            line("A labels only", name, q, nq, shA)
        # B: + test partners' predictions, in rounds (one chain per method)
        prev = {name: p0[rte].copy() for name in resA}
        lastB = {}
        for r in range(1, rounds + 1):
            for name in resA:
                y_vis = y_train_vis.copy()
                y_vis[rte] = prev[name]                     # test partners: predicted class of the previous round
                resB, shB = apply(y_vis)
                q, nq, order = resB[name]
                line(f"B round {r}", name, q, nq, shB)
                lastB[name] = (q, order)
            prev = {name: lastB[name][0] for name in resA}
        lam_show = f"agent lambda={lambdas[len(lambdas) // 2]}"
        qA, qB = resA[lam_show][0], lastB[lam_show][0]
        F = {"aef": f1s(yt[ok], p0[rte][ok], C), "A": f1s(yt[ok], qA[ok], C), "B": f1s(yt[ok], qB[ok], C)}
        L += ["", f"F1 per class ({lam_show}; B = last round):", "", "| class | n | aef | A | B |", "|---|---:|---:|---:|---:|"]
        for c, name in enumerate(classes):
            L.append(f"| {name} | {int((yt[ok] == c).sum()):,} | {F['aef'][c]:.3f} | {F['A'][c]:.3f} | {F['B'][c]:.3f} |")
        L.append("")
        out = pd.DataFrame({"id": order_te, "year": te["year"].values, "label": te["label"].values,
                            "pred_aef": np.array(classes, dtype=object)[p0[rte]]})
        for name, (q, _, order) in resA.items():
            out[f"A {name}"] = np.array(classes, dtype=object)[q]
        for name, (q, order) in lastB.items():
            out[f"B {name}"] = np.array(classes, dtype=object)[q]
            if order is not None:
                out[f"B {name} queries"] = [trace_text(o) for o in order]
        out.to_parquet(work / f"test{sfx}_{t}.parquet", index=False)
        R = pd.DataFrame([r for r in rows_out if r["task"] == t])
        log(f"[test {t}] macro-F1 aef {a0:.3f}; best A {R[R.setting == 'A labels only'].macro_f1.max():.3f}; "
            f"best B {R[R.setting.str.startswith('B')].macro_f1.max():.3f}")
    pd.DataFrame(rows_out).to_csv(work / f"test{sfx}.csv", index=False)
    (work / f"test{sfx}.md").write_text("\n".join(L) + "\n")
    log(f"[test] {work / f'test{sfx}.md'}")
