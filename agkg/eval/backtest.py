"""Scenario backtest: replay year t water conditions on the year t-1 fields and compare with what happened in t.

For each field-year of t-1 with a successor in t (PREVIOUS_YEAR, IoU >= 0.9): set its supply checks to year t's
values and last year's label to its own t-1 label, rerun the system, and score the prediction against the
successor's true year-t label. Reference points: the unchanged t-1 prediction and the t-1 label itself
(persistence). The key number is on fields whose label changed between t-1 and t.
writes results/backtest.md
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from ..cache.precompute import column
from ..config import TASKS, YEARS
from ..pipeline import MAIN, load_policies, md_table, run_method
from ..scenario.propagate import SUPPLY_CHECKS, _spec, recompute


def run_backtest(w, method=MAIN, log=print):
    if not w.temporal:
        log("[backtest] skipped: it replays year t on year t-1 fields (temporal); the run is --temporal off")
        return pd.DataFrame()
    if not w.p(f"predictions/{method}.npz").exists():
        method = "greedy"
    f = w.fields
    row = pd.Series(np.arange(len(f)), index=f["id"].values)
    before = w.predictions(method)
    pols = {t: load_policies(w, t) for t in w.tasks}
    sp = _spec(w, method)
    out = []
    for t in YEARS[1:]:
        cur = f[(f["year"] == t) & f["prev_id"].notna()]
        cur = cur[cur["prev_id"].isin(row.index)]
        if cur.empty:
            continue
        prev_rows = row.loc[cur["prev_id"]].values
        succ_rows = row.loc[cur["id"]].values
        sel = np.zeros(len(f), bool)
        sel[prev_rows] = True
        f2 = f.copy()
        f2.loc[f2["year"] == t - 1, "year"] = t            # read year t supply for the t-1 fields
        ctx = dataclasses.replace(w.ctx(), fields=f2, _ny=None)
        checks = recompute(w.checks(), ctx, SUPPLY_CHECKS, rows=sel)
        for task in w.tasks:
            col = column("last_label", task)
            if col in checks:
                lab = f[f"label_{task}"].values
                names = np.array(TASKS[task].classes + ("?",))
                ok = sel & (lab >= 0)
                checks.loc[ok, col] = names[lab[ok]]
                checks.loc[ok, col + "__missing"] = False
        s = w.system(checks, w.ctx())
        probs, _, _, _ = run_method(w, s, sp, pols, quiet=True)
        for task in w.tasks:
            y_prev = f[f"label_{task}"].values[prev_rows]
            y_next = f[f"label_{task}"].values[succ_rows]
            ok = (y_next >= 0) & (y_prev >= 0)
            if not ok.any():
                continue
            sc = probs[task][prev_rows].argmax(1)
            un = before[f"probs_{task}"][prev_rows].argmax(1)
            ch = ok & (y_prev != y_next)
            out.append({"year": t, "task": task, "fields": int(ok.sum()),
                        "acc_scenario": float((sc[ok] == y_next[ok]).mean()),
                        "acc_unchanged_pred": float((un[ok] == y_next[ok]).mean()),
                        "acc_persistence": float((y_prev[ok] == y_next[ok]).mean()),
                        "changed_fields": int(ch.sum()),
                        "changed_caught": float((sc[ch] == y_next[ch]).mean()) if ch.any() else np.nan,
                        "false_changes": float(((sc != y_prev) & ~ch & ok).sum() / max((~ch & ok).sum(), 1))})
        log(f"[backtest] {t - 1} fields with {t} water: done")
    res = pd.DataFrame(out)
    lines = ["# Backtest: year t water on year t-1 fields, scored against year t labels", "",
             "acc_scenario: prediction under year t water; acc_unchanged_pred: the t-1 prediction; acc_persistence: "
             "the t-1 label. changed_caught: on fields whose label changed, share predicted correctly; false_changes: "
             "share of unchanged fields the scenario changed.", "", md_table(res) if len(res) else "(no year pairs)", ""]
    w.p("results/backtest.md").write_text("\n".join(lines) + "\n")
    log(f"[backtest] {w.p('results/backtest.md')}")
    return res
