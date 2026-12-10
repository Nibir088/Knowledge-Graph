"""Run a scenario through the system and report what changes.

1. edit the supply inputs (scenarios.make_edit) and rebuild node_year: basin indices, upstream reservoir storage
   (downstream along the catchment network) and precipitation % of normal all follow the edit
2. recompute the static checks that read node_year
3. rerun the agent + frozen update model + outer loop (neighbour checks spread changes within the basin)
4. compare with the unchanged predictions: label flips, class transitions, acres, by HUC8
writes results/scenario_<name>.md and results/scenario_<name>.parquet (one row per changed field-year)
"""
from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
import pandas as pd

from ..cache.precompute import column
from ..checks.registry import REGISTRY
from ..config import TASKS
from ..pipeline import MAIN, method_specs, load_policies, run_method, md_table
from . import scenarios as S

SUPPLY_CHECKS = ("basin_supply", "upstream_storage", "precip_pct", "fallow_last_dry", "upstream_farm_acres")


def recompute(checks: pd.DataFrame, ctx, names=SUPPLY_CHECKS, rows=None) -> pd.DataFrame:
    """Static checks `names` recomputed on ctx; only `rows` (bool) replaced when given."""
    out = checks.copy()
    for n in names:
        c = REGISTRY.get(n)
        if c is None or c.dynamic:
            continue
        for t in (c.tasks if c.per_task else c.tasks[:1]):
            col = column(n, t)
            if col not in out:
                continue
            v, m = c.fn(ctx, t)
            if rows is None:
                out[col], out[col + "__missing"] = v, m
            else:
                out.loc[rows, col] = np.asarray(v, dtype=object)[rows] if out[col].dtype == object else np.asarray(v)[rows]
                out.loc[rows, col + "__missing"] = np.asarray(m)[rows]
    return out


def _spec(w, method):
    for s in method_specs(w, ablations=False):
        if s["name"] == method:
            return s
    raise SystemExit(f"unknown method {method}")


def run_scenario(w, spec: dict, name=None, method=MAIN, gate=None, log=print):
    from ..data.build_supply import build_supply
    spec = S.validate(spec)
    name = name or re.sub(r"[^a-z0-9]+", "_", S.describe(spec).lower()).strip("_")[:60]
    if not w.p(f"predictions/{method}.npz").exists():
        method = "greedy"
    log(f"[scenario] {S.describe(spec)}  (method {method})")
    ny = build_supply(w.kg, w.fields, edit=S.make_edit(spec, S.lookups(w.kg)))
    ctx = dataclasses.replace(w.ctx(), node_year=ny, _ny=None)
    checks = recompute(w.checks(), ctx)
    s = w.system(checks, ctx)
    sp = dict(_spec(w, method))
    if gate:
        sp["gate"] = gate
    pols = {t: load_policies(w, t) for t in w.tasks}
    probs, masks, _, hist = run_method(w, s, sp, pols, quiet=True)
    before = w.predictions(method)
    return report(w, name, spec, before, probs, log)


def report(w, name, spec, before, probs, log=print):
    f = w.fields
    years = {int(p["target_year"]) for p in (spec["parts"] if spec["kind"] == "combo" else [spec])}
    sel = f["year"].isin(years).values
    lines = [f"# Scenario: {S.describe(spec)}", "", f"spec: `{json.dumps(spec)}`", ""]
    changed = []
    for t in w.tasks:
        cls = TASKS[t].classes
        p0, p1 = before[f"probs_{t}"], probs[t]
        a0, a1 = p0.argmax(1), p1.argmax(1)
        fl = sel & (a0 != a1)
        lines += [f"## {t}", "", f"- field-years in {sorted(years)}: {sel.sum():,}; label flips: **{fl.sum():,}** "
                  f"({fl.sum() / max(sel.sum(), 1):.2%})"]
        ac = f["Acres"].values
        for c, cn in enumerate(cls):
            d = ac[sel & (a1 == c)].sum() - ac[sel & (a0 == c)].sum()
            if abs(d) > 0:
                lines.append(f"- {cn}: {d:+,.0f} acres; mean p change {float((p1[sel, c] - p0[sel, c]).mean()):+.4f}")
        if fl.any():
            tr = pd.crosstab(pd.Series(np.array(cls)[a0[fl]], name="before"), pd.Series(np.array(cls)[a1[fl]], name="after"))
            lines += ["", md_table(tr.reset_index()), ""]
            h = pd.DataFrame({"huc8": f["huc8"].values[sel], "flip": fl[sel]}).groupby("huc8")["flip"].agg(["sum", "mean"])
            h = h[h["sum"] > 0].sort_values("sum", ascending=False).head(15).reset_index()
            lines += ["flips by HUC8:", "", md_table(h.rename(columns={"sum": "flips", "mean": "share"})), ""]
            changed.append(pd.DataFrame({"id": f["id"].values[fl], "task": t, "before": np.array(cls)[a0[fl]],
                                         "after": np.array(cls)[a1[fl]],
                                         "p_after": p1[fl].max(1), "huc8": f["huc8"].values[fl]}))
        lines.append("")
    w.p(f"results/scenario_{name}.md").write_text("\n".join(lines) + "\n")
    if changed:
        pd.concat(changed).to_parquet(w.p(f"results/scenario_{name}.parquet"), index=False)
    log(f"[scenario] {w.p(f'results/scenario_{name}.md')}")
    return probs
