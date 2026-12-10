"""Run every static check for every field-year once -> <work>/checks.parquet (+ checks_report.md).

columns  <check> / <check>__missing            for checks that do not depend on the task
         <check>@<task> / <check>@<task>__missing   for per-task checks (last_label)
A check with more than MAX_MISSING missing on agricultural fields is dropped for that task, unless "missing" is
itself an answer (no serving water right, no stream). Dynamic checks (neighbour / cross-task predictions) are
not cached: the outer loop computes them from current predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..checks import library  # noqa: F401  (registers the checks)
from ..checks.library import Context
from ..checks.registry import REGISTRY
from ..config import TASKS
from ..kg import KG

MAX_MISSING = 0.30


def make_context(kg: KG, work: Path, fields: pd.DataFrame) -> Context:
    ny = pd.read_parquet(work / "node_year.parquet")
    rights = pd.read_parquet(work / "field_rights.parquet")
    groups = pd.read_parquet(work / "field_groups.parquet")
    cat = kg.node("catchment", ["id", "Slope"])
    row = pd.Series(np.arange(len(fields)), index=fields["id"].values)
    adj = kg.edge("adjacent_to", "field", "field")
    adj = adj[adj["src"].isin(row.index) & adj["dst"].isin(row.index)]
    a, b = row.loc[adj["src"]].values, row.loc[adj["dst"]].values
    return Context(fields, ny, rights, groups, cat, np.r_[a, b], np.r_[b, a])


def column(name: str, task: str) -> str:
    return f"{name}@{task}" if REGISTRY[name].per_task else name


def precompute(ctx: Context, work: Path) -> dict:
    f = ctx.fields
    out = pd.DataFrame({"id": f["id"].values})
    meta, lines = {}, ["# Check cache", "", "| check | tier | tasks | missing (agricultural field-years) | kept |",
                       "|---|---:|---|---:|---|"]
    done = set()
    for name, c in REGISTRY.items():
        if c.dynamic:
            continue
        for task in (c.tasks if c.per_task else c.tasks[:1]):
            col = column(name, task)
            if col in done:
                continue
            v, m = c.fn(ctx, task)
            out[col], out[col + "__missing"] = v, m
            done.add(col)
    for task in TASKS:
        keep = []
        for name, c in REGISTRY.items():
            if task not in c.tasks:
                continue
            if c.dynamic:
                keep.append(name)
                continue
            lab = f[f"label_{task}"].values >= 0
            miss = float(out.loc[lab, column(name, task) + "__missing"].mean()) if lab.any() else 1.0
            ok = c.missing_is_answer or miss <= MAX_MISSING
            if ok:
                keep.append(name)
            lines.append(f"| {name} ({task}) | {c.tier} | {', '.join(c.tasks)} | {miss:.1%} | "
                         f"{'yes' if ok else 'DROPPED'}{' (missing = an answer)' if c.missing_is_answer else ''} |")
        meta[task] = keep
    out.to_parquet(work / "checks.parquet", index=False)
    (work / "checks_meta.json").write_text(json.dumps(meta, indent=1))
    (work / "checks_report.md").write_text("\n".join(lines) + "\n")
    return meta
