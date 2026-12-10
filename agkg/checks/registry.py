"""Check registry. A check is one KG query for (field, year) -> value + missing flag.

kind      num  (binned by quantiles on training rows), cat (categories), vec (a probability vector, used
               linearly: the dynamic neighbour / cross-task checks)
tier      cost tier: 1 attribute lookup, 2 one or two hops, 3 traversal or neighbour predictions
dynamic   value depends on current predictions (recomputed in the outer loop); otherwise cached once
temporal  reads another year of the field (history); left out when the run is --temporal off
missing_is_answer  "missing" is itself an answer (e.g. no serving water right found); such checks are not
               dropped by the missing-rate rule
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

REGISTRY: dict[str, "Check"] = {}


@dataclass
class Check:
    name: str
    tasks: tuple[str, ...]
    tier: int
    kind: str
    fn: Callable
    path: str
    doc: str
    dynamic: bool = False
    missing_is_answer: bool = False
    per_task: bool = False      # value differs by task (e.g. last year's label)
    source_task: str | None = None  # vec checks: whose predictions they read (None = the task itself)
    temporal: bool = False      # reads the field's other years (previous_year history)


def check(name, tasks, tier, kind, path, doc, **kw):
    def deco(fn):
        REGISTRY[name] = Check(name, tuple(tasks), tier, kind, fn, path, doc, **kw)
        return fn
    return deco


def for_task(task: str, names=None) -> list[Check]:
    return [c for n, c in REGISTRY.items() if task in c.tasks and (names is None or n in names)]
