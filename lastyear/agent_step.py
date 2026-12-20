"""python lastyear/agent_step.py --graph GRAPH --out FOLDER [--model Qwen/Qwen3.8-27B] [--backend openai]
       [--tasks crop] [--picks random] [--budgets 1] [--seeds 1] [--max-hard 500] [--calib 300]
       [--max-calls 6] [--tools ...] [--tag NAME] [--report-only]

Agent version of qwen_step.py: Qwen collects evidence with tools on the knowledge graph, the orchestrator decides.
Same setting (last year allowed; nothing from this year's survey except the picked labels), same pool, picks,
statistical model (Copy + F + G) and hard fields (the --max-hard fields not picked that the model is least sure about).
Satellite: AlphaEarth only.

1 Evidence collector (Qwen). Per field it gets a card (task, options, last year's label, years in a row) and calls
  tools one at a time (each at most once, at most --max-calls), choosing with a JSON action form the server
  enforces: {"thought", "tool"}. Every tool result gets an id (e1, e2, ...). Then it fills the answer form, citing
  ids: history_pattern, change_due (+ ids), satellite_signal (+ ids), other_evidence, changed, p_changed,
  if_changed_top3 (most likely new labels if it changed), answer, confidence, reason.
  Tools (this year's labels only of picked fields):
    history      every year back: crop, irrigation, land use; years in a row unchanged
    transitions  how fields with the same last-year label (and the same run of years) changed in the graph's past
                 years, and what the picked fields with that last-year label are now
    satellite    AlphaEarth change since last year: level and percentile among fields
    look_alike   the 10 picked fields whose AlphaEarth picture this year is closest: their label now and last year
    neighbours   picked linked fields (touching, same water group, 10 nearest): label now, changed and to what;
                 touching fields last year
    water        water rights, priority, sources, flow, canal delivery area
    place        acres, county, catchment elevation, rain, temperature
    model        the statistical model's top 5 and its probability that the field changed
2 Orchestrator (no LLM) decides in two steps, both fitted on calibration fields (half the picked fields held out,
  model refit on the other half, the --calib least sure ones run through the agent exactly like hard fields):
    did it change?  logistic regression on Qwen's changed and p_changed (split by faithful or not), the model's
                    change probability and the satellite percentile
    to what?        log P(model, last year's label removed) + a log P(past transitions) + b log P(Qwen's top 3),
                    a and b from a small grid
    P(last year's label) = 1 - P(change); P(c) = P(change) P(c | changed); a threshold t on the change is tuned too.
  Faithful = every cited id was received, and satellite_signal agrees with the satellite result (or is unknown if
  the tool was not called).
Compared on the same hard fields: the model, one-shot Qwen (qwen_step.py, from its cache when it was run with the same
settings), the agent's own answer, and the agent + orchestrator.
Outputs in FOLDER/agent[_TAG]: agent_<task>.csv, conv_<task>_<pick>_<budget>_<seed>.jsonl (every conversation),
answers_<task>_*.parquet, examples_<task>.md, agent.md (scores, change detection, new label, tool use, faithfulness).
--tools drops tools for an ablation (use with --tag). Action turns answer without thinking (--act-reasoning off);
the final form uses --reasoning (low). Answers cached in FOLDER/agent[_TAG]/cache.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

_argv = sys.argv[1:]
if "--backend" not in _argv[:-1] or _argv[_argv.index("--backend") + 1] != "vllm":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""    # the GPU belongs to the model server

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import lastyear_test as ly
import qwen_step as qs
import water_supply as ws
from fg_network import scores

VERSION = "agent-v1"
TOOLS = {
    "history": "every year back: crop, irrigation, land use; years in a row unchanged",
    "transitions": "how fields with the same last-year label changed in past years, and what picked fields with "
                   "that last-year label are now",
    "satellite": "how much the field's satellite picture (AlphaEarth) changed since last year",
    "look_alike": "the 10 surveyed fields whose satellite picture this year looks most like this field",
    "neighbours": "surveyed fields linked to it (touching, same water, nearby): label now and changes",
    "water": "water rights, priority year, sources, flow, canal delivery area",
    "place": "acres, county, catchment elevation, rain, temperature",
    "model": "a statistical model's top 5 labels and its probability that the field changed",
    "season": "the field's monthly greenness (NDVI, Sentinel-2) and water use (ET, OpenET), April to October, "
              "this year and last year",
    "soil": "the field's soil, 0-30 cm (POLARIS): texture, sand, clay, organic matter, pH, drainage, water "
            "holding, with uncertainty ranges",
    "supply": "where the field's water comes from (surface or wells), how senior its water right is in the basin, "
              "and the water supply upstream of its source this year and last year: snowpack, reservoir storage, "
              "precipitation (% of normal), river flow",
    "canal": "the canal system the field is on (canals, river at the intake) and what surveyed fields on the same "
             "system grow now, how many changed, and how much of the system was fallow in past years",
}
MONTHS = [4, 5, 6, 7, 8, 9, 10]
MON = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}


def load_season(graph: Path, ids):
    """Monthly NDVI and ET (n x 7 each, NaN if missing) for these field ids, from the field nodes (attach_yearly.py)
    or from features/season_fields_<y>.parquet (field_season.py); None if the graph has neither."""
    nd = [f"ndvi_m{m:02d}" for m in MONTHS]
    et = [f"et_m{m:02d}" for m in MONTHS]
    names = pq.read_schema(graph / "nodes" / "field.parquet").names
    if all(c in names for c in nd):
        t = pq.read_table(graph / "nodes" / "field.parquet", columns=["id"] + [c for c in nd + et if c in names])
        t = t.to_pandas().drop_duplicates("id").set_index("id")
    else:
        parts = sorted((graph / "features").glob("season_fields_*.parquet"))
        if not parts:
            return None
        t = pd.concat([pd.read_parquet(x) for x in parts]).drop_duplicates("field").set_index("field")
    t = t.reindex(pd.Index(ids))
    get = lambda cols: np.stack([pd.to_numeric(t[c], errors="coerce").to_numpy(float) if c in t else
                                 np.full(len(t), np.nan) for c in cols], 1)
    return get(nd), get(et)


SOIL = ["soil_sand_pct", "soil_clay_pct", "soil_om_pct", "soil_ph", "soil_ksat_cmhr", "soil_bd", "soil_theta_s",
        "soil_theta_r", "soil_water_storage"]


def load_soil(graph: Path, ids):
    """POLARIS soil summary (scripts/polaris_soil.py) for these field ids, from the field nodes (--attach) or from
    features/soil_fields.parquet; None if the graph has neither."""
    names = pq.read_schema(graph / "nodes" / "field.parquet").names
    if "soil_sand_pct" in names:
        cols = [c for c in names if c.startswith("soil_")]
        t = pq.read_table(graph / "nodes" / "field.parquet", columns=["id"] + cols).to_pandas()
        t = t.drop_duplicates("id").set_index("id")
    elif (graph / "features" / "soil_fields.parquet").exists():
        t = pd.read_parquet(graph / "features" / "soil_fields.parquet").drop_duplicates("field").set_index("field")
    else:
        return None
    return t.reindex(pd.Index(ids))


def drainage(k):
    """Drainage words from saturated hydraulic conductivity (cm/hr), roughly the USDA classes."""
    return ("very slow" if k < 0.15 else "slow" if k < 0.5 else "moderate" if k < 2 else
            "moderately rapid" if k < 6 else "rapid")


def soil_matrix(T):
    """Standardized soil inputs for the model baselines (log of ksat and organic matter); missing -> 0 plus a flag."""
    Z = np.stack([pd.to_numeric(T[c], errors="coerce").to_numpy(float) if c in T else np.full(len(T), np.nan)
                  for c in SOIL], 1)
    for c in ("soil_ksat_cmhr", "soil_om_pct"):
        i = SOIL.index(c)
        Z[:, i] = np.log10(np.clip(Z[:, i], 1e-3, None))
    Zm = np.isfinite(Z)
    mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
    return np.hstack([np.where(Zm, (Z - mu) / sd, 0.0), (~Zm).any(1, keepdims=True)])


def season_summary(v, e):
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return None
    w = np.where(ok, v, np.nan)
    return {"peak_ndvi": round(float(np.nanmax(w)), 2), "peak_month": MON[MONTHS[int(np.nanargmax(w))]],
            "months_with_ndvi_above_0.5": int((w > 0.5).sum()),
            "drops_over_0.15_(cuttings_or_harvest)": int((np.diff(w) < -0.15).sum()),
            "season_et_mm": round(float(np.nansum(e)), 0) if np.isfinite(e).any() else None}


def season_diff(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.sum() >= 3 else np.nan
SYSTEM = (
    "You are an agronomist who knows Utah farming, crop rotations, water rights and irrigation. You decide one farm "
    "field's state this year from evidence in a knowledge graph. You collect the evidence yourself with tools, one "
    "call at a time, choosing what is most useful next; stop when you have enough. Then fill the answer form: base "
    "every step on the evidence you received (cite its ids, e.g. e1) and on your agronomic knowledge. Do not claim "
    "evidence you did not receive. Reply only with JSON.")
IDS = [f"e{i}" for i in range(1, 10)]


def action_schema(tools):
    return {"type": "object", "additionalProperties": False,
            "properties": {"thought": {"type": "string"},
                           "tool": {"type": "string", "enum": list(tools) + ["answer"]}},
            "required": ["thought", "tool"]}


def final_schema(classes):
    cl = [str(c) for c in classes]
    ids = {"type": "array", "items": {"type": "string", "enum": IDS}, "maxItems": 6}
    return {"type": "object", "additionalProperties": False,
            "properties": {
                "history_pattern": {"type": "string"},
                "change_due": {"type": "string", "enum": ["yes", "no", "unclear"]},
                "change_due_evidence": ids,
                "satellite_signal": {"type": "string", "enum": ["change", "no change", "unknown"]},
                "satellite_evidence": ids,
                "other_evidence": {"type": "string"},
                "changed": {"type": "string", "enum": ["yes", "no"]},
                "p_changed": {"type": "number", "minimum": 0, "maximum": 1},
                "if_changed_top3": {"type": "array", "items": {"type": "string", "enum": cl}, "minItems": 1,
                                    "maxItems": 3},
                "answer": {"type": "string", "enum": cl},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reason": {"type": "string"}},
            "required": ["history_pattern", "change_due", "change_due_evidence", "satellite_signal",
                         "satellite_evidence", "other_evidence", "changed", "p_changed", "if_changed_top3", "answer",
                         "confidence", "reason"]}


# ---------------------------------------------------------------- tools over the knowledge graph
class Tools:
    """Tool results for one task and one view of the picked labels (mask)."""

    def __init__(self, F: qs.Facts, S, task, mask, post, season=None, soil=None, supply=None):
        d = S["T"][task]
        self.season, self.soil, self.supply = season, soil, supply
        if supply is not None:
            r = np.flatnonzero(supply.canal != None)
            self.canal_rows = pd.Series(r).groupby(supply.canal[r]).apply(np.asarray).to_dict()
        self.F, self.S, self.task, self.mask, self.post = F, S, task, mask, post
        self.yi, self.classes, self.copy = d["yi"], d["classes"], d["copy"]
        self.picked = np.flatnonzero(mask)
        X = S["Xnow"][self.picked]
        self.Xp = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        self.trans = Transitions(F.seq[task], F.last[task], mask, self.yi, self.classes)

    def last(self, r):
        return self.F.last[self.task][r]

    def run(self, tool, r):
        return getattr(self, "t_" + tool)(r)

    def t_history(self, r):
        F, out = self.F, []
        for dd, H in enumerate(F.hist, 1):
            c = H.crop.iloc[r]
            out.append({"year": F.year - dd} | ({"record": "none"} if pd.isna(c) else
                       {"crop": c, "irrigation": H.method.iloc[r], "land_use": H.lu.iloc[r]}))
        return {"history": out, f"years_in_a_row_with_last_years_{self.task}": int(F.run[self.task][r])}

    def t_transitions(self, r):
        return self.trans.facts(self.last(r), int(self.F.run[self.task][r]))

    def t_satellite(self, r):
        p = self.F.change_pct[r]
        if not np.isfinite(p):
            return {"level": "no picture last year"}
        return {"level": "large" if p > 0.9 else "moderate" if p > 0.6 else "small",
                "percentile_among_fields": round(float(p), 2)}

    def t_look_alike(self, r):
        x = self.S["Xnow"][r]
        sim = self.Xp @ (x / (np.linalg.norm(x) + 1e-9))
        top = [j for j in self.picked[np.argsort(-sim)] if j != r][:10]
        return {f"{self.task}_now": qs.tally([str(self.classes[self.yi[j]]) for j in top]),
                f"{self.task}_last_year": qs.tally([self.last(j) for j in top if self.last(j) is not None]),
                "similarity_range": [round(float(np.sort(sim)[-min(10, len(sim))]), 2), round(float(sim.max()), 2)]}

    def t_neighbours(self, r):
        F, task, classes, yi = self.F, self.task, self.classes, self.yi
        linked = set(F.T[r].indices) | set((F.M[r] @ F.M.T).indices) | set(F.K[r].indices)
        linked.discard(r)
        lk = [j for j in linked if self.mask[j]]
        chg = [str(classes[yi[j]]) for j in lk if self.last(j) is not None and self.last(j) != classes[yi[j]]]
        tj = F.T[r].indices
        return {"surveyed_linked_fields": {"count": len(lk), f"{task}_now": qs.tally([str(classes[yi[j]]) for j in lk]),
                                           "changed_since_last_year": len(chg), "changed_to": qs.tally(chg)},
                "touching_fields": {"count": int(len(tj)),
                                    f"{task}_last_year": qs.tally([self.last(j) for j in tj
                                                                   if self.last(j) is not None]),
                                    "changed_the_year_before": int(sum(1 for j in tj
                                                                       if F.prev_change[task][j] is True))}}

    def t_water(self, r):
        return self.F.water[r]

    def t_place(self, r):
        return self.F.place[r]

    def t_season(self, r):
        nd, et, nd0, et0 = self.season
        curve = lambda v, e: {"ndvi": {MON[m]: round(float(x), 2) for m, x in zip(MONTHS, v) if np.isfinite(x)},
                              "et_mm": {MON[m]: round(float(x), 0) for m, x in zip(MONTHS, e) if np.isfinite(x)},
                              "summary": season_summary(v, e)}
        out = {"this_year": curve(nd[r], et[r]), "last_year": curve(nd0[r], et0[r])}
        dd = season_diff(nd[r], nd0[r])
        if np.isfinite(dd):
            ok = np.isfinite(nd[r]) & np.isfinite(nd0[r])
            cc = np.corrcoef(nd[r][ok], nd0[r][ok])[0, 1] if ok.sum() >= 3 else np.nan
            out["this_vs_last_year"] = {"mean_abs_ndvi_difference": round(dd, 2),
                                        "curve_correlation": round(float(cc), 2) if np.isfinite(cc) else None}
        return out

    def t_soil(self, r):
        x = self.soil.iloc[r]
        g = lambda c, nd=1: round(float(x[c]), nd) if c in x and pd.notna(x[c]) else None
        if g("soil_sand_pct") is None:
            return {"soil": "no POLARIS value for this field"}
        rng = lambda c, nd=1: [g(c + "_p5", nd), g(c + "_p95", nd)] if g(c + "_p5", nd) is not None else None
        k = g("soil_ksat_cmhr", 2)
        out = {"texture": x.get("soil_texture"), "sand_pct": g("soil_sand_pct"), "clay_pct": g("soil_clay_pct"),
               "silt_pct": round(100 - g("soil_sand_pct") - g("soil_clay_pct"), 1) if g("soil_clay_pct") else None,
               "organic_matter_pct": g("soil_om_pct", 2), "ph": g("soil_ph"),
               "drainage": (drainage(k) + f" (ksat {k} cm/hr)") if k is not None else None,
               "water_holding_m3_per_m3": g("soil_water_storage", 2), "bulk_density_g_cm3": g("soil_bd", 2),
               "uncertainty_p5_p95": {"sand_pct": rng("soil_sand_pct"), "clay_pct": rng("soil_clay_pct"),
                                      "ksat_cm_hr": rng("soil_ksat_cmhr", 2)}}
        return {k2: v for k2, v in out.items() if v is not None}

    def t_supply(self, r):
        return self.supply.facts(r)

    def t_canal(self, r):
        W, key = self.supply, self.supply.canal[r]
        if key is None:
            return {"canal_system": "the field is not in a canal delivery area"}
        info, rows = W.canal_info.get(key, {}), self.canal_rows[key]
        task, classes, yi = self.task, self.classes, self.yi
        sv = [j for j in rows if self.mask[j] and j != r]
        now = [str(classes[yi[j]]) for j in sv]
        chg = [str(classes[yi[j]]) for j in sv if self.last(j) is not None and self.last(j) != classes[yi[j]]]
        out = {"canal_system": key, "canals_upstream": info.get("canals", [])[:4],
               "rivers_at_intake": info.get("rivers", [])[:3], "fields_on_system": int(len(rows)),
               "surveyed_fields_on_system": {"count": len(sv), f"{task}_now": qs.tally(now),
                                             "changed_since_last_year": len(chg), "changed_to": qs.tally(chg)}}
        fal = {}
        for dd, H in enumerate(self.F.hist[:3], 1):
            c = H.crop.iloc[rows].dropna().astype(str)
            if len(c):
                fal[str(self.F.year - dd)] = f"{(c == 'Fallow/Idle').mean():.0%}"
        if fal:
            out["share_of_system_fallow_by_year"] = fal
        return out

    def t_model(self, r):
        p, c = self.post[r], self.copy[r]
        top = np.argsort(-p)[:5]
        return {"top_5": {str(self.classes[i]): round(float(p[i]), 2) for i in top},
                "probability_changed": round(float(1 - p[c]), 2) if c >= 0 else 1.0 if c == -1 else None}


class Transitions:
    """Past changes in the graph: label one year -> the next, for every field and every pair of past years."""

    def __init__(self, seq, last, mask, yi, classes):
        n, D = seq.shape
        R = np.zeros((n, D), int)                 # run length looking back from each column
        for j in range(D - 1, -1, -1):
            v = seq[:, j]
            ok = np.array([x is not None for x in v])
            R[:, j] = ok
            if j + 1 < D:
                same = ok & (v == seq[:, j + 1])
                R[same, j] = R[same, j + 1] + 1
        rows = []
        for o in range(D - 1):
            fr, to = seq[:, o + 1], seq[:, o]
            ok = np.array([a is not None and b is not None for a, b in zip(fr, to)])
            rows.append(pd.DataFrame({"fr": fr[ok], "to": to[ok], "run": np.minimum(R[ok, o + 1], 5)}))
        P = pd.concat(rows) if rows else pd.DataFrame(columns=["fr", "to", "run"])
        self.all = P.groupby(["fr", "to"]).size()
        self.byrun = P.groupby(["fr", "run", "to"]).size()
        pk = np.flatnonzero(mask)
        self.now = pd.DataFrame({"fr": last[pk], "to": classes[yi[pk]]}).dropna().groupby(["fr", "to"]).size()

    @staticmethod
    def _dist(s, key):
        try:
            x = s.loc[key]
        except KeyError:
            return None
        x = x.sort_values(ascending=False)
        n = int(x.sum())
        stay = int(x.get(key if not isinstance(key, tuple) else key[0], 0))
        return {"fields": n, "share_changed": round(1 - stay / n, 2),
                "next_label_shares": {str(k): round(v / n, 2) for k, v in x.head(6).items()}}

    def facts(self, lab, run):
        if lab is None:
            return {"last_year": "no record"}
        out = {"last_year_label": lab,
               "past_years_all_fields_with_this_label": self._dist(self.all, lab),
               f"past_years_fields_with_this_label_{min(run, 5)}_years_in_a_row": self._dist(self.byrun,
                                                                                          (lab, min(run, 5))),
               "surveyed_fields_this_year_with_this_label_last_year": self._dist(self.now, lab)}
        return out

    def vector(self, lab, run, classes):
        """P(next label) over this year's classes from past changes (smoothed), for the orchestrator."""
        v = np.full(len(classes), 0.5)
        if lab is not None:
            for s, key in ((self.byrun, (lab, min(run, 5))), (self.all, lab)):
                try:
                    x = s.loc[key]
                except KeyError:
                    continue
                if x.sum() >= 20:
                    idx = {str(c): i for i, c in enumerate(classes)}
                    for k, c in x.items():
                        if str(k) in idx:
                            v[idx[str(k)]] += c
                    break
        return v / v.sum()


# ---------------------------------------------------------------- the model server
class Chat:
    def __init__(self, a, cache: Path):
        self.a, self.path = a, cache
        self.cache = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                try:
                    x = json.loads(line)
                    self.cache[x["key"]] = x["text"]
                except Exception:
                    pass

    def kwargs(self, reasoning):
        m = self.a.model.lower()
        if "qwen4" in m:
            return {"chat_template_kwargs": {"reasoning_effort": reasoning}}
        if "qwen3" in m:
            out = {"chat_template_kwargs": {"enable_thinking": reasoning != "off"}}
            if reasoning != "off":
                out["reasoning_effort"] = {"low": "low", "high": "medium", "xhigh": "xhigh"}[reasoning]
            return out
        return {}

    def ask(self, convs, schemas, reasoning, max_tokens):
        keys = [hashlib.sha1("\n".join([VERSION, self.a.model, reasoning, json.dumps(s), json.dumps(c)]).encode())
                .hexdigest() for c, s in zip(convs, schemas)]
        if self.a.backend == "rule":
            return [rule_reply(c, s) for c, s in zip(convs, schemas)]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo and self.a.offline:
            raise SystemExit(f"--offline: {len(todo)} of {len(keys)} answers are not in the cache; run with the server")
        if todo:
            import requests
            from concurrent.futures import ThreadPoolExecutor

            def one(i):
                body = {"model": self.a.model, "messages": convs[i], "temperature": 0, "max_tokens": max_tokens,
                        "response_format": {"type": "json_schema",
                                            "json_schema": {"name": "form", "schema": schemas[i], "strict": True}}}
                body.update(self.kwargs(reasoning))
                err = ""
                for t in range(4):
                    try:
                        r = requests.post(self.a.api_base.rstrip("/") + "/chat/completions", json=body, timeout=900)
                        if r.status_code != 200:
                            err = f"HTTP {r.status_code}: {r.text[:300]}"
                        else:
                            return r.json()["choices"][0]["message"]["content"] or "", ""
                    except Exception as e:
                        err = f"{type(e).__name__}: {str(e)[:300]}"
                    time.sleep(2 ** t)
                return "", err
            with ThreadPoolExecutor(self.a.workers) as ex:
                res = list(ex.map(one, todo))
            errs = [e for t, e in res if not t]
            if errs:
                print(f"  {len(errs)} of {len(todo)} requests got no answer; first error: {errs[0] or 'empty reply'}",
                      flush=True)
                if len(errs) == len(todo):
                    raise SystemExit("No answer from the model server at " + self.a.api_base + ": is it running? "
                                     "Check: curl -s " + self.a.api_base + "/models")
            with self.path.open("a") as fh:
                for i, (t, e) in zip(todo, res):
                    if t:                              # empty answers are not cached, so a rerun asks again
                        self.cache[keys[i]] = t
                        fh.write(json.dumps({"key": keys[i], "text": t}) + "\n")
        return [self.cache.get(k, "") for k in keys]


RULE_ORDER = ["model", "history", "season", "transitions", "satellite", "look_alike", "neighbours", "water",
              "place", "soil", "supply", "canal"]


def rule_reply(conv, schema):
    """No model (pipeline test): calls tools in a fixed order, answers from the statistical model's estimate."""
    allowed = schema["properties"].get("tool", {}).get("enum")
    if allowed is not None:
        nxt = [t for t in RULE_ORDER if t in allowed]
        return json.dumps({"thought": "next tool", "tool": nxt[0] if nxt else "answer"})
    text = "\n".join(m["content"] for m in conv if m["role"] == "user")
    m = re.search(r"(e\d) = model result: (\{.*\})", text)
    last = re.search(r"Last year's [^:]*: (.*?)(?: \(|\n)", text)
    last = last.group(1) if last else ""
    opts = schema["properties"]["answer"]["enum"]
    top, pc, eid = [opts[0]], 0.5, []
    if m:
        x = json.loads(m.group(2))
        top = list(x["top_5"]) or top
        pc = x["probability_changed"] if x["probability_changed"] is not None else 0.5
        eid = [m.group(1)]
    alt = [c for c in top if c != last][:3] or [opts[0]]
    ch = pc > 0.5 or last not in opts
    return json.dumps({"history_pattern": "", "change_due": "unclear", "change_due_evidence": [],
                       "satellite_signal": "unknown", "satellite_evidence": [], "other_evidence": "",
                       "changed": "yes" if ch else "no", "p_changed": pc, "if_changed_top3": alt,
                       "answer": alt[0] if ch else last, "confidence": 0.6, "reason": "model estimate (test)",
                       "_cite": eid})


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).split("</think>")[-1]
    try:
        return json.loads(text)
    except Exception:
        for o in re.findall(r"\{.*\}", text, re.S)[::-1]:
            try:
                return json.loads(o)
            except Exception:
                pass
    return {}


# ---------------------------------------------------------------- the agent loop
def card(task, year, classes, lab, run, tools, max_calls):
    thing = qs.TASK_THING[task]
    last = f"Last year's {thing}: " + ("no record" if lab is None else f"{lab} ({run} years in a row)")
    tl = "\n".join(f"- {t}: {TOOLS[t]}" for t in tools)
    return (f"Task: decide this field's {thing} in {year}: did it change since last year, and what is it now?\n"
            f"Options: {'; '.join(map(str, classes))}\n{last}\n\n"
            f"Tools (each at most once, at most {max_calls} calls):\n{tl}\n\n"
            "Reply with the next tool to call, or \"answer\" when you have enough evidence.")


FINAL_ASK = ("Now fill the answer form. Cite the ids (e1, e2, ...) of the evidence each step relies on. "
             "if_changed_top3: the most likely labels if the field changed (not last year's label).")


def run_agent(chat, a, jobs, classes, log):
    """jobs: list of (row, Tools, card text). Runs every conversation in lock step; returns per job a dict."""
    tools = [t for t in TOOLS if t in a.tools]
    st = [{"conv": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": c}], "used": [],
           "thoughts": [], "done": False} for _, _, c in jobs]
    for turn in range(a.max_calls):
        act = [i for i, s in enumerate(st) if not s["done"]]
        if not act:
            break
        schemas = [action_schema([t for t in tools if t not in st[i]["used"]]) for i in act]
        texts = chat.ask([st[i]["conv"] for i in act], schemas, a.act_reasoning, 300)
        for i, tx in zip(act, texts):
            x = parse_json(tx)
            x = x if isinstance(x, dict) else {}
            tool = x.get("tool", "answer")
            s = st[i]
            s["conv"].append({"role": "assistant", "content": tx.strip() or json.dumps({"tool": "answer"})})
            s["thoughts"].append(str(x.get("thought", "")))
            if tool not in tools or tool in s["used"]:
                s["done"] = True
                continue
            r, T, _ = jobs[i]
            s["used"].append(tool)
            res = json.dumps(T.run(tool, r), default=str, separators=(",", ":"))
            s["conv"].append({"role": "user", "content": f"e{len(s['used'])} = {tool} result: {res}"})
        log(f"  turn {turn + 1}: {len(act)} conversations")
    sch = final_schema(classes)
    for s in st:
        s["conv"].append({"role": "user", "content": FINAL_ASK})
    texts = chat.ask([s["conv"] for s in st], [sch] * len(st), a.reasoning,
                     a.max_tokens or (600 if a.reasoning == "off" else 4096))
    for s, tx in zip(st, texts):
        s["conv"].append({"role": "assistant", "content": tx})
        x = parse_json(tx)
        s["form"] = x if isinstance(x, dict) else {}
    return st


def faithful(form, used, sat):
    """Every cited id was received; satellite_signal agrees with the satellite result (unknown if not called)."""
    ids = set(form.get("change_due_evidence", []) or []) | set(form.get("satellite_evidence", []) or [])
    ok_ids = all(re.fullmatch(r"e\d", i) and int(i[1:]) <= len(used) for i in ids)
    sig = form.get("satellite_signal", "unknown")
    if "satellite" not in used:
        ok_sat = sig == "unknown"
    elif not np.isfinite(sat):
        ok_sat = sig == "unknown"
    else:
        ok_sat = (sig == "change" and sat >= 0.6) or (sig == "no change" and sat <= 0.9) or sig == "unknown"
    return bool(ok_ids and ok_sat)


# ---------------------------------------------------------------- the orchestrator
def logistic(X, y, l2=1.0, iters=2000, lr=0.5):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= lr * g
    return w


def change_features(D):
    q = (D.q_changed == "yes").astype(float).to_numpy()
    qp = D.q_p.fillna(0.5).to_numpy()
    fa = D.faithful.astype(float).to_numpy()
    X = np.c_[q * fa, q * (1 - fa), qp * fa, D.model_pc.fillna(0.5), D.sat_pct.fillna(0.5)]
    if "season_diff" in D and D.season_diff.notna().any():      # NDVI curve change since last year
        X = np.c_[X, D.season_diff.fillna(D.season_diff.median()).to_numpy()]
    return X


class Orchestrator:
    """Two steps fitted on calibration fields: did it change (logistic), to what (log-linear, grid)."""
    GRID = [0.0, 0.5, 1.0, 2.0]
    TGRID = [0.5, 0.75, 1.0, 1.5, 2.0]

    def fit(self, D, P, TR, Q3, copy, y):
        ok = copy >= 0
        X, ch = change_features(D), (copy != y)
        self.w = logistic(X[ok], ch[ok].astype(float)) if ok.sum() >= 20 and 0 < ch[ok].mean() < 1 else None
        best, self.ab = -1, (0.0, 0.0)
        idx = np.flatnonzero(ch)
        for a_ in self.GRID:
            for b_ in self.GRID:
                acc = np.mean(self.step2(P, TR, Q3, copy, a_, b_)[idx].argmax(1) == y[idx]) if len(idx) else 0
                if acc > best:
                    best, self.ab = acc, (a_, b_)
        best, self.t = -1, 1.0
        for t in self.TGRID:
            acc = np.mean(self.predict(D, P, TR, Q3, copy, t) == y)
            if acc > best:
                best, self.t = acc, t
        return self

    def p_change(self, D, copy):
        if self.w is None:
            pc = D.model_pc.fillna(0.5).to_numpy()
        else:
            pc = 1 / (1 + np.exp(-np.c_[np.ones(len(D)), change_features(D)] @ self.w))
        return np.where(copy >= 0, pc, 1.0)

    @staticmethod
    def step2(P, TR, Q3, copy, a_, b_):
        s = np.log(P + 1e-9) + a_ * np.log(TR) + b_ * np.log(Q3)
        r = np.flatnonzero(copy >= 0)
        s[r, copy[r]] = -np.inf
        s = np.exp(s - s.max(1, keepdims=True))
        return s / s.sum(1, keepdims=True)

    def predict(self, D, P, TR, Q3, copy, t=None):
        t = self.t if t is None else t
        pc = self.p_change(D, copy)
        P2 = self.step2(P, TR, Q3, copy, *self.ab)
        out = P2.argmax(1)
        keep = (copy >= 0) & ((1 - pc) * t > pc * P2.max(1))
        out[keep] = copy[keep]
        return out


class Decider:
    """Orchestrator v2. Step 1: did it change? Logistic regression on the change evidence (as v1), with the threshold
    chosen on calibration fields for the accuracy of the final answer. Step 2: to what? Qwen's own answer (the agent
    is best at this), else its first other label in if_changed_top3, else the model's top label."""
    GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)

    @staticmethod
    def new_label(D, classes):
        idx = {str(c): i for i, c in enumerate(classes)}
        out = np.full(len(D), -1)
        for r, (last, qa, q3, mt) in enumerate(zip(D["last"], D.q_answer, D.q_top3, D.model_top)):
            for c in [qa] + str(q3 or "").split(",") + [mt]:
                if str(c) in idx and str(c) != str(last):
                    out[r] = idx[str(c)]
                    break
        return out

    def fit(self, D, copy, y, classes):
        ok = copy >= 0
        X, ch = change_features(D), (copy != y)
        self.w = logistic(X[ok], ch[ok].astype(float)) if ok.sum() >= 20 and 0 < ch[ok].mean() < 1 else None
        best, self.th = -1, 0.5
        for th in self.GRID:
            acc = np.mean(self.predict(D, copy, classes, th) == y)
            if acc > best:
                best, self.th = acc, float(th)
        return self

    def p_change(self, D, copy):
        if self.w is None:
            pc = D.model_pc.fillna(0.5).to_numpy()
        else:
            pc = 1 / (1 + np.exp(-np.c_[np.ones(len(D)), change_features(D)] @ self.w))
        return np.where(copy >= 0, pc, 1.0)

    def predict(self, D, copy, classes, th=None):
        th = self.th if th is None else th
        new = self.new_label(D, classes)
        out = np.where(new >= 0, new, copy)
        keep = (copy >= 0) & ((self.p_change(D, copy) < th) | (new < 0))
        out[keep] = copy[keep]
        return out


def num(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def top3_dist(forms, classes, C):
    idx = {str(c): i for i, c in enumerate(classes)}
    Q = np.full((len(forms), C), 0.02)
    for r, f in enumerate(forms):
        for c, w in zip(f.get("if_changed_top3", []) or [], (0.6, 0.25, 0.15)):
            if str(c) in idx:
                Q[r, idx[str(c)]] += w
    return Q / Q.sum(1, keepdims=True)


# ---------------------------------------------------------------- run
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--tasks", nargs="+", default=["crop"], choices=ly.TASKS)
    ap.add_argument("--picks", nargs="+", default=["random"], choices=["random", "kmedoids", "change"])
    ap.add_argument("--budgets", type=float, nargs="+", default=[1])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-hard", type=int, default=500)
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--tools", nargs="+", default=list(TOOLS), choices=list(TOOLS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-oneshot", action="store_true", help="skip one-shot Qwen (qwen_step.py) on the same fields")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--reasoning", default="low", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--act-reasoning", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--backend", default="openai", choices=["openai", "rule"])
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--offline", action="store_true",
                    help="no model server: every answer must already be in the cache (to rerun the orchestrator)")
    ap.add_argument("--redo", action="store_true", help="redo runs already in agent_<task>.csv")
    a = ap.parse_args(argv)
    ad = a.out / ("agent" + (f"_{a.tag}" if a.tag else ""))
    ad.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report(ad)

    if a.backend == "openai" and not a.offline:   # stop early if the server is not up
        import requests
        try:
            requests.get(a.api_base.rstrip("/") + "/models", timeout=10).raise_for_status()
        except Exception as e:
            raise SystemExit(f"Model server not reachable at {a.api_base} ({type(e).__name__}). Start it and wait until "
                             f"curl -s {a.api_base}/models prints the model.")
    t0 = time.time()
    log = lambda m: print(f"{m}  ({time.time() - t0:.0f} s)", flush=True)
    S = ly.prepare(a.graph, a.year, a.out, a.tasks, log=log)
    F = qs.Facts(S, a.graph, a.year, a.tasks)
    sn, sl = load_season(a.graph, S["f"].id), load_season(a.graph, S["L"].old.fillna("none"))
    season = None
    if sn is not None and np.isfinite(sn[0]).any(1).mean() > 0.2:
        season = (sn[0], sn[1], sl[0], sl[1])
        log(f"NDVI / ET: this year {np.isfinite(sn[0]).any(1).mean():.0%} of fields, last year "
            f"{np.isfinite(sl[0]).any(1).mean():.0%}")
        # inputs for the "Model + NDVI/ET" baseline: both years' curves and their difference, standardized
        Z = np.hstack([sn[0], sn[1], sl[0], sl[1], sn[0] - sl[0]])
        Zm = np.isfinite(Z)
        mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
        Z = np.where(Zm, (Z - mu) / sd, 0.0)
        S_nd = dict(S, Xlast=np.hstack([S["Xlast"], Z, (~Zm).any(1, keepdims=True)]).astype(np.float32))
    else:
        log("no NDVI / ET in the graph (field_season.py + attach_yearly.py): the season tool and the NDVI "
            "baseline are left out")
    a.tools = [t for t in a.tools if t != "season" or season is not None]
    soil = load_soil(a.graph, S["f"].id)
    if soil is not None and soil["soil_sand_pct"].notna().mean() > 0.2:
        log(f"POLARIS soil: {soil['soil_sand_pct'].notna().mean():.0%} of fields")
        Zs = soil_matrix(soil)
        S_soil = dict(S, Xlast=np.hstack([S["Xlast"], Zs]).astype(np.float32))
        if season is not None:
            S_ns = dict(S, Xlast=np.hstack([S_nd["Xlast"], Zs]).astype(np.float32))
    else:
        soil = None
        log("no POLARIS soil in the graph (scripts/polaris_soil.py): the soil tool and the soil baseline are left out")
    a.tools = [t for t in a.tools if t != "soil" or soil is not None]
    try:
        supply = ws.Supply(a.graph, S["f"].id, a.year, log=log)
        S_w = dict(S, Xlast=np.hstack([S["Xlast"], supply.matrix()]).astype(np.float32))
        S_r = dict(S, links=dict(S["links"], **supply.groups()),
                   link_names=list(ly.LINKS) + ["canal_system", "same_river"])
    except Exception as e:
        supply = None
        log(f"no water-supply chain ({type(e).__name__}: {e}): the supply and canal tools and the water baselines "
            f"are left out")
    a.tools = [t for t in a.tools if t not in ("supply", "canal") or supply is not None]
    log("facts ready")
    chat = Chat(a, ad / "cache.jsonl")
    one = None if a.no_oneshot else qs.Asker(SimpleNamespace(model=a.model, reasoning=a.reasoning,
                                                             backend=a.backend, api_base=a.api_base,
                                                             workers=a.workers, max_tokens=0, max_len=8192, tp=1),
                                             a.out / "qwen" / "cache.jsonl")
    n = S["n"]
    for task in a.tasks:
        d = S["T"][task]
        yi, classes, C, cp = d["yi"], d["classes"], d["C"], d["copy"]
        path = ad / f"agent_{task}.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        keys_ = {(p_, b_, s_) for p_ in a.picks for b_ in a.budgets for s_ in range(a.seeds)}
        if a.redo and len(old):
            old = old[[k_ not in keys_ for k_ in zip(old.pick, old.budget, old.seed)]]
        rows = old.to_dict("records")
        done = set(zip(old.pick, old.budget, old.seed)) if len(old) else set()
        for pname in a.picks:
            for b in a.budgets:
                k = max(1, round(b / 100 * n))
                for s in range(a.seeds):
                    if (pname, b, s) in done:
                        continue
                    sel = ly.make_pick(S, pname, k, s)
                    mask = np.zeros(n, bool)
                    mask[sel] = True
                    post, _ = ly.cfg_proba(S, task, sel, s)
                    unsure = np.where(mask, -1, 1 - post.max(1))
                    hard = np.argsort(-unsure)[:a.max_hard]
                    hard = hard[unsure[hard] >= 0]
                    rng = np.random.default_rng(s)
                    hold = rng.choice(sel, min(len(sel) // 2, 3 * a.calib), replace=False)
                    mask2 = mask.copy()
                    mask2[hold] = False
                    post2 = ly.cfg_proba(S, task, np.flatnonzero(mask2), s)[0]
                    cal = hold[np.argsort(post2[hold].max(1))[:a.calib]]
                    T1, T2 = (Tools(F, S, task, mask, post, season, soil, supply),
                              Tools(F, S, task, mask2, post2, season, soil, supply))
                    mk = lambda r, T: card(task, a.year, classes, T.last(r), int(F.run[task][r]),
                                           [t for t in TOOLS if t in a.tools], a.max_calls)
                    jobs = [(r, T1, mk(r, T1)) for r in hard] + [(r, T2, mk(r, T2)) for r in cal]
                    log(f"{task} {pname} {b:g}% seed {s}: agent on {len(hard)} hard + {len(cal)} calibration fields")
                    st = run_agent(chat, a, jobs, classes, log)
                    rr = np.concatenate([hard, cal])
                    PP = np.concatenate([post[hard], post2[cal]])
                    idx = {str(c): i for i, c in enumerate(classes)}
                    forms = [x["form"] for x in st]
                    D = pd.DataFrame({
                        "set": ["hard"] * len(hard) + ["calib"] * len(cal),
                        "field": S["f"].id.iloc[rr].to_numpy(),
                        "last": [F.last[task][r] for r in rr], "last_idx": cp[rr],
                        "years_same": F.run[task][rr], "sat_pct": F.change_pct[rr],
                        "model_top": classes[PP.argmax(1)],
                        "model_pc": [1 - PP[i, c] if c >= 0 else np.nan for i, c in enumerate(cp[rr])],
                        "tools": [",".join(x["used"]) for x in st], "n_calls": [len(x["used"]) for x in st],
                        "q_changed": [f.get("changed") for f in forms],
                        "q_p": [num(f.get("p_changed")) for f in forms],
                        "q_answer": [f.get("answer") for f in forms],
                        "q_top3": [",".join(map(str, f.get("if_changed_top3", []) or [])) for f in forms],
                        **{k_: [str(f.get(k_, "")) for f in forms] for k_ in
                           ("history_pattern", "change_due", "satellite_signal", "other_evidence", "reason",
                            "change_due_evidence", "satellite_evidence")},
                        "faithful": [faithful(f, x["used"], F.change_pct[r]) for f, x, r in zip(forms, st, rr)],
                        "parsed": [str(f.get("answer")) in idx for f in forms],
                        "true": classes[yi[rr]], "true_changed": d["changed"][rr],
                        "season_diff": [season_diff(season[0][r], season[2][r]) if season else np.nan
                                        for r in rr]})
                    TR = np.stack([T1.trans.vector(F.last[task][r], int(F.run[task][r]), classes) for r in rr])
                    Q3 = top3_dist(forms, classes, C)
                    h, c_ = np.arange(len(hard)), np.arange(len(hard), len(rr))
                    orch = Orchestrator().fit(D.iloc[c_].reset_index(drop=True), PP[c_], TR[c_], Q3[c_], cp[cal],
                                              yi[cal])
                    D["orchestrator_v1"] = classes[np.r_[orch.predict(D.iloc[h].reset_index(drop=True), PP[h], TR[h],
                                                                   Q3[h], cp[hard]),
                                                      orch.predict(D.iloc[c_].reset_index(drop=True), PP[c_], TR[c_],
                                                                   Q3[c_], cp[cal])]]
                    Dh, Dc = D.iloc[h].reset_index(drop=True), D.iloc[c_].reset_index(drop=True)
                    dec = Decider().fit(Dc, cp[cal], yi[cal], classes)
                    D["orchestrator"] = classes[np.r_[dec.predict(Dh, cp[hard], classes),
                                                      dec.predict(Dc, cp[cal], classes)]]
                    D["p_change"] = np.r_[dec.p_change(Dh, cp[hard]), dec.p_change(Dc, cp[cal])]
                    # upper bound only (uses the truth): a perfect change decision + Qwen's new label
                    nl = Decider.new_label(D, classes)
                    tcr = d["changed"][rr]
                    D["upper_bound"] = classes[np.where(tcr & (nl >= 0), nl, np.where(cp[rr] >= 0, cp[rr], yi[rr]))]
                    # one-shot Qwen on the same hard fields (cache of qwen_step.py when run with the same settings)
                    if one is not None and len(hard):
                        share = qs.Facts.changed_share(cp, mask, yi)
                        prs = [F.prompt(task, r, mask, yi, classes, post, cp, share) for r in hard]
                        miss = sum(one.key(p_, qs.schema(classes)) not in one.cache for p_ in prs)
                    if one is not None and len(hard) and a.offline and miss:
                        log(f"  --offline: {miss} one-shot answers not cached, one-shot left out")
                    elif one is not None and len(hard):
                        texts = one.ask(prs, qs.schema(classes))
                        op = [qs.parse(t_, classes) for t_ in texts]
                        D["oneshot"] = [classes[x["ans"]] if x["ans"] >= 0 else None for x in op] + [None] * len(cal)
                        D["oneshot_changed"] = [x["changed"] for x in op] + [None] * len(cal)
                    D.to_parquet(ad / f"answers_{task}_{pname}_{b:g}_{s}.parquet", index=False)
                    with (ad / f"conv_{task}_{pname}_{b:g}_{s}.jsonl").open("w") as fh:
                        for x, r in zip(st, rr):
                            fh.write(json.dumps({"field": S["f"].id.iloc[r], "true": str(classes[yi[r]]),
                                                 "conv": x["conv"]}) + "\n")
                    # scores: only the hard fields get a new answer
                    base = post.argmax(1)
                    Hd = D.iloc[h]
                    as_idx = lambda col: np.array([idx.get(str(v), -1) for v in Hd[col]])
                    # baselines without an LLM (the whole map from one model)
                    preds = {}
                    for nm, X in (("F_NOW", S["Xnow"]), ("F_LAST", S["Xlast"])):
                        seen, P = ly.common.train_proba(X, yi, sel, s)
                        preds[nm] = seen[P.argmax(1)]
                    preds["FG_LAST"] = ly.cfg_proba(S, task, sel, s)[1].argmax(1)
                    preds["CFG"] = base
                    if season is not None:
                        preds["CFGN"] = ly.cfg_proba(S_nd, task, sel, s)[0].argmax(1)
                    if soil is not None:
                        preds["CFGS"] = ly.cfg_proba(S_soil, task, sel, s)[0].argmax(1)
                        if season is not None:
                            preds["CFGNS"] = ly.cfg_proba(S_ns, task, sel, s)[0].argmax(1)
                    if supply is not None:
                        preds["CFGW"] = ly.cfg_proba(S_w, task, sel, s)[0].argmax(1)
                        preds["CFGR"] = ly.cfg_proba(S_r, task, sel, s)[0].argmax(1)
                    for nm, col in (("ONE", "oneshot"), ("AGQ", "q_answer"), ("AG1", "orchestrator_v1"),
                                    ("AG2", "orchestrator")):
                        if col not in Hd:
                            continue
                        p, v = base.copy(), as_idx(col)
                        p[hard[v >= 0]] = v[v >= 0]
                        preds[nm] = p
                    row = {"pick": pname, "budget": b, "seed": s, "k": k, "n": n, "hard": len(hard),
                           "calls": float(Hd.n_calls.mean()), "faithful": float(Hd.faithful.mean()),
                           "parsed": float(Hd.parsed.mean()), "hard_changed": float(Hd.true_changed.mean()),
                           "a": orch.ab[0], "b": orch.ab[1], "t": orch.t, "threshold": dec.th,
                           "hacc_UB": float(np.mean(D.upper_bound.iloc[h] == D.true.iloc[h])) if len(h) else np.nan}
                    ch = d["changed"] & ~mask
                    row["season"] = season is not None
                    row["soil"] = soil is not None
                    row["supply"] = supply is not None
                    for m, p in preds.items():
                        full = p.copy()
                        full[sel] = yi[sel]
                        row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yi, full, d["keep"], d["minor"])
                        row[f"chacc_{m}"] = float(np.mean(p[ch] == yi[ch])) if ch.any() else np.nan
                        row[f"hacc_{m}"] = float(np.mean(p[hard] == yi[hard])) if len(hard) else np.nan
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(path, index=False)
                    ex = [f"### field {S['f'].id.iloc[r]} (true: {classes[yi[r]]}, last year: {F.last[task][r]}, "
                          f"orchestrator: {D.orchestrator.iloc[i]})\n\n"
                          + "\n\n".join(f"**{m['role']}**\n\n```\n{m['content']}\n```" for m in x["conv"][1:])
                          for i, (x, r) in enumerate(zip(st[:15], rr[:15]))]
                    (ad / f"examples_{task}.md").write_text(f"# Agent examples: {task}\n\nSystem:\n\n```\n{SYSTEM}\n```\n\n"
                                                            + "\n\n".join(ex) + "\n")
                    log(f"{task} {pname} {b:g}% seed {s}: hard acc model {row['hacc_CFG']:.3f}"
                        + (f", one-shot {row['hacc_ONE']:.3f}" if "hacc_ONE" in row else "")
                        + f", agent {row['hacc_AGQ']:.3f}, orchestrator v1 {row['hacc_AG1']:.3f}, v2 "
                          f"{row['hacc_AG2']:.3f} (threshold {dec.th:.2f}); "
                          f"{row['calls']:.1f} calls, faithful {row['faithful']:.0%}")
    report(ad)


GROUPS = [
    ("No LLM", {"F_NOW": "AlphaEarth classifier (F)", "F_LAST": "F + last year's labels",
                "FG_LAST": "F + neighbours (G) + last year", "CFG": "Model: F + G + last-year prior",
                "CFGN": "Model + NDVI/ET curves", "CFGS": "Model + POLARIS soil",
                "CFGNS": "Model + NDVI/ET + soil", "CFGW": "Model + upstream water supply",
                "CFGR": "Model + river and canal links (G)"}),
    ("LLM alone", {"ONE": "One-shot Qwen (fixed facts)", "AGQ": "Agent: Qwen's own answer"}),
    ("Agent + orchestrator", {"AG1": "Orchestrator v1 (model picks crop)", "AG2": "Orchestrator v2 (Qwen picks crop)"}),
]
METRICS = [("hacc", "hard fields acc."), ("f1", "full macro-F1"), ("minor", "minority F1"), ("acc", "full acc."),
           ("chacc", "changed fields acc.")]


def report(ad: Path):
    L = ["# Agent: Qwen collects evidence, the orchestrator decides", "",
         "Hard fields = the fields not picked where the model (F + G + last-year prior) is least sure. No-LLM rows "
         "predict every field with one model. LLM and agent rows change only the hard fields and keep the model's "
         "answer elsewhere. Full scores: all fields (picked keep their label). Changed fields: fields not picked whose "
         "label changed since last year. Mean over seeds.", ""]
    for task in ly.TASKS:
        p = ad / f"agent_{task}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        for (pk, b), x in d.groupby(["pick", "budget"]).mean(numeric_only=True).iterrows():
            L += [f"## {task}, {pk} pick, {b:g}% labelled", "",
                  "| group | method | " + " | ".join(t for _, t in METRICS) + " |",
                  "|---|---|" + "---:|" * len(METRICS)]
            cols = {m: [x.get(f"{k}_{m}", np.nan) for k, _ in METRICS] for _, g in GROUPS for m in g}
            best = [np.nanmax([v[i] for v in cols.values()]) for i in range(len(METRICS))]
            for gname, g in GROUPS:
                for m, name in g.items():
                    if np.isnan(cols[m]).all():
                        continue
                    L.append(f"| {gname} | {name} | " + " | ".join(
                        "" if np.isnan(v) else f"**{v:.3f}**" if v == best[i] else f"{v:.3f}"
                        for i, v in enumerate(cols[m])) + " |")
            if "hacc_UB" in x:
                L.append(f"| reference | upper bound: perfect change decision + Qwen's crop (uses the truth) | "
                         f"{x.hacc_UB:.3f} |" + " |" * (len(METRICS) - 1))
            L.append("")
        L += [f"{task}: {d.hard.mean():.0f} hard fields per run ({d.hard_changed.mean():.1%} changed); "
              f"{d.calls.mean():.1f} tool calls per field; faithful {d.faithful.mean():.0%}; parsed "
              f"{d.parsed.mean():.0%}" + (f"; v2 change threshold {d.threshold.mean():.2f}" if "threshold" in d else "")
              + ("; NDVI season tool on" if "season" in d and d.season.all() else "; no NDVI season tool")
              + ("; soil tool on" if "soil" in d and d.soil.all() else "; no soil tool")
              + ("; supply and canal tools on" if "supply" in d and d.supply.all() else "; no supply tools"), ""]
        fs = sorted(ad.glob(f"answers_{task}_*.parquet"))
        if fs:
            L += analysis(pd.concat([pd.read_parquet(f) for f in fs]), task)
    (ad / "agent.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def analysis(A, task):
    A = A[(A.set == "hard") & (A.last_idx >= 0)]
    if A.empty:
        return []
    tc = A.true_changed.astype(bool).to_numpy()
    who = {"Model": (A.model_pc > 0.5, A.model_top), "Agent (Qwen)": (A.q_changed == "yes", A.q_answer),
           "Orchestrator v1": (A.orchestrator_v1 != A["last"], A.orchestrator_v1)
           if "orchestrator_v1" in A else (A.orchestrator != A["last"], A.orchestrator),
           "Orchestrator v2": (A.orchestrator != A["last"], A.orchestrator)}
    if "orchestrator_v1" not in A:
        who.pop("Orchestrator v2")
    if "oneshot" in A:
        who = {"Model": who["Model"], "One-shot Qwen": (A.oneshot_changed == "yes", A.oneshot)} | \
              {k: v for k, v in who.items() if k != "Model"}
    L = [f"### {task}: step 1 (did it change?) and step 2 (to what?), hard fields with a last year", "",
         "| who | says changed | precision | recall | right on changed | right on unchanged |",
         "|---|---:|---:|---:|---:|---:|"]
    for nm, (pr, ans) in who.items():
        pr = np.asarray(pr, bool)
        ans = np.asarray(ans, dtype=object)
        L.append(f"| {nm} | {pr.mean():.0%} | {(pr & tc).sum() / max(pr.sum(), 1):.2f} | "
                 f"{(pr & tc).sum() / max(tc.sum(), 1):.2f} | {np.mean(ans[tc] == A.true.to_numpy()[tc]):.2f} | "
                 f"{np.mean(ans[~tc] == A.true.to_numpy()[~tc]):.2f} |")
    ch = A[tc]
    top = ch.groupby(["last", "true"]).size().sort_values(ascending=False).head(10)
    L += ["", "Which changes, and who gets them right (hard fields that really changed, the 10 most common):", "",
          "| last year -> this year | fields | model | agent (Qwen) | orchestrator v2 |", "|---|---:|---:|---:|---:|"]
    for (la, tr), nn in top.items():
        g = ch[(ch["last"] == la) & (ch.true == tr)]
        L.append(f"| {la} -> {tr} | {nn} | {np.mean(g.model_top == tr):.2f} | {np.mean(g.q_answer == tr):.2f} | "
                 f"{np.mean(g.orchestrator == tr):.2f} |")
    L += ["", "Tool use (share of fields that called it, and how often orchestrator v2 was right then):", "",
          "| tool | called | right when called | right when not |", "|---|---:|---:|---:|"]
    right = (A.orchestrator == A.true).to_numpy()
    for t in TOOLS:
        u = A.tools.str.split(",").apply(lambda x: t in x).to_numpy()
        L.append(f"| {t} | {u.mean():.0%} | {right[u].mean() if u.any() else np.nan:.2f} | "
                 f"{right[~u].mean() if (~u).any() else np.nan:.2f} |")
    first = A.tools.str.split(",").str[0].value_counts(normalize=True).head(4)
    L += ["", "First tool called: " + ", ".join(f"{k} {v:.0%}" for k, v in first.items()), "",
          f"Faithful answers: {A.faithful.mean():.0%}. Qwen's 'changed' true change rate: faithful "
          f"{A[A.faithful & (A.q_changed == 'yes')].true_changed.mean():.0%}, not faithful "
          f"{A[~A.faithful & (A.q_changed == 'yes')].true_changed.mean():.0%}.", ""]
    ex = A[tc & (A.orchestrator == A.true)].head(6)
    if len(ex):
        L += ["Correct changes (Qwen's reason, tools used):", ""]
        L += [f"- {r['last']} -> {r.true} [{r.tools}]: {r.reason}" for _, r in ex.iterrows()]
        L.append("")
    return L


if __name__ == "__main__":
    main()
