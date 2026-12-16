"""python lastyear/qwen_step.py --graph GRAPH --out FOLDER [--model Qwen/Qwen3.8-27B] [--reasoning off]
       [--backend vllm]
       [--tasks irrigation crop fallow] [--picks random kmedoids] [--budgets 1 5 10] [--seeds 2]
       [--hard-share 10] [--max-hard 2000] [--calib 300] [--report-only]

LLM reasoning over the knowledge graph, on top of lastyear_test.py (same pool, picks and Copy + F + G model).

For every task, pick, budget and seed:
1 Copy + F + G gives every field a probability for each class (last year's label as prior, see lastyear_test.py).
2 Hard fields: among the fields not picked, the --hard-share % where Copy + F + G is least sure (at most --max-hard).
3 Each hard field's facts are taken from the knowledge graph and given to Qwen as JSON, with nothing from this
  year's survey except the labels of the picked fields:
    history back to the first year in the graph (crop, irrigation method, land-use group) and how many years in a
      row it kept last year's state; size, county, catchment elevation, rain and temperature;
    how much its satellite picture changed since last year (level and percentile among fields);
    its water: rights, earliest priority year, kinds of source, kinds of right, uses, flow, canal delivery area;
    linked picked fields (touching, same place of use / right / source / canal, 10 nearest): their label now, how
      many changed since last year and to what; fields touching it: last year's labels, how many changed the year
      before; the share of picked fields that changed since last year;
    the statistical model (Copy + F + G): top 3 classes and its probability that the field changed.
  The question: did the field change since last year, and what is it now? Qwen fills a fixed answer form (a JSON
  schema the server enforces, so every answer parses): history_pattern, change_due (yes / no / unclear),
  satellite_signal (change / no change / unknown), other_evidence, changed (yes / no), answer (one of the
  classes), confidence, reason. With --reasoning low (default) it thinks before filling the form.
4 Combined: log P(Copy + F + G) + w log P(Qwen), where P(Qwen) gives the answer its confidence (kept within
  0.05..0.95) and splits the rest over the other classes. w is chosen from 0, 0.25, 0.5, 1, 2, 4 by accuracy on
  calibration fields: half the picked fields are held out (Copy + F + G refit on the other half, their labels
  hidden from the linked-field counts), and the --calib held-out fields the model is least sure about are asked
  exactly like hard fields.
  Also reported: w = 1, and Qwen alone on the hard fields.
Scores as lastyear_test.py (full macro-F1 and accuracy; accuracy on changed fields not picked) plus accuracy on the
hard fields.

On Rivanna: lastyear/run_qwen.sbatch starts a vLLM server on one GPU and runs this script against it.
Model: Qwen3.8-27B (Aug 2026, BF16, about 56 GB: two A100s of 40 or 80 GB, vLLM >= 0.17). Qwen4-35B-A3B also
works (--model Qwen/Qwen4-35B-A3B-FP8) but needs an H100 / H200 and vLLM >= 0.36.
--reasoning low (default) lets Qwen think before answering; off answers directly (faster). Answers are greedy
(temperature 0) so a rerun gives the same answer.
Backends: vllm (runs the model in this job, needs a GPU and `pip install vllm`), openai (a running OpenAI-compatible
server, e.g. `vllm serve MODEL`, at --api-base), rule (no model: answers the model's estimate; only to test the
pipeline). Answers are cached in FOLDER/qwen/cache.jsonl by model and prompt, so a stopped job does not ask again.
Outputs in FOLDER/qwen: qwen_<task>.csv, examples_<task>.md (prompts, answers, true labels),
answers_<task>_<pick>_<budget>_<seed>.parquet (every answer and its form, the model's estimate, the truth), and
qwen.md with scores and the check "Does Qwen reason?": how often it keeps last year's label, precision and recall
of its "changed", accuracy on truly changed fields, the true change rate behind each value of its evidence steps
(grounded?), and whether satellite_signal follows the percentile it was given (faithful?).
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

# With a model server (openai) or no model (rule), the GPU belongs to the server: keep this script's own work
# (nearest fields, the classifier) on the CPU, before torch is imported.
_argv = sys.argv[1:]
_backend = _argv[_argv.index("--backend") + 1] if "--backend" in _argv[:-1] else "vllm"
if _backend != "vllm":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp

import lastyear_test as ly
from common import edges
from fg_network import scores
from kg_attr_test import kind, water_chain

PROMPT_VERSION = "structured-v1"
TASK_THING = {"irrigation": "irrigation method", "crop": "crop", "fallow": "fallow status (Fallow or Not fallow)"}
SYSTEM = (
    "You are an agronomist who knows Utah farming, crop rotations, water rights and irrigation. You get one farm "
    "field's facts from a knowledge graph as JSON and decide its state this year. Work through the steps of the "
    "answer form in order and base each step on the facts given and on your agronomic knowledge:\n"
    "1 history_pattern: what the field's history shows (for example how many years in the same state).\n"
    "2 change_due: whether a change is due from that history (rotation, stand age, fallowing): yes, no or unclear.\n"
    "3 satellite_signal: what the satellite change says: change, no change or unknown.\n"
    "4 other_evidence: what water, place, linked fields and the statistical model add.\n"
    "5 changed: whether the field's state changed since last year: yes or no.\n"
    "6 answer: the state this year, one of the options. If changed is no, it is last year's state.\n"
    "7 confidence: 0 to 1.  8 reason: one sentence.\n"
    "Answer only with the JSON form.")
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def schema(classes) -> dict:
    """The answer form (JSON schema, enforced by the server): reasoning steps first, the answer after them."""
    return {"type": "object", "additionalProperties": False,
            "properties": {
                "history_pattern": {"type": "string"},
                "change_due": {"type": "string", "enum": ["yes", "no", "unclear"]},
                "satellite_signal": {"type": "string", "enum": ["change", "no change", "unknown"]},
                "other_evidence": {"type": "string"},
                "changed": {"type": "string", "enum": ["yes", "no"]},
                "answer": {"type": "string", "enum": [str(c) for c in classes]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "reason": {"type": "string"}},
            "required": ["history_pattern", "change_due", "satellite_signal", "other_evidence", "changed", "answer",
                         "confidence", "reason"]}


# ---------------------------------------------------------------- facts from the knowledge graph
def history(graph: Path, ids: pd.Series, year: int, depth: int = 6):
    """List of DataFrames (one per year back, as far as the graph goes): crop, method, landuse group."""
    py = pq.read_table(graph / "edges" / "previous_year.parquet").to_pandas()
    py = py[(py.src_type == "field") & (py.dst_type == "field")]
    fl = pq.read_table(graph / "nodes" / "field.parquet",
                       columns=["id", "year", "Description", "IRR_Method", "LU_Group"]).to_pandas()
    cur = pd.Series(ids.to_numpy())
    out = []
    for d in range(1, depth + 1):
        e = py[py.year_old == year - d].sort_values("iou", ascending=False).drop_duplicates("src")
        if e.empty:
            break
        cur = cur.map(e.set_index("src").dst)
        o = fl[fl.year == year - d].drop_duplicates("id").set_index("id")
        out.append(pd.DataFrame({"crop": cur.map(o.Description), "method": cur.map(o.IRR_Method),
                                 "lu": cur.map(o.LU_Group)}))
    return out


def water_facts(graph: Path, f: pd.DataFrame):
    """One dict per field about its water (from the water-right chain)."""
    fp, fr, rp = water_chain(graph, f.id)
    n = len(f)
    deliv = f.id.isin(edges(graph, "covers", "delivery_area", "field").dst).to_numpy()
    has_pou = np.isin(np.arange(n), fp.row)
    out = [{"water_rights": 0, "place_of_use": bool(has_pou[r]), "canal_delivery_area": bool(deliv[r])}
           for r in range(n)]
    if len(rp):
        rp = rp.assign(kind=rp.TYPE.map(kind),
                       yr=pd.to_numeric(rp.PRIORITY.astype(str).str[:4], errors="coerce"),
                       cfs=pd.to_numeric(rp.CFS, errors="coerce"))
        names = {"well": "well", "surface": "river or canal", "spring": "spring", "other": "other"}
        for r, g in rp.groupby("row"):
            yr = g.yr[(g.yr >= 1800) & (g.yr <= 2030)]
            pts = g.drop_duplicates("point")
            out[r].update({
                "water_rights": int(g.right.nunique()),
                "earliest_priority_year": int(yr.min()) if len(yr) else None,
                "sources": {names[k]: int(c) for k, c in pts.kind.value_counts().items()},
                "right_types": sorted(set(g.TYPE_OF_RIGHT.dropna().astype(str)))[:4],
                "use_codes": "".join(sorted(set("".join(g.USES.dropna().astype(str))))),
                "total_flow_cfs": round(float(pts.cfs.sum()), 2)})
    return out


def place_facts(graph: Path, f: pd.DataFrame, year: int):
    fl = pq.read_table(graph / "nodes" / "field.parquet", columns=["id", "year", "Acres", "County"]).to_pandas()
    fl = fl[fl.year == year].drop_duplicates("id").set_index("id")
    cc = ["MinElevSmo", "precip_mm_yr", "temp_c_yr"]
    cat = pq.read_table(graph / "nodes" / "catchment.parquet", columns=["id"] + cc).to_pandas()
    ct = edges(graph, "contains", "catchment", "field").rename(columns={"src": "id", "dst": "field"})
    ct = ct.drop_duplicates("field").merge(cat, on="id").set_index("field").reindex(f.id)
    num = lambda s, k=1.0, d=1: [None if not np.isfinite(v) else round(float(v) * k, d)
                                 for v in pd.to_numeric(s, errors="coerce").to_numpy()]
    ac, el, pr, te = num(fl.Acres.reindex(f.id)), num(ct.MinElevSmo, 0.01, 0), num(ct.precip_mm_yr, 1, 0), \
        num(ct.temp_c_yr)
    co = fl.County.reindex(f.id).astype(str).to_numpy()
    return [{"acres": a, "county": c, "catchment": {"elevation_m": e, "rain_mm_per_year": p, "mean_temp_c": t}}
            for a, c, e, p, t in zip(ac, co, el, pr, te)]


def link_mats(S):
    """Sparse n x n matrices: touching, shared group (place of use, right, source, canal), 10 nearest."""
    n, links = S["n"], S["links"]
    i, j = links["touching"]
    T = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    mats = []
    for name, (r, g) in links.items():
        if name == "touching" or not len(g):
            continue
        mats.append(sp.csr_matrix((np.ones(len(r)), (r, g)), shape=(n, g.max() + 1)))
    M = sp.hstack(mats).tocsr() if mats else sp.csr_matrix((n, 1))
    Inb = S["Inb"]
    K = sp.csr_matrix((np.ones(Inb.size), (np.repeat(np.arange(n), Inb.shape[1]), Inb.ravel())), shape=(n, n))
    return T, M, K


def tally(labels) -> dict:
    return {str(k): int(c) for k, c in pd.Series(labels, dtype=object).value_counts().items()}


def fallow_of(crop):
    return None if crop is None or (isinstance(crop, float) and np.isnan(crop)) else (
        "Fallow" if str(crop).strip() == "Fallow/Idle" else "Not fallow")


class Facts:
    """The knowledge-graph facts of every field, and the prompt (facts as JSON) for one field."""

    def __init__(self, S, graph, year, tasks):
        f = S["f"]
        self.S, self.year = S, year
        self.hist = history(graph, f.id, year)
        self.water = water_facts(graph, f)
        self.place = place_facts(graph, f, year)
        self.T, self.M, self.K = link_mats(S)
        ch = S["L"].ae_change.to_numpy()
        ok = np.isfinite(ch)                     # any field with a field last year (even a non-farm one)
        self.change_pct = np.full(S["n"], np.nan)
        self.change_pct[np.flatnonzero(ok)] = pd.Series(ch[ok]).rank(pct=True).to_numpy()
        self.last = {t: np.asarray(ly.task_label(S["L"].fillna({"Description": "", "IRR_Method": ""}), t), dtype=object)
                     for t in tasks}
        for t in tasks:
            self.last[t][~S["has"]] = None
        self.seq = {}                            # per task: the field's state 1, 2, ... years back
        for t in tasks:
            cols = []
            for H in self.hist:
                v = H.method if t == "irrigation" else H.crop
                cols.append(v.map(fallow_of) if t == "fallow" else v.where(v.notna(), None))
            self.seq[t] = np.stack([c.to_numpy(dtype=object) for c in cols], 1) if cols else \
                np.empty((S["n"], 0), dtype=object)
        self.run = {t: self.run_length(self.seq[t]) for t in tasks}
        # did each field change between 2 and 1 years back (None if unknown)
        self.prev_change = {t: np.array([None if (q.shape[0] < 2 or q[0] is None or q[1] is None) else bool(q[0] != q[1])
                                         for q in self.seq[t]], dtype=object) if self.seq[t].shape[1] >= 2 else
                            np.full(S["n"], None, dtype=object) for t in tasks}

    @staticmethod
    def run_length(seq):
        out = np.zeros(len(seq), int)
        for r, q in enumerate(seq):
            if len(q) and q[0] is not None:
                k = 1
                while k < len(q) and q[k] == q[0]:
                    k += 1
                out[r] = k
        return out

    @staticmethod
    def changed_share(copy, mask, yi):
        """Share of the picked fields (with a last year) whose label changed since last year."""
        ok = mask & (copy != -2)
        return round(float(np.mean(copy[ok] != yi[ok])), 3) if ok.any() else None

    def facts(self, task, r, mask, yi, classes, post, copy, share) -> dict:
        hist = []
        for d, H in enumerate(self.hist, 1):
            c = H.crop.iloc[r]
            hist.append({"year": self.year - d} | ({"record": "none"} if pd.isna(c) else
                        {"crop": c, "irrigation": H.method.iloc[r], "land_use": H.lu.iloc[r]}))
        p = self.change_pct[r]
        sat = {"level": "no picture last year"} if not np.isfinite(p) else {
            "level": "large" if p > 0.9 else "moderate" if p > 0.6 else "small",
            "percentile_among_fields": round(float(p), 2)}
        linked = set(self.T[r].indices) | set((self.M[r] @ self.M.T).indices) | set(self.K[r].indices)
        linked.discard(r)
        lk = [j for j in linked if mask[j]]
        now_l = [str(classes[yi[j]]) for j in lk]
        chg_l = [str(classes[yi[j]]) for j in lk if self.last[task][j] not in ("", "nan", None)
                 and self.last[task][j] != classes[yi[j]]]
        tj = self.T[r].indices
        top = np.argsort(-post[r])[:3]
        thing = TASK_THING[task]
        out = {
            "field": self.place[r],
            "history": hist,
            f"years_in_a_row_with_last_years_{task}": int(self.run[task][r]),
            "satellite_change_since_last_year": sat,
            "water": self.water[r],
            "linked_fields_surveyed_this_year": {
                "count": len(lk), f"{task}_now": tally(now_l),
                "changed_since_last_year": len(chg_l), "changed_to": tally(chg_l)},
            "touching_fields": {
                f"{task}_last_year": tally([self.last[task][j] for j in tj
                                           if self.last[task][j] not in ("", "nan", None)]),
                "changed_the_year_before": int(sum(1 for j in tj if self.prev_change[task][j] is True)),
                "count": int(len(tj))},
            f"share_of_surveyed_fields_whose_{task}_changed_since_last_year": share,
            "statistical_model": {"top_3": {str(classes[c]): round(float(post[r, c]), 2) for c in top},
                                  "probability_changed": round(float(1 - post[r, copy[r]]), 2) if copy[r] >= 0
                                  else 1.0 if copy[r] == -1 else None},
        }
        return out

    def prompt(self, task, r, mask, yi, classes, post, copy, share) -> str:
        return (f"Task: decide this field's {TASK_THING[task]} in {self.year}: did it change since last year, and "
                f"what is it now?\nOptions: {'; '.join(map(str, classes))}\n\nField facts (JSON):\n"
                + json.dumps(self.facts(task, r, mask, yi, classes, post, copy, share), indent=1, default=str))


# ---------------------------------------------------------------- the model
class Asker:
    def __init__(self, a, cache: Path):
        self.a, self.cache_path = a, cache
        self.cache = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                try:
                    x = json.loads(line)
                    self.cache[x["key"]] = x["text"]
                except Exception:
                    pass
        self.llm = None

    def key(self, prompt, sch):
        return hashlib.sha1("\n".join([PROMPT_VERSION, self.a.model, self.a.reasoning, json.dumps(sch), prompt])
                            .encode()).hexdigest()

    def template_kwargs(self):
        """Thinking control: Qwen4 takes reasoning_effort (off, low, high, xhigh); Qwen3 / 3.x take enable_thinking."""
        m = self.a.model.lower()
        if "qwen4" in m:
            return {"reasoning_effort": self.a.reasoning}
        if "qwen3" in m:
            return {"enable_thinking": self.a.reasoning != "off"}
        return {}

    def max_tokens(self):
        return self.a.max_tokens or (600 if self.a.reasoning == "off" else 4096)

    def ask(self, prompts, sch):
        keys = [self.key(p, sch) for p in prompts]
        if self.a.backend == "rule":             # test answers are never cached
            return self._run(prompts, sch)
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            texts = self._run([prompts[i] for i in todo], sch)
            with self.cache_path.open("a") as fh:
                for i, t in zip(todo, texts):
                    self.cache[keys[i]] = t
                    fh.write(json.dumps({"key": keys[i], "text": t}) + "\n")
        return [self.cache[k] for k in keys]

    def _run(self, prompts, sch):
        b = self.a.backend
        conv = lambda p: [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
        if b == "rule":                          # no model: fills the form from the statistical model's estimate
            out = []
            for p in prompts:
                fx = json.loads(p.split("Field facts (JSON):\n", 1)[1])
                top = next(iter(fx["statistical_model"]["top_3"]))
                out.append(json.dumps({"history_pattern": "", "change_due": "unclear", "satellite_signal": "unknown",
                                       "other_evidence": "", "changed": "no", "answer": top, "confidence": 0.6,
                                       "reason": "statistical model estimate"}))
            return out
        if b == "vllm":
            from vllm import LLM, SamplingParams
            if self.llm is None:
                self.llm = LLM(model=self.a.model, max_model_len=self.a.max_len, gpu_memory_utilization=0.9,
                               tensor_parallel_size=self.a.tp, trust_remote_code=True)
            try:
                from vllm.sampling_params import StructuredOutputsParams
                spar = SamplingParams(temperature=0.0, max_tokens=self.max_tokens(),
                                      structured_outputs=StructuredOutputsParams(json=sch))
            except ImportError:                  # older vLLM
                from vllm.sampling_params import GuidedDecodingParams
                spar = SamplingParams(temperature=0.0, max_tokens=self.max_tokens(),
                                      guided_decoding=GuidedDecodingParams(json=sch))
            ct = self.template_kwargs()
            kw = {"chat_template_kwargs": ct} if ct else {}
            res = self.llm.chat([conv(p) for p in prompts], spar, use_tqdm=True, **kw)
            return [r.outputs[0].text for r in res]
        import requests
        from concurrent.futures import ThreadPoolExecutor

        def one(p):
            body = {"model": self.a.model, "messages": conv(p), "temperature": 0, "max_tokens": self.max_tokens(),
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "field_answer", "schema": sch, "strict": True}}}
            ct = self.template_kwargs()
            if ct:
                body["chat_template_kwargs"] = ct
            if "qwen3" in self.a.model.lower() and self.a.reasoning != "off":
                body["reasoning_effort"] = {"low": "low", "high": "medium", "xhigh": "xhigh"}[self.a.reasoning]
            for t in range(4):
                try:
                    r = requests.post(self.a.api_base.rstrip("/") + "/chat/completions", json=body, timeout=600)
                    return r.json()["choices"][0]["message"]["content"] or ""
                except Exception:
                    time.sleep(2 ** t)
            return ""
        with ThreadPoolExecutor(self.a.workers) as ex:
            return list(ex.map(one, prompts))


FORM = ["history_pattern", "change_due", "satellite_signal", "other_evidence", "changed", "reason"]


def parse(text: str, classes) -> dict:
    """The filled form: class index (-1 if none), confidence (0.05..0.95) and the reasoning steps."""
    low = {str(c).lower(): i for i, c in enumerate(classes)}
    x = {}
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).split("</think>")[-1]
    try:
        x = json.loads(text)
    except Exception:
        objs = re.findall(r"\{.*\}", text, re.S)
        for o in objs[::-1]:
            try:
                x = json.loads(o)
                break
            except Exception:
                pass
    ans = str(x.get("answer", ""))
    i = low.get(ans.strip().lower(), -1)
    if i < 0 and ans:
        hits = [(len(c), j) for c, j in low.items() if c and c in ans.lower()]
        i = max(hits)[1] if hits else -1
    try:
        conf = float(x.get("confidence", 0.6))
    except Exception:
        conf = 0.6
    out = {"ans": i, "conf": float(np.clip(conf if np.isfinite(conf) else 0.6, 0.05, 0.95)), "ok": i >= 0}
    out.update({k: str(x.get(k, "")) for k in FORM})
    return out


def llm_dist(ans, conf, C):
    Q = np.full((len(ans), C), 1.0 / C)
    for r, (i, c) in enumerate(zip(ans, conf)):
        if i >= 0:
            Q[r] = (1 - c) / max(C - 1, 1)
            Q[r, i] = c
    return Q


# ---------------------------------------------------------------- run
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="same folder as lastyear_test.py (reuses its caches)")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--tasks", nargs="+", default=ly.TASKS, choices=ly.TASKS)
    ap.add_argument("--picks", nargs="+", default=["random", "kmedoids"], choices=["random", "kmedoids", "change"])
    ap.add_argument("--budgets", type=float, nargs="+", default=[1, 5, 10])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--hard-share", type=float, default=10)
    ap.add_argument("--max-hard", type=int, default=2000)
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--reasoning", default="low", choices=["off", "low", "high", "xhigh"],
                    help="thinking before answering (Qwen4 reasoning_effort; Qwen3 on unless off)")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "openai", "rule"])
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tp", type=int, default=2, help="GPUs for one model (vllm tensor parallel)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=0, help="0: 600 without thinking, 4096 with")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    qd = a.out / "qwen"
    qd.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        return report(qd)

    t0 = time.time()
    log = lambda m: print(f"{m}  ({time.time() - t0:.0f} s)", flush=True)
    S = ly.prepare(a.graph, a.year, a.out, a.tasks, log=log)
    F = Facts(S, a.graph, a.year, a.tasks)
    log("facts ready")
    asker = Asker(a, qd / "cache.jsonl")
    n = S["n"]
    for task in a.tasks:
        d = S["T"][task]
        yi, classes, C = d["yi"], d["classes"], d["C"]
        path = qd / f"qwen_{task}.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        rows = old.to_dict("records")
        done = set(zip(old.pick, old.budget, old.seed)) if len(old) else set()
        examples = []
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
                    nh = min(a.max_hard, int(round(a.hard_share / 100 * (n - k))))
                    hard = np.argsort(-unsure)[:nh]
                    hard = hard[unsure[hard] >= 0]
                    rng = np.random.default_rng(s)
                    # calibration: half the picked fields are held out (treated as unknown), Copy + F + G is refit on
                    # the other half, and the --calib held-out fields it is least sure about are asked exactly like
                    # hard fields, so they look like the hard fields
                    hold = rng.choice(sel, min(len(sel) // 2, 3 * a.calib), replace=False)
                    mask2 = mask.copy()
                    mask2[hold] = False
                    post2 = ly.cfg_proba(S, task, np.flatnonzero(mask2), s)[0] if len(hold) else post
                    cal = hold[np.argsort(post2[hold].max(1))[:a.calib]]
                    cp = d["copy"]
                    sch = schema(classes)
                    p_h = [F.prompt(task, r, mask, yi, classes, post, cp, F.changed_share(cp, mask, yi)) for r in hard]
                    p_c = [F.prompt(task, r, mask2, yi, classes, post2, cp, F.changed_share(cp, mask2, yi))
                           for r in cal]
                    texts = asker.ask(p_h + p_c, sch)
                    parsed = [parse(t, classes) for t in texts]
                    ans = np.array([x["ans"] for x in parsed], dtype=int)
                    conf = np.array([x["conf"] for x in parsed])
                    Qh = llm_dist(ans[:len(hard)], conf[:len(hard)], C)
                    Qc = llm_dist(ans[len(hard):], conf[len(hard):], C)
                    acc_w = [np.mean((np.log(post2[cal]) + w * np.log(Qc)).argmax(1) == yi[cal]) if len(cal) else 0
                             for w in W_GRID]
                    w_best = W_GRID[int(np.argmax(acc_w))]
                    base = post.argmax(1)
                    preds = {"COPY": np.where(cp >= 0, cp, base), "CFG": base}
                    for nm, w in (("QW", w_best), ("Q1", 1.0)):
                        p = base.copy()
                        p[hard] = (np.log(post[hard]) + w * np.log(Qh)).argmax(1)
                        preds[nm] = p
                    p = base.copy()
                    ok = ans[:len(hard)] >= 0
                    p[hard[ok]] = ans[:len(hard)][ok]
                    preds["QA"] = p
                    # every answer, with the facts it saw and the truth, for the reasoning analysis
                    rr = np.concatenate([hard, cal])
                    pp = np.concatenate([post[hard], post2[cal]]) if len(cal) else post[hard]
                    lastc = cp[rr]
                    A = pd.DataFrame({
                        "pick": pname, "budget": b, "seed": s, "set": ["hard"] * len(hard) + ["calib"] * len(cal),
                        "field": S["f"].id.iloc[rr].to_numpy(),
                        "last": [None if c == -2 else str(F.last[task][r]) for c, r in zip(lastc, rr)],
                        "years_same": F.run[task][rr],
                        "sat_pct": F.change_pct[rr],
                        "model_top": classes[pp.argmax(1)], "model_p": pp.max(1),
                        "model_p_change": [1 - pp[i, c] if c >= 0 else np.nan for i, c in enumerate(lastc)],
                        "qwen": [classes[i] if i >= 0 else None for i in ans], "qwen_conf": conf,
                        **{f: [x[f] for x in parsed] for f in FORM},
                        "true": classes[yi[rr]], "true_changed": d["changed"][rr], "has_last": lastc != -2,
                        "combined": np.concatenate([preds["QW"][hard], (np.log(post2[cal]) + w_best * np.log(Qc))
                                                    .argmax(1)]) if len(cal) else preds["QW"][hard]})
                    A["combined"] = classes[A.combined.to_numpy()]
                    A.to_parquet(qd / f"answers_{task}_{pname}_{b:g}_{s}.parquet", index=False)
                    row = {"pick": pname, "budget": b, "seed": s, "k": k, "n": n, "hard": len(hard), "w": w_best,
                           "parsed": float(np.mean(ans >= 0)) if len(ans) else np.nan,
                           "hard_changed": float(d["changed"][hard].mean()) if len(hard) else np.nan}
                    ch = d["changed"] & ~mask
                    for m, p in preds.items():
                        full = p.copy()
                        full[sel] = yi[sel]
                        row[f"f1_{m}"], row[f"minor_{m}"], row[f"acc_{m}"] = scores(yi, full, d["keep"], d["minor"])
                        row[f"chacc_{m}"] = float(np.mean(p[ch] == yi[ch])) if ch.any() else np.nan
                        row[f"hacc_{m}"] = float(np.mean(p[hard] == yi[hard])) if len(hard) else np.nan
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(path, index=False)
                    if not examples:
                        for r, pr_, tx in list(zip(hard, p_h, texts))[:20]:
                            examples.append(f"### field {S['f'].id.iloc[r]} (true: {classes[yi[r]]}, last year: "
                                            f"{F.last[task][r]})\n\n```\n{pr_}\n```\n\nAnswer:\n\n```json\n"
                                            f"{tx.strip()}\n```\n")
                        (qd / f"examples_{task}.md").write_text(f"# Qwen examples: {task}\n\nSystem prompt:\n\n"
                                                                f"```\n{SYSTEM}\n```\n\n" + "\n".join(examples))
                    log(f"{task} {pname} {b:g}% seed {s}: {len(hard)} hard fields, w {w_best}; macro-F1 copy "
                        f"{row['f1_COPY']:.3f}, copy+F+G {row['f1_CFG']:.3f}, +Qwen {row['f1_QW']:.3f}; hard acc "
                        f"{row['hacc_CFG']:.2f} -> {row['hacc_QW']:.2f} (Qwen alone {row['hacc_QA']:.2f})")
    report(qd)


def analysis(qd: Path) -> list:
    """Does Qwen reason? Checks on the saved answers (hard fields only, fields with a last year)."""
    L = ["# Does Qwen reason? (hard fields with a last year, all runs)", ""]
    for task in ly.TASKS:
        fs = sorted(qd.glob(f"answers_{task}_*.parquet"))
        if not fs:
            continue
        A = pd.concat([pd.read_parquet(f) for f in fs])
        A = A[(A.set == "hard") & A.has_last & A.qwen.notna()]
        if A.empty:
            continue
        tc = A.true_changed.astype(bool)
        qc = A.changed == "yes"
        said_new = A.qwen != A["last"]
        mc = A.model_p_change > 0.5
        prec = lambda pr: float((pr & tc).sum() / max(pr.sum(), 1))
        rec = lambda pr: float((pr & tc).sum() / max(tc.sum(), 1))
        L += [f"## {task}", "", f"{len(A)} answers; {tc.mean():.1%} truly changed since last year.", "",
              "| check | Qwen | statistical model |", "|---|---:|---:|",
              f"| answer = last year's label | {np.mean(~said_new):.1%} | {np.mean(A.model_top == A['last']):.1%} |",
              f"| says changed: share | {qc.mean():.1%} | {mc.mean():.1%} |",
              f"| says changed: precision | {prec(qc):.2f} | {prec(mc):.2f} |",
              f"| says changed: recall | {rec(qc):.2f} | {rec(mc):.2f} |",
              f"| right label on truly changed fields | {np.mean(A.qwen[tc] == A.true[tc]):.2f} | "
              f"{np.mean(A.model_top[tc] == A.true[tc]):.2f} |",
              f"| right label on unchanged fields | {np.mean(A.qwen[~tc] == A.true[~tc]):.2f} | "
              f"{np.mean(A.model_top[~tc] == A.true[~tc]):.2f} |",
              f"| 'changed' agrees with its own answer | {np.mean(qc == said_new):.1%} | |", ""]
        # grounded? the true change rate where Qwen states each piece of evidence
        L += ["Is the stated evidence real? True change rate for each value Qwen gave:", "",
              "| step | value | answers | truly changed |", "|---|---|---:|---:|"]
        for col in ("change_due", "satellite_signal", "changed"):
            for v, g in A.groupby(col):
                L.append(f"| {col} | {v} | {len(g)} | {g.true_changed.mean():.1%} |")
        # faithful? does the satellite step follow the satellite percentile it was given
        s = A[np.isfinite(A.sat_pct)]
        if len(s):
            L += ["", "Does satellite_signal follow the satellite percentile it was given? Mean percentile:", ""]
            L += [f"- {v}: {g.sat_pct.mean():.2f} ({len(g)})" for v, g in s.groupby("satellite_signal")]
        ex = A[tc & (A.qwen == A.true)].head(8)
        if len(ex):
            L += ["", "Correctly predicted changes (Qwen's reasons):", ""]
            L += [f"- {r['last']} -> {r.qwen} (model said {r.model_top}): {r.reason}" for _, r in ex.iterrows()]
        L.append("")
    return L


MN = {"CFG": "Copy + F + G", "QW": "+ Qwen (w tuned)", "Q1": "+ Qwen (w 1)",
      "QA": "Qwen alone on hard"}


def report(qd: Path):
    L = ["# Qwen reasoning over the knowledge graph", "",
         "Hard fields = the fields not picked where Copy + F + G is least sure; only they get Qwen's answer. "
         "Mean over seeds.", ""]
    for task in ly.TASKS:
        p = qd / f"qwen_{task}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        hm = d.groupby(["pick", "budget"]).mean(numeric_only=True)
        for metric, title in (("f1", "full macro-F1"), ("acc", "full accuracy"), ("chacc", "accuracy on changed fields"),
                              ("hacc", "accuracy on hard fields")):
            L += [f"## {task}: {title}", "", "| pick | budget | " + " | ".join(MN.values()) + " |",
                  "|---|---:|" + "---:|" * len(MN)]
            for (pk, b), x in hm.iterrows():
                v = [x.get(f"{metric}_{m}", np.nan) for m in MN]
                best = np.nanmax(v)
                L.append(f"| {pk} | {b:g}% | " + " | ".join(f"**{u:.3f}**" if u == best else f"{u:.3f}" for u in v) + " |")
            L.append("")
        L += [f"{task}: hard fields {d.hard.mean():.0f} per run, {d.hard_changed.mean():.1%} of them changed since last "
              f"year; answers parsed {d.parsed.mean():.1%}; w chosen: {', '.join(f'{w:g}' for w in sorted(d.w.unique()))}",
              ""]
    L += analysis(qd)
    (qd / "qwen.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
