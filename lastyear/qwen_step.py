"""python lastyear/qwen_step.py --graph GRAPH --out FOLDER [--model Qwen/Qwen3.8-27B] [--reasoning off]
       [--backend vllm]
       [--tasks irrigation crop fallow] [--picks random kmedoids] [--budgets 1 5 10] [--seeds 2]
       [--hard-share 10] [--max-hard 2000] [--calib 300] [--report-only]

LLM reasoning over the knowledge graph, on top of lastyear_test.py (same pool, picks and Copy + F + G model).

For every task, pick, budget and seed:
1 Copy + F + G gives every field a probability for each class (last year's label as prior, see lastyear_test.py).
2 Hard fields: among the fields not picked, the --hard-share % where Copy + F + G is least sure (at most --max-hard).
3 Each hard field is written as text from the knowledge graph, with nothing from this year's survey except the
  labels of the picked fields:
    the field's last 3 years (crop, irrigation method, land-use group), size and county;
    how much its satellite picture changed since last year (compared with the other fields);
    its water: number of water rights, earliest priority year, kinds of source (well, river or canal, spring),
      kinds of right, uses, total flow, whether it is in a canal company's delivery area;
    its catchment: elevation, yearly rain and temperature;
    linked fields: this year's labels of the picked fields linked to it (touching, same place of use, same water
      right, same source, same canal, 10 nearest), and last year's labels of the fields touching it;
    the model's estimate (Copy + F + G, top 3 classes).
  Qwen answers with JSON: the class, a confidence 0..1 and one sentence of reason.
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
--reasoning off (default) answers directly; low / high let Qwen think first (slower, more tokens). Answers are greedy
(temperature 0) so a rerun gives the same answer.
Backends: vllm (runs the model in this job, needs a GPU and `pip install vllm`), openai (a running OpenAI-compatible
server, e.g. `vllm serve MODEL`, at --api-base), rule (no model: answers the model's estimate; only to test the
pipeline). Answers are cached in FOLDER/qwen/cache.jsonl by model and prompt, so a stopped job does not ask again.
Outputs in FOLDER/qwen: qwen_<task>.csv, examples_<task>.md (prompts, answers, true labels), qwen.md.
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

TASK_Q = {
    "irrigation": "the irrigation method of this field this year",
    "crop": "the crop (land use) of this field this year",
    "fallow": "whether this field is Fallow (idle, not cropped) or Not fallow this year",
}
SYSTEM = ("You are an agronomist who knows Utah farming, crop rotations, water rights and irrigation. "
          "You estimate a field's current state from its history and the facts given. Answer with JSON only.")
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


# ---------------------------------------------------------------- facts from the knowledge graph
def history(graph: Path, ids: pd.Series, year: int, depth: int = 3):
    """List of DataFrames (one per year back): crop, method, landuse group of the same field."""
    py = pq.read_table(graph / "edges" / "previous_year.parquet").to_pandas()
    py = py[(py.src_type == "field") & (py.dst_type == "field")]
    fl = pq.read_table(graph / "nodes" / "field.parquet",
                       columns=["id", "year", "Description", "IRR_Method", "LU_Group"]).to_pandas()
    cur = pd.Series(ids.to_numpy())
    out = []
    for d in range(1, depth + 1):
        e = py[py.year_old == year - d].sort_values("iou", ascending=False).drop_duplicates("src")
        cur = cur.map(e.set_index("src").dst)
        o = fl[fl.year == year - d].drop_duplicates("id").set_index("id")
        out.append(pd.DataFrame({"crop": cur.map(o.Description), "method": cur.map(o.IRR_Method),
                                 "lu": cur.map(o.LU_Group)}))
    return out


def water_text(graph: Path, f: pd.DataFrame):
    """One sentence per field about its water (from the water-right chain)."""
    fp, fr, rp = water_chain(graph, f.id)
    n = len(f)
    deliv = f.id.isin(edges(graph, "covers", "delivery_area", "field").dst).to_numpy()
    txt = np.array(["No recorded water right or place of use."] * n, dtype=object)
    if len(rp):
        rp = rp.assign(kind=rp.TYPE.map(kind),
                       yr=pd.to_numeric(rp.PRIORITY.astype(str).str[:4], errors="coerce"),
                       cfs=pd.to_numeric(rp.CFS, errors="coerce"))
        names = {"well": "well (underground)", "surface": "river or canal (surface)", "spring": "spring",
                 "other": "other"}
        for r, g in rp.groupby("row"):
            yr = g.yr[(g.yr >= 1800) & (g.yr <= 2030)]
            kinds = ", ".join(f"{names[k]} x{c}" for k, c in g.drop_duplicates("point").kind.value_counts().items())
            tor = ", ".join(sorted(set(g.TYPE_OF_RIGHT.dropna().astype(str)))[:4])
            uses = "".join(sorted(set("".join(g.USES.dropna().astype(str)))))
            txt[r] = (f"{g.right.nunique()} water right(s), earliest priority {int(yr.min()) if len(yr) else 'unknown'}; "
                      f"sources: {kinds}; right types: {tor or 'unknown'}; use codes: {uses or 'unknown'}; "
                      f"total flow {g.drop_duplicates('point').cfs.sum():.2f} cfs.")
    has_pou = np.isin(np.arange(n), fp.row)
    for r in np.flatnonzero(has_pou & (txt == "No recorded water right or place of use.")):
        txt[r] = "Has a place of use but no active diversion point."
    txt = np.array([t + (" In a canal company's delivery area." if dl else "") for t, dl in zip(txt, deliv)],
                   dtype=object)
    return txt


def place_text(graph: Path, f: pd.DataFrame, year: int):
    fl = pq.read_table(graph / "nodes" / "field.parquet", columns=["id", "year", "Acres", "County"]).to_pandas()
    fl = fl[fl.year == year].drop_duplicates("id").set_index("id")
    cc = ["MinElevSmo", "precip_mm_yr", "temp_c_yr"]
    cat = pq.read_table(graph / "nodes" / "catchment.parquet", columns=["id"] + cc).to_pandas()
    ct = edges(graph, "contains", "catchment", "field").rename(columns={"src": "id", "dst": "field"})
    ct = ct.drop_duplicates("field").merge(cat, on="id").set_index("field").reindex(f.id)
    ac = pd.to_numeric(fl.Acres.reindex(f.id), errors="coerce").to_numpy()
    co = fl.County.reindex(f.id).astype(str).to_numpy()
    el = pd.to_numeric(ct.MinElevSmo, errors="coerce").to_numpy() / 100
    pr = pd.to_numeric(ct.precip_mm_yr, errors="coerce").to_numpy()
    te = pd.to_numeric(ct.temp_c_yr, errors="coerce").to_numpy()
    fmt = lambda v, s: "unknown" if not np.isfinite(v) else s.format(v)
    return np.array([f"{fmt(a, '{:.1f}')} acres, {c} County, Utah. Catchment: elevation {fmt(e, '{:.0f}')} m, "
                     f"rain {fmt(p, '{:.0f}')} mm/year, mean temperature {fmt(t, '{:.1f}')} C."
                     for a, c, e, p, t in zip(ac, co, el, pr, te)], dtype=object)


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


def counts(labels) -> str:
    v = pd.Series(labels).value_counts()
    return ", ".join(f"{k} {c}" for k, c in v.items()) if len(v) else "none"


class Facts:
    def __init__(self, S, graph, year, tasks):
        f = S["f"]
        self.S, self.year = S, year
        self.hist = history(graph, f.id, year)
        self.water = water_text(graph, f)
        self.place = place_text(graph, f, year)
        self.T, self.M, self.K = link_mats(S)
        ch = S["L"].ae_change.to_numpy()
        ok = np.isfinite(ch)                     # any field with a field last year (even a non-farm one)
        self.change_pct = np.full(S["n"], np.nan)
        self.change_pct[np.flatnonzero(ok)] = pd.Series(ch[ok]).rank(pct=True).to_numpy()
        self.last = {t: np.asarray(ly.task_label(S["L"].fillna({"Description": "", "IRR_Method": ""}), t), dtype=object)
                     for t in tasks}

    def prompt(self, task, r, sel_mask, yi, classes, post) -> str:
        h = []
        for d, H in enumerate(self.hist, 1):
            c, m, lu = H.crop.iloc[r], H.method.iloc[r], H.lu.iloc[r]
            h.append(f"  {self.year - d}: " + ("no record" if pd.isna(c) else f"crop {c}, irrigation {m}, land use {lu}"))
        p = self.change_pct[r]
        chg = ("no picture last year" if not np.isfinite(p) else
               f"{'large' if p > 0.9 else 'moderate' if p > 0.6 else 'small'} (more than {p:.0%} of fields)")
        linked = set(self.T[r].indices) | set((self.M[r] @ self.M.T).indices) | set(self.K[r].indices)
        linked.discard(r)
        lp = [classes[yi[j]] for j in linked if sel_mask[j]]
        tl = [self.last[task][j] for j in self.T[r].indices if self.last[task][j] not in ("", "nan")]
        top = np.argsort(-post[r])[:3]
        est = ", ".join(f"{classes[c]} {post[r, c]:.2f}" for c in top)
        opts = "; ".join(classes)
        return (f"Question: what is {TASK_Q[task]} ({self.year})? Most fields keep last year's state; say a change only "
                f"if the facts point to one.\nOptions: {opts}\n"
                'Reply with JSON only: {"answer": "<one option exactly>", "confidence": <0 to 1>, '
                '"reason": "<one sentence>"}\n\n'
                f"Field facts ({self.year}):\n"
                f"- Size and place: {self.place[r]}\n"
                f"- History:\n" + "\n".join(h) + "\n"
                f"- Satellite picture change since last year: {chg}.\n"
                f"- Water: {self.water[r]}\n"
                f"- Linked fields already surveyed this year (same water right, source, canal, touching or nearby): "
                f"{counts(lp)}.\n"
                f"- Touching fields last year: {counts(tl)}.\n"
                f"- A statistical model's estimate: {est}.")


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

    def key(self, prompt):
        return hashlib.sha1((self.a.model + "\n" + self.a.reasoning + "\n" + prompt).encode()).hexdigest()

    def template_kwargs(self):
        """Thinking control: Qwen4 takes reasoning_effort (off, low, high, xhigh); Qwen3 / 3.x take enable_thinking."""
        m = self.a.model.lower()
        if "qwen4" in m:
            return {"reasoning_effort": self.a.reasoning}
        if "qwen3" in m:
            return {"enable_thinking": self.a.reasoning != "off"}
        return {}

    def max_tokens(self):
        return self.a.max_tokens or (200 if self.a.reasoning == "off" else 4096)

    def ask(self, prompts):
        keys = [self.key(p) for p in prompts]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            texts = self._run([prompts[i] for i in todo])
            with self.cache_path.open("a") as fh:
                for i, t in zip(todo, texts):
                    self.cache[keys[i]] = t
                    fh.write(json.dumps({"key": keys[i], "text": t}) + "\n")
        return [self.cache[k] for k in keys]

    def _run(self, prompts):
        b = self.a.backend
        conv = lambda p: [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
        if b == "rule":
            out = []
            for p in prompts:
                m = re.search(r"estimate: ([^,]+?) (\d\.\d+)", p)
                out.append(json.dumps({"answer": m.group(1) if m else "", "confidence": 0.6, "reason": "model estimate"}))
            return out
        if b == "vllm":
            if self.llm is None:
                from vllm import LLM, SamplingParams
                self.llm = LLM(model=self.a.model, max_model_len=self.a.max_len, gpu_memory_utilization=0.9,
                               tensor_parallel_size=self.a.tp, trust_remote_code=True)
                self.sp = SamplingParams(temperature=0.0, max_tokens=self.max_tokens())
            ct = self.template_kwargs()
            kw = {"chat_template_kwargs": ct} if ct else {}
            res = self.llm.chat([conv(p) for p in prompts], self.sp, use_tqdm=True, **kw)
            return [r.outputs[0].text for r in res]
        import requests
        from concurrent.futures import ThreadPoolExecutor

        def one(p):
            body = {"model": self.a.model, "messages": conv(p), "temperature": 0, "max_tokens": self.max_tokens()}
            ct = self.template_kwargs()
            if ct:
                body["chat_template_kwargs"] = ct
            if "qwen3" in self.a.model.lower() and self.a.reasoning != "off":
                body["reasoning_effort"] = {"low": "low", "high": "medium", "xhigh": "xhigh"}[self.a.reasoning]
            for t in range(4):
                try:
                    r = requests.post(self.a.api_base.rstrip("/") + "/chat/completions", json=body, timeout=300)
                    return r.json()["choices"][0]["message"]["content"]
                except Exception:
                    time.sleep(2 ** t)
            return ""
        with ThreadPoolExecutor(self.a.workers) as ex:
            return list(ex.map(one, prompts))


def parse(text: str, classes):
    """(class index or -1, confidence, reason)."""
    low = {c.lower(): i for i, c in enumerate(classes)}
    ans, conf, reason = None, 0.6, ""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = text.split("</think>")[-1]
    objs = re.findall(r"\{[^{}]*\}", text, re.S)
    if objs:
        try:
            x = json.loads(objs[-1])
            ans, reason = str(x.get("answer", "")), str(x.get("reason", ""))
            conf = float(x.get("confidence", 0.6))
        except Exception:
            pass
    if ans is None:
        m = re.search(r'"answer"\s*:\s*"([^"]+)"', text or "")
        ans = m.group(1) if m else ""
    i = low.get(ans.strip().lower(), -1)
    if i < 0:                                   # loose match: the longest option named in the answer
        hits = [(len(c), j) for c, j in low.items() if c and c in ans.lower()]
        i = max(hits)[1] if hits else -1
    return i, float(np.clip(conf if np.isfinite(conf) else 0.6, 0.05, 0.95)), reason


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
    ap.add_argument("--reasoning", default="off", choices=["off", "low", "high", "xhigh"],
                    help="thinking before answering (Qwen4 reasoning_effort; Qwen3 on unless off)")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "openai", "rule"])
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tp", type=int, default=2, help="GPUs for one model (vllm tensor parallel)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=0, help="0: 200 without thinking, 4096 with")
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
                    p_h = [F.prompt(task, r, mask, yi, classes, post) for r in hard]
                    p_c = [F.prompt(task, r, mask2, yi, classes, post2) for r in cal]
                    texts = asker.ask(p_h + p_c)
                    parsed = [parse(t, classes) for t in texts]
                    ans = np.array([x[0] for x in parsed], dtype=int)
                    conf = np.array([x[1] for x in parsed])
                    Qh = llm_dist(ans[:len(hard)], conf[:len(hard)], C)
                    Qc = llm_dist(ans[len(hard):], conf[len(hard):], C)
                    acc_w = [np.mean((np.log(post2[cal]) + w * np.log(Qc)).argmax(1) == yi[cal]) if len(cal) else 0
                             for w in W_GRID]
                    w_best = W_GRID[int(np.argmax(acc_w))]
                    base = post.argmax(1)
                    preds = {"COPY": np.where(d["copy"] >= 0, d["copy"], base), "CFG": base}
                    for nm, w in (("QW", w_best), ("Q1", 1.0)):
                        p = base.copy()
                        p[hard] = (np.log(post[hard]) + w * np.log(Qh)).argmax(1)
                        preds[nm] = p
                    p = base.copy()
                    ok = ans[:len(hard)] >= 0
                    p[hard[ok]] = ans[:len(hard)][ok]
                    preds["QA"] = p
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
                            examples.append(f"### field {S['f'].id.iloc[r]} (true: {classes[yi[r]]})\n\n```\n{pr_}\n```\n\n"
                                            f"Answer: `{tx.strip()}`\n")
                        (qd / f"examples_{task}.md").write_text(f"# Qwen examples: {task}\n\n" + "\n".join(examples))
                    log(f"{task} {pname} {b:g}% seed {s}: {len(hard)} hard fields, w {w_best}; macro-F1 copy "
                        f"{row['f1_COPY']:.3f}, copy+F+G {row['f1_CFG']:.3f}, +Qwen {row['f1_QW']:.3f}; hard acc "
                        f"{row['hacc_CFG']:.2f} -> {row['hacc_QW']:.2f} (Qwen alone {row['hacc_QA']:.2f})")
    report(qd)


MN = {"COPY": "Copy last year", "CFG": "Copy + F + G", "QW": "+ Qwen (w tuned)", "Q1": "+ Qwen (w 1)",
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
    (qd / "qwen.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
