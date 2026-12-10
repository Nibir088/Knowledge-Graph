"""Pipeline steps. Every step reads what earlier steps wrote to the work folder and writes its own outputs there.

  prepare    fields.parquet, embeddings.parquet, node_year.parquet, serves.parquet, field_rights.parquet,
             field_groups.parquet
  coverage   coverage.md (four go / no-go checks)
  checks     checks.parquet, checks_meta.json, checks_report.md
  base       models/base_<task>.pt, base_logits_<task>.npy
  update     models/update_<task>.pkl  (encoders + frozen additive update model)
  agent      models/agent_<task>.pkl, results/lambda_curve_<task>.csv (greedy -> imitation + DAgger -> PPO)
  predict    predictions/<method>.npz  (probs, asked-check masks; attributions for the main method)
  evaluate   results/metrics.csv, results/report.md
  baselines, faithfulness, scenario, backtest, llm: see their modules
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import SEED, TASKS
from .kg import KG

MAIN = "ppo"                        # main method (attributions saved, scenarios and backtest use it)
LAMBDAS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
FAMILIES = {"rights": ("senior_priority", "source_type", "n_rights"),
            "supply": ("basin_supply", "upstream_storage", "precip_pct"),
            "history": ("last_label", "fallow_last_dry"),
            "neighbours": ("neighbour_pred", "same_right_pred"),
            "terrain": ("stream_slope", "upstream_farm_acres"),
            "cross_task": ("pred_crop",)}


def log(*a):
    print(*a, flush=True)


class Work:
    """The work folder and cached loaders."""

    def __init__(self, graph, work=None):
        self.kg = KG(Path(graph))
        self.dir = Path(work) if work else self.kg.path / "agkg"
        for d in ("", "models", "predictions", "results"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        self._c = {}

    def p(self, name):
        return self.dir / name

    def need(self, name, step):
        if not self.p(name).exists():
            raise SystemExit(f"{self.p(name)} is missing: run the '{step}' step first")
        return self.p(name)

    @property
    def settings(self) -> dict:
        f = self.p("settings.json")
        return json.loads(f.read_text()) if f.exists() else {}

    def set(self, **kw):
        s = self.settings
        s.update(kw)
        self.p("settings.json").write_text(json.dumps(s, indent=1))

    @property
    def fields(self) -> pd.DataFrame:
        if "fields" not in self._c:
            f = pd.read_parquet(self.need("fields.parquet", "prepare"))
            if not self.temporal:
                from .eval.splits import split_space
                f["split"] = split_space(f).values
            self._c["fields"] = f
        return self._c["fields"]

    @property
    def temporal(self) -> bool:
        """False = no temporal information: space-only split, no check / edge / baseline reading other years."""
        return self.settings.get("temporal", True)

    @property
    def tasks(self) -> list[str]:
        from .loop.outer import ORDER
        want = self.settings.get("tasks") or list(TASKS)
        return [t for t in ORDER if t in want]

    @property
    def observed(self):
        """Network with missing labels: the field-years whose labels are observed (None = inductive run)."""
        frac = self.settings.get("observed_frac")
        if not frac:
            return None
        if "observed" not in self._c:
            h = self.fields["id"].map(lambda s: int(hashlib.md5(f"obs{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
            self._c["observed"] = (h < frac).values
        return self._c["observed"]

    @property
    def gate(self) -> str:
        """Which fields the agent acts on: 'uncertain' (base p0 uncertain; the plan) or 'all'."""
        return self.settings.get("gate", "uncertain")

    def ctx(self):
        if "ctx" not in self._c:
            from .cache.precompute import make_context
            self._c["ctx"] = make_context(self.kg, self.dir, self.fields)
        return self._c["ctx"]

    def checks(self):
        if "checks" not in self._c:
            self._c["checks"] = pd.read_parquet(self.need("checks.parquet", "checks"))
        return self._c["checks"]

    def meta(self):
        from .checks.registry import REGISTRY
        m = json.loads(self.need("checks_meta.json", "checks").read_text())
        if not self.temporal:
            m = {t: [n for n in v if not REGISTRY[n].temporal] for t, v in m.items()}
        return m

    def base(self, task):
        return np.load(self.need(f"base_logits_{task}.npy", "base"))

    def types(self):
        from .agent.env import field_types
        rights = pd.read_parquet(self.need("field_rights.parquet", "prepare"))
        return field_types(self.fields, rights)

    def task_models(self):
        from .loop.outer import TaskModel
        from .models.update import UpdateModel
        tms = {}
        for t in self.tasks:
            d = pickle.loads(self.need(f"models/update_{t}.pkl", "update").read_bytes())
            m = UpdateModel(d["names"], d["dims"], d["C"])
            m.load_state_dict(d["state"])
            m.eval()
            tms[t] = TaskModel(t, d["names"], d["enc"], m, self.base(t))
        return tms

    def system(self, checks=None, ctx=None):
        from .loop.outer import System
        return System(self.fields, ctx or self.ctx(), self.checks() if checks is None else checks,
                      self.task_models(), self.types()[0])

    def policies(self, task):
        return pickle.loads(self.need(f"models/agent_{task}.pkl", "agent").read_bytes())

    def predictions(self, method):
        z = np.load(self.need(f"predictions/{method}.npz", "predict"))
        return {k: z[k] for k in z.files}


def base_probs(w: Work) -> dict:
    return {t: torch.softmax(torch.tensor(w.base(t)), -1).numpy() for t in w.tasks}


# ------------------------------------------------------------------------------------------------ steps
def step_prepare(w: Work, test_huc8=None, val_huc8=None):
    from .data.build_embeddings import build_embeddings
    from .data.build_serves import build_serves
    from .data.build_supply import build_supply
    from .data.fields import build_fields
    f = build_fields(w.kg, test_huc8, val_huc8)
    f.to_parquet(w.p("fields.parquet"), index=False)
    log(f"[prepare] {len(f):,} agricultural field-years; split: {f['split'].value_counts().to_dict()}")
    for t in TASKS:
        log(f"  labels {t}: {(f[f'label_{t}'] >= 0).sum():,}")
    build_embeddings(w.kg.path, f).to_parquet(w.p("embeddings.parquet"), index=False)
    ny = build_supply(w.kg, f)
    ny.to_parquet(w.p("node_year.parquet"), index=False)
    log(f"[prepare] node_year: {len(ny):,} rows; {ny.groupby('attribute').size().to_dict()}")
    serves, rights, groups = build_serves(w.kg, f)
    serves.to_parquet(w.p("serves.parquet"), index=False)
    rights.to_parquet(w.p("field_rights.parquet"), index=False)
    groups.to_parquet(w.p("field_groups.parquet"), index=False)
    log(f"[prepare] serves: {len(serves):,} edges; {len(rights):,} field-years served "
        f"({len(rights) / max(len(f), 1):.1%})")


def step_coverage(w: Work):
    from .data.coverage import coverage
    res = coverage(w.kg, w.fields, pd.read_parquet(w.p("serves.parquet")), pd.read_parquet(w.p("field_rights.parquet")),
                   pd.read_parquet(w.p("node_year.parquet")), w.dir)
    log(f"[coverage] {w.p('coverage.md')}")
    return res


def step_checks(w: Work):
    from .cache.precompute import precompute
    meta = precompute(w.ctx(), w.dir)
    for t, names in meta.items():
        log(f"[checks] {t}: {', '.join(names)}")


def step_base(w: Work, source="both"):
    from .models.base import train_base
    emb = pd.read_parquet(w.need("embeddings.parquet", "prepare"))
    if source != "both":
        keep = "aef_" if source == "aef" else "tes_"
        emb = emb[[c for c in emb.columns if c == "id" or c.startswith(keep) or c == f"n_{keep[:3]}"]]
    w.set(embedding_source=source)
    for t in w.tasks:
        r = train_base(t, len(TASKS[t].classes), w.fields, emb, w.dir)
        lg = w.base(t)
        y = w.fields[f"label_{t}"].values
        for s in ("train", "val"):
            m = (w.fields["split"].values == s) & (y >= 0)
            if m.any():
                log(f"[base {t}] {s}: accuracy {(lg[m].argmax(1) == y[m]).mean():.3f}  (T = {r['T']:.2f})")


def step_update(w: Work):
    from .models.features import blocks, fit_encoders
    from .models.update import train_update
    meta, ctx, checks, f = w.meta(), w.ctx(), w.checks(), w.fields
    probs = base_probs(w)      # round 0: dynamic checks read the base (out-of-fold on train rows) predictions
    obs = w.observed
    for t in w.tasks:
        names = [n for n in meta[t] if n != "pred_crop" or "crop" in w.tasks]
        y = f[f"label_{t}"].values
        tr = (f["split"].values == "train") & (y >= 0)
        va = (f["split"].values == "val") & (y >= 0)
        enc = fit_encoders(names, t, checks, tr, ctx, probs)
        ph = blocks(names, t, enc, checks, ctx, probs, obs)
        C = len(TASKS[t].classes)
        m = train_update(names, [e.dim for e in enc.values()], C, w.base(t), ph, np.maximum(y, 0), tr, va)
        state = {"names": names, "dims": [enc[n].dim for n in names], "C": C, "enc": enc, "state": m.state_dict()}
        w.p(f"models/update_{t}.pkl").write_bytes(pickle.dumps(state))
        with torch.no_grad():
            j = np.flatnonzero(va)
            B = torch.tensor(w.base(t)[j])
            P = [torch.tensor(p[j]) for p in ph]
            K = len(names)
            a_none = (B.argmax(1).numpy() == y[j]).mean()
            a_all = (m(B, P, torch.ones(len(j), K)).argmax(1).numpy() == y[j]).mean()
        log(f"[update {t}] {K} checks; val accuracy: no checks {a_none:.3f} (= base), all checks {a_all:.3f}")
        if a_all < a_none:
            log(f"[update {t}] WARNING: all checks below base on validation")


def _episodes(w, s, t, probs, rows, lam=0.0):
    return s.episodes(t, probs, rows, lam, observed=w.observed)


def step_agent(w: Work, budget=6, lambdas=LAMBDAS, rl_iters=40, max_episodes=50000, dagger=3):
    from .agent.env import uncertain
    from .agent.greedy import Greedy
    from .agent.imitation import imitation
    from .agent.rl import ppo
    s = w.system()
    f = w.fields
    probs = base_probs(w)
    n_types = len(w.types()[1])
    rng = np.random.default_rng(SEED)
    for t in w.tasks:
        y = f[f"label_{t}"].values
        gate = (uncertain(w.base(t)) if w.gate == "uncertain" else np.ones(len(f), bool)) & (y >= 0)
        tr = np.flatnonzero(gate & (f["split"].values == "train"))
        va = np.flatnonzero(gate & (f["split"].values == "val"))
        if len(tr) > max_episodes:
            tr = np.sort(rng.choice(tr, max_episodes, replace=False))
        log(f"[agent {t}] episodes: {len(tr):,} train, {len(va):,} val (base p0 uncertain)")
        if len(tr) == 0 or len(va) == 0:
            log(f"[agent {t}] no episodes: greedy with no checks")
            w.p(f"models/agent_{t}.pkl").write_bytes(pickle.dumps({"lam": 0.0, "greedy": Greedy(budget)}))
            continue
        etr, eva = _episodes(w, s, t, probs, tr), _episodes(w, s, t, probs, va)
        vall = (f["split"].values == "val") & (y >= 0)          # all validation fields (non-gated keep p0)
        base_ok_rest = int(((w.base(t).argmax(1) == y) & vall & ~gate).sum())
        n_val = int(vall.sum())
        curve = []
        for lam in lambdas:
            etr.lam = eva.lam = lam
            g = Greedy(budget).fit(etr)
            m = g.masks(eva)
            lg = eva.logits(m)
            ok = int((lg.argmax(1) == eva.y).sum())
            curve.append({"lambda": lam, "val_accuracy": float((lg.argmax(1) == eva.y).float().mean()),
                          "val_accuracy_all": (ok + base_ok_rest) / n_val,
                          "checks_per_field_all": float(m.sum()) / n_val,
                          "val_logp": float(eva.logp_true(m).mean()), "checks_per_field": float(m.sum(1).mean()),
                          "cost_per_field": float((m * eva.cost).sum(1).mean()), "sequence": str(
                              [s.tms[t].names[k] for k in g.default])})
        cv = pd.DataFrame(curve)
        cv.to_csv(w.p(f"results/lambda_curve_{t}.csv"), index=False)
        best = cv["val_accuracy"].max()
        lam = float(cv[cv["val_accuracy"] >= best - 0.005]["lambda"].max())
        log(cv[["lambda", "val_accuracy", "checks_per_field", "cost_per_field"]].to_string(index=False))
        log(f"[agent {t}] lambda = {lam} (largest within 0.5 pt of the best validation accuracy)")
        etr.lam = eva.lam = lam
        g = Greedy(budget).fit(etr)
        pol = imitation(etr, n_types, budget, dagger_rounds=dagger, log=log)
        rl = ppo(pol, etr, budget, iters=rl_iters, log=log) if rl_iters else pol
        out = {"lam": lam, "budget": budget, "greedy": g, "n_types": n_types,
               "imitation": pol.state_dict(), "ppo": rl.state_dict(), "K": etr.K, "C": etr.base.shape[1]}
        from .agent.policies import GreedyPolicy, Neural
        for name, p in (("greedy", GreedyPolicy(g)), ("imitation", Neural(pol, budget, "imitation")),
                        ("ppo", Neural(rl, budget, "ppo"))):
            m = p.masks(eva)
            log(f"  val {name:9s}: objective {float(eva.objective(m).mean()):.4f}  accuracy "
                f"{float((eva.logits(m).argmax(1) == eva.y).float().mean()):.3f}  checks {float(m.sum(1).mean()):.2f}")
        w.p(f"models/agent_{t}.pkl").write_bytes(pickle.dumps(out))


def load_policies(w: Work, t: str) -> dict:
    """name -> policy object for one task."""
    from .agent.imitation import Policy
    from .agent.policies import AllChecks, FixedOrder, GreedyPolicy, Neural, NoChecks, RandomOrder
    from .checks.registry import REGISTRY
    d = w.policies(t)
    budget = d.get("budget", 6)
    tm_names = pickle.loads(w.p(f"models/update_{t}.pkl").read_bytes())["names"]
    order = sorted(range(len(tm_names)), key=lambda k: (REGISTRY[tm_names[k]].tier, tm_names[k]))
    out = {"base": NoChecks(), "all_checks": AllChecks(), "random": RandomOrder(budget),
           "fixed": FixedOrder(order, budget), "greedy": GreedyPolicy(d["greedy"])}
    for name in ("imitation", "ppo"):
        if name in d:
            p = Policy(d["K"], d["C"], d["n_types"])
            p.load_state_dict(d[name])
            out[name] = Neural(p, budget, name)
    return out


def available_without(w: Work, t: str, family: str):
    names = pickle.loads(w.p(f"models/update_{t}.pkl").read_bytes())["names"]
    return torch.tensor([n not in FAMILIES[family] for n in names])


def method_specs(w: Work, ablations=True) -> list[dict]:
    """The methods `predict` runs: (name, policy key, gate, rounds, available)."""
    have_neural = all("ppo" in w.policies(t) for t in w.tasks)
    main = MAIN if have_neural else "greedy"
    g = w.gate
    specs = [dict(name="base", pol="base", gate="all", rounds=1),
             dict(name="all_checks", pol="all_checks", gate="all", rounds=3),
             dict(name="random", pol="random", gate=g, rounds=3),
             dict(name="fixed", pol="fixed", gate=g, rounds=3),
             dict(name="greedy", pol="greedy", gate=g, rounds=3)]
    if g != "all":   # same fields as the agent, every check
        specs.insert(2, dict(name="all_checks_gated", pol="all_checks", gate=g, rounds=3))
    if have_neural:
        specs += [dict(name="imitation", pol="imitation", gate=g, rounds=3),
                  dict(name="ppo", pol="ppo", gate=g, rounds=3)]
    if ablations:
        specs.append(dict(name=f"{main}_no_loop", pol=main, gate=g, rounds=1))
        specs.append(dict(name=f"{main}_no_guard", pol=main, gate=g, rounds=3, guard=False))
        for fam in FAMILIES:
            if fam == "history" and not w.temporal:
                continue
            specs.append(dict(name=f"{main}_minus_{fam}", pol=main, gate=g, rounds=3, without=fam))
    return specs


def run_method(w: Work, s, spec: dict, pols: dict, quiet=False):
    policies = {t: pols[t][spec["pol"]] for t in w.tasks}
    av = {t: available_without(w, t, spec["without"]) for t in w.tasks} if spec.get("without") else None
    return s.run(policies, gate=spec["gate"], rounds=spec["rounds"], observed=w.observed,
                 guard=spec.get("guard", True), available=av, log=(lambda *a: None) if quiet else log)


def save_pred(w: Work, name, probs, masks, attr=None, hist=None, folder="predictions"):
    z = {}
    for t in probs:
        z[f"probs_{t}"] = probs[t].astype(np.float32)
        z[f"masks_{t}"] = masks[t].astype(np.uint8)
        if attr is not None:
            z[f"attr_{t}"] = attr[t].astype(np.float16)
    np.savez_compressed(w.p(f"{folder}/{name}.npz"), **z)
    if hist is not None:
        (w.p(f"{folder}/{name}.rounds.json")).write_text(json.dumps(hist))


def step_predict(w: Work, ablations=True, only=None):
    s = w.system()
    pols = {t: load_policies(w, t) for t in w.tasks}
    for spec in method_specs(w, ablations):
        if only and spec["name"] not in only:
            continue
        log(f"[predict] {spec['name']}")
        probs, masks, attr, hist = run_method(w, s, spec, pols)
        keep_attr = spec["name"] in (MAIN, "greedy", "all_checks")
        save_pred(w, spec["name"], probs, masks, attr if keep_attr else None, hist)
    w.p("predictions/names.json").write_text(json.dumps({t: s.tms[t].names for t in w.tasks}))


def step_diagnose(w: Work):
    """What each check is worth, read from the trained update model (no agent needed).

    Per task and split (all fields, and the uncertain fields the agent acts on): base, all checks, each check
    alone (base + that check) and all but one. Accuracy, log-loss, flips and how many flips are right.
    Log-loss moves even when accuracy does not: a check can carry information without changing the argmax.
    Writes results/diagnose.md and results/diagnose.csv.
    """
    from .agent.env import uncertain
    from .eval import metrics as M
    f, s = w.fields, w.system()
    probs, obs = base_probs(w), w.observed
    rows, lines = [], ["# Diagnose: value of each check (update model)", "",
                       f"run settings: `{json.dumps(w.settings)}`", "",
                       "alone = base + that check only; drop = all checks except that one. "
                       "d_acc / d_ll are against base (alone) or against all checks (drop); "
                       "log-loss lower = better. flips = predictions changed vs base; right = now correct, wrong = was correct before (the rest were wrong both times).", ""]
    for t in w.tasks:
        tm = s.tms[t]
        y = f[f"label_{t}"].values
        ph = s.phis(t, probs, obs)
        names, K = tm.names, len(tm.names)
        unc = uncertain(tm.base)
        lines += [f"## {t}", ""]
        for sp in ("train", "val", "test_time", "test_space"):
            sel = (f["split"].values == sp) & (y >= 0)
            if obs is not None:
                sel &= ~obs
            for sub, extra in (("all", None), ("uncertain", unc)):
                m = sel & extra if extra is not None else sel
                j = np.flatnonzero(m)
                if len(j) == 0:
                    continue
                with torch.no_grad():
                    B = torch.tensor(tm.base[j], dtype=torch.float32)
                    ck, cp = tm.model.parts([torch.tensor(p[j], dtype=torch.float32) for p in ph])
                    run = lambda mask: torch.softmax(tm.model.combine(B, ck, cp, mask), -1).numpy()
                    ones = torch.ones(len(j), K)
                    P0, PA = run(torch.zeros(len(j), K)), run(ones)
                yy, b0 = y[j], P0.argmax(1)

                def rec(kind, name, P):
                    fl = P.argmax(1) != b0
                    rows.append({"task": t, "split": sp, "subset": sub, "kind": kind, "check": name, "n": len(j),
                                 "accuracy": M.accuracy(yy, P), "log_loss": M.log_loss(yy, P),
                                 "flips": int(fl.sum()), "flips_right": int((fl & (P.argmax(1) == yy)).sum()),
                                 "flips_wrong": int((fl & (b0 == yy)).sum())})
                rec("base", "-", P0)
                rec("all", "-", PA)
                for k, n in enumerate(names):
                    one = torch.zeros(len(j), K); one[:, k] = 1
                    rec("alone", n, run(one))
                    drop = ones.clone(); drop[:, k] = 0
                    rec("drop", n, run(drop))
                if sub == "all":
                    C = P0.shape[1]
                    rc = lambda P: [((P.argmax(1) == c) & (yy == c)).sum() / max((yy == c).sum(), 1) for c in range(C)]
                    cls = TASKS[t].classes
                    lines += [f"recall per class, {sp}: " + "; ".join(
                        f"{cls[c]} (n={int((yy == c).sum()):,}) {a:.2f} -> {b:.2f}"
                        for c, (a, b) in enumerate(zip(rc(P0), rc(PA)))), ""]
        d = pd.DataFrame([r for r in rows if r["task"] == t])
        for (sp, sub), g in d.groupby(["split", "subset"], sort=False):
            b = g[g["kind"] == "base"].iloc[0]
            a = g[g["kind"] == "all"].iloc[0]
            lines += [f"### {sp}, {sub} fields (n = {int(b['n']):,})", "",
                      f"base: accuracy {b['accuracy']:.3f}, log-loss {b['log_loss']:.3f}; "
                      f"all checks: accuracy {a['accuracy']:.3f}, log-loss {a['log_loss']:.3f}, "
                      f"flips {a['flips']:,} ({a['flips_right']:,} right, {a['flips_wrong']:,} wrong)", "",
                      "| check | alone d_acc | alone d_ll | alone flips (right / wrong) | drop d_acc | drop d_ll |",
                      "|---|---:|---:|---:|---:|---:|"]
            al = g[g["kind"] == "alone"].set_index("check")
            dr = g[g["kind"] == "drop"].set_index("check")
            for n in al.sort_values("log_loss").index:
                x, z = al.loc[n], dr.loc[n]
                lines.append(f"| {n} | {x['accuracy'] - b['accuracy']:+.3f} | {x['log_loss'] - b['log_loss']:+.4f} | "
                             f"{x['flips']:,} ({x['flips_right']:,} / {x['flips_wrong']:,}) | "
                             f"{z['accuracy'] - a['accuracy']:+.3f} | {z['log_loss'] - a['log_loss']:+.4f} |")
            lines.append("")
        log(f"[diagnose {t}] done")
    pd.DataFrame(rows).to_csv(w.p("results/diagnose.csv"), index=False)
    w.p("results/diagnose.md").write_text("\n".join(lines) + "\n")
    log(f"[diagnose] {w.p('results/diagnose.md')}")


def step_evaluate(w: Work, splits=("val", "test_time", "test_space")):
    from .agent.env import check_costs
    from .eval import metrics as M
    f = w.fields
    names = json.loads(w.need("predictions/names.json", "predict").read_text())
    methods = sorted(p.stem for p in w.p("predictions").glob("*.npz"))
    preds = {m: w.predictions(m) for m in methods}
    base = preds.get("base")
    obs = w.observed
    ny = pd.read_parquet(w.p("node_year.parquet"))
    si = ny[ny["attribute"] == "supply_index_apr1"].set_index(["node", "year"])["value"]
    supply = pd.Series(list(zip("huc8:" + f["huc8"].fillna(""), f["year"]))).map(si).values
    cond = np.where(supply < 85, "dry", np.where(supply >= 100, "wet", np.where(np.isfinite(supply), "normal", "?")))
    rows = []
    for t in w.tasks:
        y = f[f"label_{t}"].values
        C = len(TASKS[t].classes)
        cost = check_costs(names[t]).numpy()
        allc = preds.get("all_checks", {}).get(f"probs_{t}")
        conflict = (allc.argmax(1) != base[f"probs_{t}"].argmax(1)) if allc is not None else np.zeros(len(f), bool)
        # where last year's label does not answer: no previous label, or the label changed
        prev = f["prev_id"].map(f.set_index("id")[f"label_{t}"]).fillna(-1).astype(int).values
        no_hist, changed = prev < 0, (prev >= 0) & (prev != y)
        subsets = (("all", None), ("conflict", conflict), ("dry", cond == "dry"), ("wet", cond == "wet"),
                   ("no_history", no_hist), ("changed", changed), ("unchanged", (prev >= 0) & (prev == y)))
        for sp in splits:
            for sub, extra in subsets:
                m = (f["split"].values == sp) & (y >= 0)
                if obs is not None:
                    m &= ~obs
                if extra is not None:
                    m &= extra
                if not m.any():
                    continue
                for meth in methods:
                    P = preds[meth][f"probs_{t}"]
                    r = M.summary(y[m], P[m], base[f"probs_{t}"][m], preds[meth][f"masks_{t}"][m].astype(float), cost, C)
                    rows.append({"task": t, "split": sp, "subset": sub, "method": meth, **r})
    res = pd.DataFrame(rows)
    res.to_csv(w.p("results/metrics.csv"), index=False)
    lines = ["# Results", "", f"run settings: `{json.dumps(w.settings)}`", ""]
    main = MAIN if MAIN in preds else "greedy"
    for t in w.tasks:
        lines += [f"## {t}", ""]
        for sp in splits:
            r = res[(res["task"] == t) & (res["split"] == sp) & (res["subset"] == "all")]
            if r.empty:
                continue
            lines += [f"### {sp} (n = {int(r['n'].iloc[0]):,})", "",
                      "| method | accuracy | macro-F1 | bal. acc | log-loss | ECE | flips | flip precision | checks / field | cost / field |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for _, x in r.sort_values("accuracy", ascending=False).iterrows():
                lines.append(f"| {x['method']} | {x['accuracy']:.3f} | {x['macro_f1']:.3f} | {x['balanced_acc']:.3f} | "
                             f"{x['log_loss']:.3f} | {x['ece']:.3f} | {x['flips']:,} | {x['flip_precision']:.1%} | "
                             f"{x['checks_per_field']:.2f} | {x['cost_per_field']:.2f} |")
            y = f[f"label_{t}"].values
            m = (f["split"].values == sp) & (y >= 0) & (~obs if obs is not None else True)
            lines.append("")
            for other in ("base", "all_checks", "all_checks_gated", "greedy", "bl_last_year"):
                if other in preds and other != main and main in preds:
                    d, lo, hi = M.bootstrap_diff(y[m], preds[main][f"probs_{t}"][m], preds[other][f"probs_{t}"][m],
                                                 f["huc8"].fillna("?").values[m])
                    lines.append(f"- {main} - {other}: accuracy {d:+.3f} (95% CI over HUC8s {lo:+.3f} to {hi:+.3f})")
            for sub in ("conflict", "dry", "wet", "no_history", "changed", "unchanged"):
                rr = res[(res["task"] == t) & (res["split"] == sp) & (res["subset"] == sub)]
                if len(rr):
                    acc = ", ".join(f"{a} {b:.3f}" for a, b in rr.set_index("method")["accuracy"].items()
                                    if a in ("base", "all_checks", "all_checks_gated", "greedy", main, "bl_last_year"))
                    lines.append(f"- {sub} (n = {int(rr['n'].iloc[0]):,}): {acc}")
            lines.append("")
        cv = w.p(f"results/lambda_curve_{t}.csv")
        if cv.exists():
            lines += ["accuracy vs checks (validation, greedy over the lambda grid):", "",
                      md_table(pd.read_csv(cv).drop(columns=["sequence"])), ""]
    w.p("results/report.md").write_text("\n".join(lines) + "\n")
    log(f"[evaluate] {w.p('results/report.md')}")
    _plot(w, res)
    return res


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def _plot(w: Work, res: pd.DataFrame):
    """Main figure: accuracy vs average checks per field (needs matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("[evaluate] matplotlib not installed: no figure (results/metrics.csv has the numbers)")
        return
    for t in w.tasks:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        cv = w.p(f"results/lambda_curve_{t}.csv")
        if cv.exists():
            c = pd.read_csv(cv)
            ax.plot(c["checks_per_field_all"], c["val_accuracy_all"], "-o", color="#888", ms=3, label="greedy, lambda grid (val)")
        r = res[(res["task"] == t) & (res["split"] == "val") & (res["subset"] == "all")]
        for _, x in r.iterrows():
            if "_minus_" in x["method"] or x["method"].endswith(("_no_loop", "_no_guard")):
                continue
            ax.scatter(x["checks_per_field"], x["accuracy"], s=18)
            ax.annotate(x["method"], (x["checks_per_field"], x["accuracy"]), fontsize=7)
        ax.set_xlabel("checks per field (all validation fields)")
        ax.set_ylabel("accuracy")
        ax.set_title(t)
        fig.tight_layout()
        fig.savefig(w.p(f"results/accuracy_vs_checks_{t}.png"), dpi=150)
        plt.close(fig)
