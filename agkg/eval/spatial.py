"""Spatial structure of the labels, read from the true labels (no model is trained).

For each task and each spatial relation, all in the same year:
  adjacent      fields that share a boundary (adjacent_to)
  same_right    fields served by the same water right / delivery area (field_groups.parquet)
  same_huc12    any two fields in the same HUC12 (reference: "just being in the same area")

Columns of results/spatial.md:
  agree         share of pairs with the same label
  chance_state  same share if labels were drawn from the statewide class shares
  chance_huc12  same share if labels were drawn from the field's own HUC12 class shares (regional mix only)
  vote_cover    share of fields with at least one labelled partner
  vote_acc      accuracy of "majority label of the partners" (the field's own label is never used)
  image_acc     accuracy of the imagery model on the same fields
  vote_right_when_image_wrong   share of the image model's errors that the partner vote gets right

agree > chance_huc12 means the relation carries more than the regional crop mix.
vote_right_when_image_wrong is what the relation could add on top of the imagery.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import TASKS


def _pairs_adjacent(w, row):
    e = w.kg.edge("adjacent_to", "field", "field")
    e = e[e["src"].isin(row.index) & e["dst"].isin(row.index)]
    a, b = row.loc[e["src"]].values, row.loc[e["dst"]].values
    return np.r_[a, b], np.r_[b, a]


def _group_members(w, row, key):
    """(member row, group code) for a grouping; groups keyed by key|year."""
    f = w.fields
    if key == "same_right":
        p = w.p("field_groups.parquet")
        if not p.exists():
            return None
        g = pd.read_parquet(p)
        g = g[g["id"].isin(row.index)].drop_duplicates()
        r = row.loc[g["id"]].values
        k = g["group"].astype(str).values + "|" + f["year"].values[r].astype(str)
    else:
        r = np.arange(len(f))
        k = f["huc12"].astype(str).values + "|" + f["year"].astype(str).values
    return r, k


def _vote(N, src, dst, y, C):
    """counts of partner labels per field (labelled partners only)."""
    ok = y[dst] >= 0
    cnt = np.zeros((N, C))
    np.add.at(cnt, (src[ok], y[dst][ok]), 1)
    return cnt


def _group_vote(r, k, y, C):
    """leave-one-out counts of the other members' labels in each group, and pair agreement stats."""
    N = len(y)
    codes, gi = np.unique(k, return_inverse=True)
    lab = y[r] >= 0
    G = np.zeros((len(codes), C))
    np.add.at(G, (gi[lab], y[r][lab]), 1)
    cnt = np.zeros((N, C))
    np.add.at(cnt, r, G[gi])
    own = lab
    cnt[r[own], y[r][own]] -= 1                      # leave the field itself out
    n = G.sum(1)
    pairs = (n * (n - 1)).sum()
    same = (G * (G - 1)).sum()
    return cnt, (same / pairs if pairs else np.nan), int(pairs // 2)


def run_spatial(w, log=print):
    f = w.fields
    row = pd.Series(np.arange(len(f)), index=f["id"].values)
    adj = _pairs_adjacent(w, row)
    groups = {k: _group_members(w, row, k) for k in ("same_right", "same_huc12")}
    hk = f["huc12"].astype(str).values + "|" + f["year"].astype(str).values
    lines = ["# Spatial structure of the labels (true labels, same year, no model)", "",
             "agree = share of partner pairs with the same label; chance_huc12 = expected agreement from the "
             "HUC12's class mix alone; vote = majority label of the partners (own label left out); "
             "image = imagery model (base) on the same fields.", ""]
    rows = []
    for t in w.tasks:
        y = f[f"label_{t}"].values
        C = len(TASKS[t].classes)
        lab = y >= 0
        share = np.bincount(y[lab], minlength=C) / lab.sum()
        # class shares of each HUC12-year, for the regional chance level
        codes, gi = np.unique(hk, return_inverse=True)
        H = np.zeros((len(codes), C))
        np.add.at(H, (gi[lab], y[lab]), 1)
        Hs = H / np.maximum(H.sum(1, keepdims=True), 1)
        img = w.base(t).argmax(1)
        for rel in ("adjacent", "same_right", "same_huc12"):
            if rel == "adjacent":
                s, d = adj
                both = lab[s] & lab[d]
                agree = (y[s][both] == y[d][both]).mean() if both.any() else np.nan
                ch_h = (Hs[gi[s][both]] * Hs[gi[d][both]]).sum(1).mean() if both.any() else np.nan
                npairs = int(both.sum() // 2)
                cnt = _vote(len(f), s, d, y, C)
            else:
                g = groups[rel]
                if g is None:
                    continue
                r, k = g
                cnt, agree, npairs = _group_vote(r, k, y, C)
                m = lab[r]
                ch_h = (Hs[gi[r][m]] ** 2).sum(1).mean() if m.any() else np.nan
            has = lab & (cnt.sum(1) > 0)
            vote = cnt.argmax(1)
            wrong = has & (img != y)
            rows.append({"task": t, "relation": rel, "pairs": npairs, "agree": agree,
                         "chance_state": float((share ** 2).sum()), "chance_huc12": ch_h,
                         "vote_cover": has.sum() / lab.sum(),
                         "vote_acc": (vote[has] == y[has]).mean() if has.any() else np.nan,
                         "image_acc": (img[has] == y[has]).mean() if has.any() else np.nan,
                         "vote_right_when_image_wrong": (vote[wrong] == y[wrong]).mean() if wrong.any() else np.nan})
        log(f"[spatial {t}] done")
    res = pd.DataFrame(rows)
    res.to_csv(w.p("results/spatial.csv"), index=False)
    for t, g in res.groupby("task", sort=False):
        lines += [f"## {t}", "",
                  "| relation | pairs | agree | chance (state) | chance (HUC12 mix) | vote cover | vote acc | image acc | vote right when image wrong |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, x in g.iterrows():
            lines.append(f"| {x['relation']} | {x['pairs']:,} | {x['agree']:.3f} | {x['chance_state']:.3f} | "
                         f"{x['chance_huc12']:.3f} | {x['vote_cover']:.1%} | {x['vote_acc']:.3f} | {x['image_acc']:.3f} | "
                         f"{x['vote_right_when_image_wrong']:.3f} |")
        lines.append("")
    w.p("results/spatial.md").write_text("\n".join(lines) + "\n")
    log(f"[spatial] {w.p('results/spatial.md')}")
    return res
