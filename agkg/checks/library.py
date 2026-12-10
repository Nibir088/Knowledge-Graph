"""The check library (first version). Static checks are vectorised over every field-year:
fn(ctx, task) -> (values, missing). Dynamic checks read current predictions: fn(ctx, task, probs, observed).

ctx (see Context): fields (row order = every array), node_year lookups, rights, groups, adjacency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import TASKS
from .registry import check

ALL = ("fallow", "irrigation", "crop")


@dataclass
class Context:
    fields: pd.DataFrame
    node_year: pd.DataFrame
    rights: pd.DataFrame
    groups: pd.DataFrame
    catchment: pd.DataFrame          # id, Slope, has_stream
    adj_i: np.ndarray = field(default=None)   # adjacent_to as row indices, both directions
    adj_j: np.ndarray = field(default=None)
    _ny: pd.Series = field(default=None)

    def ny(self, nodes: pd.Series, attr: str, years=None) -> np.ndarray:
        """node_year value for (node, attr, year); NaN where absent."""
        if self._ny is None:
            self._ny = self.node_year.set_index(["node", "attribute", "year"])["value"].sort_index()
        years = self.fields["year"].values if years is None else np.asarray(years)
        idx = pd.MultiIndex.from_arrays([nodes.astype(object).values, np.full(len(nodes), attr, dtype=object), years])
        return self._ny.reindex(idx).values.astype(float)

    def right(self, col):
        r = self.rights.set_index("id")[col]
        return self.fields["id"].map(r)


def _num(v):
    v = np.asarray(v, dtype=float)
    return v, ~np.isfinite(v)


# ---------------------------------------------------------------------------------------- water rights
@check("senior_priority", ("fallow", "irrigation"), 2, "num", "Field <- serves <- DiversionPoint.PRIORITY",
       "most senior (earliest) priority year among the diversion points serving the field", missing_is_answer=True)
def senior_priority(ctx, task):
    return _num(ctx.right("most_senior_priority"))


@check("source_type", ("fallow", "irrigation"), 2, "cat", "Field <- serves <- DiversionPoint.TYPE",
       "surface, well or both among the serving diversion points", missing_is_answer=True)
def source_type(ctx, task):
    v = ctx.right("source_type")
    return v.fillna("none").astype(str).values, v.isna().values


@check("n_rights", ("fallow", "irrigation"), 2, "num", "Field <- serves <- DiversionPoint.WRNUM",
       "number of distinct water rights serving the field", missing_is_answer=True)
def n_rights(ctx, task):
    return _num(ctx.right("n_rights"))


# ---------------------------------------------------------------------------------------- supply
@check("basin_supply", ("fallow", "crop"), 2, "num", "Field -> Catchment -> HUC12 -> HUC8, node_year",
       "basin supply index this year (% of normal: snow, reservoir storage, streamflow)")
def basin_supply(ctx, task):
    return _num(ctx.ny("huc8:" + ctx.fields["huc8"].fillna(""), "supply_index_apr1"))


@check("upstream_storage", ("fallow",), 3, "num", "Catchment <- FLOWS_TO* upstream <- Waterbody <- ReservoirStation",
       "capacity-weighted 1 April storage (% of average) of the reservoirs upstream, this year")
def upstream_storage(ctx, task):
    return _num(ctx.ny(ctx.fields["catchment"].fillna(""), "upstream_storage_pct"))


@check("precip_pct", ALL, 1, "num", "Catchment, node_year",
       "water-year precipitation of the field's catchment, % of the NHDPlus normal")
def precip_pct(ctx, task):
    return _num(ctx.ny(ctx.fields["catchment"].fillna(""), "precip_pct_normal"))


# ---------------------------------------------------------------------------------------- history
@check("last_label", ALL, 1, "cat", "Field -> PREVIOUS_YEAR (iou >= 0.9)",
       "the field's label last year (true label: allowed)", per_task=True, temporal=True)
def last_label(ctx, task):
    f = ctx.fields
    lab = f.set_index("id")[f"label_{task}"]
    prev = f["prev_id"].map(lab)
    miss = prev.isna() | (prev < 0)
    names = np.array(TASKS[task].classes + ("?",))
    v = names[prev.fillna(-1).astype(int).values]
    return np.where(miss, "missing", v), miss.values


@check("fallow_last_dry", ("fallow",), 2, "cat", "PREVIOUS_YEAR* joined to the basin supply index",
       "was the field fallow in its driest earlier year (lowest basin supply index)", temporal=True)
def fallow_last_dry(ctx, task):
    f = ctx.fields
    si = ctx.ny("huc8:" + f["huc8"].fillna(""), "supply_index_apr1")
    info = pd.DataFrame({"id": f["id"].values, "prev": f["prev_id"].values, "si": si,
                         "fallow": f["label_fallow"].values}).set_index("id")
    out, miss = np.full(len(f), "missing", dtype=object), np.ones(len(f), bool)
    prev_of, si_of, fal_of = info["prev"].to_dict(), info["si"].to_dict(), info["fallow"].to_dict()
    for k, fid in enumerate(f["id"].values):
        best, p, hops = None, prev_of.get(fid), 0
        while isinstance(p, str) and hops < 10:
            s, lab = si_of.get(p, np.nan), fal_of.get(p, -1)
            if np.isfinite(s) and lab >= 0 and (best is None or s < best[0]):
                best = (s, lab)
            p, hops = prev_of.get(p), hops + 1
        if best is not None:
            out[k], miss[k] = ("fallow" if best[1] == 1 else "active"), False
    return out, miss


# ---------------------------------------------------------------------------------------- terrain / basin
@check("stream_slope", ("irrigation",), 1, "num", "Catchment -> DRAINS_TO -> Flowline",
       "slope (m/m) of the catchment's stream; missing = no stream", missing_is_answer=True)
def stream_slope(ctx, task):
    s = ctx.catchment.set_index("id")["Slope"]
    return _num(ctx.fields["catchment"].map(s))


@check("upstream_farm_acres", ("fallow",), 1, "num", "precomputed catchment aggregate (node_year)",
       "agricultural acres upstream of the field's catchment this year")
def upstream_farm_acres(ctx, task):
    v = ctx.ny(ctx.fields["catchment"].fillna(""), "upstream_ag_acres")
    v = np.where(ctx.fields["catchment"].notna() & ~np.isfinite(v), 0.0, v)
    return _num(v)


# ---------------------------------------------------------------------------------------- dynamic
def _mean_over(i, j, P, n):
    s = np.zeros((n, P.shape[1]))
    np.add.at(s, i, P[j])
    c = np.bincount(i, minlength=n).astype(float)
    return s, c


def _source(probs, task, ctx, observed, src):
    P = probs[src].copy()
    if observed is not None:  # network with missing labels: observed labels replace predictions
        lab = ctx.fields[f"label_{src}"].values
        ok = observed & (lab >= 0)
        P[ok] = np.eye(P.shape[1])[lab[ok]]
    return P


@check("neighbour_pred", ALL, 3, "vec", "ADJACENT_TO + current predictions",
       "mean predicted class distribution of the adjacent fields (same year)", dynamic=True)
def neighbour_pred(ctx, task, probs, observed=None):
    P = _source(probs, task, ctx, observed, task)
    s, c = _mean_over(ctx.adj_i, ctx.adj_j, P, len(P))
    v = np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], 0.0)
    return v, c == 0


@check("same_right_pred", ("fallow",), 3, "vec", "serves <- DiversionPoint -> serves (water right / delivery area)",
       "mean predicted class distribution of the other fields sharing a water right or delivery area this year",
       dynamic=True)
def same_right_pred(ctx, task, probs, observed=None):
    P = _source(probs, task, ctx, observed, task)
    f = ctx.fields
    row = pd.Series(np.arange(len(f)), index=f["id"].values)
    g = ctx.groups[ctx.groups["id"].isin(row.index)]
    r = row.loc[g["id"]].values
    key = g["group"].astype(str).values + "|" + f["year"].values[r].astype(str)   # same year only
    codes, gi = np.unique(key, return_inverse=True)
    S = np.zeros((len(codes), P.shape[1]))
    np.add.at(S, gi, P[r])
    N = np.bincount(gi, minlength=len(codes)).astype(float)
    num = np.zeros_like(P)
    np.add.at(num, r, S[gi] - P[r])
    den = np.bincount(r, weights=N[gi] - 1, minlength=len(f))
    v = np.where(den[:, None] > 0, num / np.maximum(den, 1)[:, None], 0.0)
    return v, den <= 0


@check("pred_crop", ("fallow", "irrigation"), 1, "vec", "crop model output for the field",
       "predicted crop-group distribution (cross-task)", dynamic=True, source_task="crop")
def pred_crop(ctx, task, probs, observed=None):
    if "crop" not in probs:
        return np.zeros((len(ctx.fields), len(TASKS["crop"].classes))), np.ones(len(ctx.fields), bool)
    return probs["crop"], np.zeros(len(ctx.fields), bool)
