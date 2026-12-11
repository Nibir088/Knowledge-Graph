"""Graph lookups for a list of field-years: partners (adjacency rings, water network, delivery area, HUC12 / HUC10)
and facts. No labels are read here. All partners are field-years of the list (the training field-years) and of the
SAME year; the field itself is never its own partner.

Partners (multi-hop)
  adjacency ring 1   fields sharing a boundary (adjacent_to)
  adjacency ring 2   fields exactly 2 adjacent_to steps away (neighbours of neighbours, not ring 1)
  adjacency ring 3   fields exactly 3 steps away (not ring 1 or 2). The rings move only through the listed
                     field-years (the training subgraph).
  place_of_use       fields covered by the same place-of-use polygon(s)          PlaceOfUse -covers-> Field
  same_right         fields covered by ANY place of use of the same water right(s)
                     Field <-covers- PlaceOfUse <-used_on- WaterRight -used_on-> PlaceOfUse -covers-> Field
  same_source        fields under ANY water right fed by the same ACTIVE diversion point(s)
                     ... WaterRight <-under_right- DiversionPoint -under_right-> WaterRight ...
  delivery           fields in the same canal delivery area(s)
  huc12, huc10       fields in the same HUC12 / HUC10 (HUC10 = first 10 digits of the HUC12 code)
  The water and area groups include the closer hops (same_right includes place_of_use where that place of use has
  a water right; huc10 includes huc12);
  the adjacency rings do not.

Spatial (from the AlphaEarth predictions of OTHER fields of the same year; the field itself is left out)
  adjacent     mean predicted probabilities of the fields sharing a boundary (adjacent_to), + how many
  huc12        mean predicted probabilities of the other fields in the same HUC12, + how many
Network, other fields (same rule)
  place_of_use mean predicted probabilities of the other fields covered by the same place-of-use polygon(s)
  delivery     mean predicted probabilities of the other fields in the same canal delivery area(s)
Network, facts of the field itself
  water_right  from PlaceOfUse -covers-> Field, WaterRight -used_on-> PlaceOfUse, DiversionPoint -under_right->
               WaterRight (active points only): has a place of use, number of water rights, earliest priority
               year, has a surface point, has a well point, in a delivery area
  catchment    from Catchment -contains-> Field: mean annual precipitation and temperature, max elevation,
               stream slope, stream order, and this year's water-year precipitation / the catchment's
               2021-2025 mean (1 = a normal year)
A field-year with no value for a block gets zeros and a missing flag for that block.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

INACTIVE = {"Lapsed", "Abandoned", "Withdrawn", "Forfeited", "Terminated", "Rejected", "Expired", "Disallowed"}
SURFACE = {"Surface", "Rediversion", "Spring", "Drain", "Point to Point"}
WELL = {"Underground"}


def edges(graph: Path, rel: str, src_type: str, dst_type: str, cols=()) -> pd.DataFrame:
    p = graph / "edges" / f"{rel}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["src", "dst", *cols])
    names = pq.read_schema(p).names
    return pq.read_table(p, columns=["src", "dst", *[c for c in cols if c in names]],
                         filters=[("src_type", "==", src_type), ("dst_type", "==", dst_type)]).to_pandas()


def node(graph: Path, t: str, cols) -> pd.DataFrame:
    p = graph / "nodes" / f"{t}.parquet"
    names = pq.read_schema(p).names
    return pq.read_table(p, columns=[c for c in cols if c in names]).to_pandas()


def pair_mean(i, j, P, N):
    """mean of P[j] over the partners j of each i (rows with no partner: 0), and the partner count."""
    n = np.bincount(i, minlength=N).astype(float)
    S = np.stack([np.bincount(i, weights=P[j, c], minlength=N) for c in range(P.shape[1])], 1)
    return S / np.maximum(n, 1)[:, None], n


def group_mean(r, key, P, N):
    """mean of P over the OTHER members of each group (r = member rows, key = group|year); a row in several
    groups gets the mean over all their other members (a member shared by two groups counts twice)."""
    g, codes = pd.factorize(pd.Series(key))
    G = len(codes)
    rg = np.unique(np.asarray(r, np.int64) * G + g)            # a row counts once per group
    r, g = rg // G, rg % G
    cnt = np.bincount(g, minlength=G).astype(float)
    n = np.bincount(r, weights=cnt[g] - 1, minlength=N)
    S = np.zeros((N, P.shape[1]))
    for c in range(P.shape[1]):
        tot = np.bincount(g, weights=P[r, c], minlength=G)
        S[:, c] = np.bincount(r, weights=tot[g] - P[r, c], minlength=N)
    return S / np.maximum(n, 1)[:, None], n


def _expand(fi, fm, indptr, nbr):
    """for each pair (fi, fm): pairs (fi, every neighbour of fm)."""
    deg = indptr[fm + 1] - indptr[fm]
    first = np.repeat(np.cumsum(deg) - deg, deg)
    pos = np.repeat(indptr[fm], deg) + np.arange(deg.sum()) - first
    return np.repeat(fi, deg), nbr[pos]


def priority_year(p) -> float:
    s = str(p).strip()
    return float(s[:4]) if s[:4].isdigit() and len(s) >= 4 and s[:4] != "0000" else np.nan


class Context:
    """Graph lookups for a fixed list of field-years (row order = ids)."""

    def __init__(self, graph, ids: pd.Series, years: np.ndarray, log=print):
        self.graph, self.N = Path(graph), len(ids)
        self.row = pd.Series(np.arange(self.N), index=ids.values)
        self.years = years
        g = self.graph
        a = edges(g, "adjacent_to", "field", "field")
        a = a[a["src"].isin(self.row.index) & a["dst"].isin(self.row.index)]
        s, d = self.row.loc[a["src"]].values, self.row.loc[a["dst"]].values
        keep = (years[s] == years[d]) & (s != d)
        s, d = s[keep], d[keep]
        c = np.unique(np.r_[s.astype(np.int64) * self.N + d, d.astype(np.int64) * self.N + s])
        self.adj = (c // self.N, c % self.N)
        cf = edges(g, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
        hc = edges(g, "contains", "huc12", "catchment").drop_duplicates("dst").set_index("dst")["src"]
        self.catchment = ids.map(cf).values
        self.huc12 = pd.Series(self.catchment).map(hc).values
        cov = edges(g, "covers", "place_of_use", "field")
        self.pou = cov[cov["dst"].isin(self.row.index)]
        cov = edges(g, "covers", "delivery_area", "field")
        self.da = cov[cov["dst"].isin(self.row.index)]
        log(f"[context] adjacent pairs {len(s):,}; place-of-use covers {len(self.pou):,}; delivery covers {len(self.da):,}")

    def _groups(self, cov):
        r = self.row.loc[cov["dst"]].values
        return r, cov["src"].astype(str).values + "|" + self.years[r].astype(str)

    def spatial(self, P) -> dict:
        out = {}
        m, n = pair_mean(*self.adj, P, self.N)
        out["adjacent"] = (m, n)
        ok = pd.notna(self.huc12)
        r = np.flatnonzero(ok)
        out["huc12"] = group_mean(r, self.huc12[ok].astype(str) + "|" + self.years[ok].astype(str), P, self.N)
        out["place_of_use"] = group_mean(*self._groups(self.pou), P, self.N)
        out["delivery"] = group_mean(*self._groups(self.da), P, self.N)
        return out

    def adjacency_rings(self, hops=3) -> dict:
        """{1: (i, j), 2: (i, j), ...}: pairs of rows exactly h adjacent_to steps apart."""
        N = self.N
        i, j = self.adj
        indptr = np.r_[0, np.cumsum(np.bincount(i, minlength=N))]      # self.adj is sorted by i
        seen = np.union1d(i * N + j, np.arange(N, dtype=np.int64) * (N + 1))
        rings, fi, fm = {1: (i, j)}, i, j
        for h in range(2, hops + 1):
            a, b = _expand(fi, fm, indptr, j)
            c = np.unique(a * N + b)
            c = c[~np.isin(c, seen, assume_unique=True)]
            seen = np.union1d(seen, c)
            fi, fm = c // N, c % N
            rings[h] = (fi, fm)
        return rings

    def active_points(self) -> pd.DataFrame:
        dp = node(self.graph, "diversion_point", ["id", "STATUS", "TYPE", "PRIORITY"])
        return dp[~dp["STATUS"].fillna("").isin(INACTIVE) & (dp["TYPE"] != "Abandonded Well")]

    def groups(self) -> dict:
        """{name: (member rows, group key)} for place_of_use, same_right, same_source, delivery, huc12, huc10."""
        g, yr = self.graph, self.years.astype(str)
        out = {"place_of_use": self._groups(self.pou)}
        fp = pd.DataFrame({"r": self.row.loc[self.pou["dst"]].values, "pou": self.pou["src"].values})
        uo = edges(g, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
        fr = fp.merge(uo, on="pou")[["r", "right"]].drop_duplicates()
        out["same_right"] = (fr["r"].values, fr["right"].astype(str).values + "|" + yr[fr["r"].values])
        ur = edges(g, "under_right", "diversion_point", "water_right").rename(columns={"src": "point", "dst": "right"})
        ur = ur[ur["point"].isin(self.active_points()["id"])]
        fs = fr.merge(ur, on="right")[["r", "point"]].drop_duplicates()
        out["same_source"] = (fs["r"].values, fs["point"].astype(str).values + "|" + yr[fs["r"].values])
        out["delivery"] = self._groups(self.da)
        has = np.array([isinstance(h, str) for h in self.huc12])
        r = np.flatnonzero(has)
        h12 = self.huc12[has].astype(str)
        out["huc12"] = (r, h12 + "|" + yr[r])
        out["huc10"] = (r, np.array([h[:16] for h in h12]) + "|" + yr[r])      # "huc12:" + 10 digits
        return out

    def water_right(self) -> np.ndarray:
        g = self.graph
        dp = self.active_points()
        dp = dp.assign(prio=dp["PRIORITY"].map(priority_year), surface=dp["TYPE"].isin(SURFACE),
                       well=dp["TYPE"].isin(WELL))
        ur = edges(g, "under_right", "diversion_point", "water_right").merge(dp, left_on="src", right_on="id")
        wr = ur.groupby("dst").agg(prio=("prio", "min"), surface=("surface", "any"), well=("well", "any"))
        uo = edges(g, "used_on", "water_right", "place_of_use").merge(wr, left_on="src", right_index=True)
        pou = uo.groupby("dst").agg(n_rights=("src", "nunique"), prio=("prio", "min"),
                                    surface=("surface", "any"), well=("well", "any"))
        f = self.pou.merge(pou, left_on="src", right_index=True, how="left")
        f = f.groupby("dst").agg(n_rights=("n_rights", "sum"), prio=("prio", "min"),
                                 surface=("surface", "max"), well=("well", "max"))
        f = f.reindex(self.row.index)
        has_pou = self.row.index.isin(self.pou["dst"])
        in_da = self.row.index.isin(self.da["dst"])
        prio = f["prio"].values.astype(float)
        X = np.c_[has_pou, np.log1p(f["n_rights"].fillna(0).values.astype(float)),
                  np.nan_to_num((prio - 1900) / 50), np.isnan(prio), f["surface"].fillna(False).values.astype(float),
                  f["well"].fillna(False).values.astype(float), in_da]
        return X.astype(np.float32)

    def catchment_facts(self) -> np.ndarray:
        c = node(self.graph, "catchment", ["id", "precip_mm_yr", "temp_c_yr", "MaxElevSmo", "Slope", "StreamOrde"] +
                 [f"ppt_wy_mm_{y}" for y in range(2015, 2031)])
        c = c.set_index("id")
        wy = [k for k in c.columns if k.startswith("ppt_wy_mm_")]
        rel = pd.DataFrame(index=c.index)
        if wy:
            mean = c[wy].mean(1)
            for k in wy:
                rel[int(k[-4:])] = c[k] / mean
        cc = c.reindex(self.catchment)
        base = cc[["precip_mm_yr", "temp_c_yr", "MaxElevSmo", "Slope", "StreamOrde"]].to_numpy(float) \
            if {"precip_mm_yr", "temp_c_yr", "MaxElevSmo", "Slope", "StreamOrde"} <= set(cc.columns) else \
            np.full((self.N, 5), np.nan)
        yr = np.full(self.N, np.nan)
        if len(rel.columns):
            R = rel.reindex(self.catchment)
            for y in rel.columns:
                m = self.years == y
                yr[m] = R[y].values[m]
        X = np.c_[base, yr]
        miss = np.isnan(X).any(1)
        return np.c_[np.nan_to_num(X), miss].astype(np.float32)
