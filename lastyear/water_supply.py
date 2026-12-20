"""Where each field's water comes from, how much there is this year, and which canal system it is on: walks the
knowledge graph upstream and along the canal network.

    field -> place of use -> water right -> active diversion points          (its sources, their priority dates)
    field -> delivery area <- canal network (flows_to, walked upstream) <- diversion points at the intake
    source diversion point -> its catchment -> all catchments upstream (flows_to, main path)
        -> SNOTEL snowpack (April 1 vs median), reservoir storage (end of March vs average),
           stream gauge flow (this year vs last year), precipitation (water year vs the catchment normal)

Per field (this year and last year): % of normal for each, the number of stations behind it, the field's seniority
(earliest priority year, and its rank among active diversion points of the same kind in the same HUC8) and its canal
system (DistributionSystem of its delivery area, the canals and the river at the intake). A field with no surface
source uses its own catchment. Used by agent_step.py (tools `supply` and `canal`, model inputs, graph links).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import edges
from kg import INACTIVE

SURFACE = {"Surface", "Rediversion", "Spring", "Drain", "Point to Point"}
GENERIC = ("UNNAMED", "UNDERGROUND", "WELL", "SEEPAGE", "WASTE", "DRAIN")


def nodes(graph: Path, name: str, cols):
    names = pq.read_schema(graph / "nodes" / f"{name}.parquet").names
    return pq.read_table(graph / "nodes" / f"{name}.parquet", columns=[c for c in cols if c in names]).to_pandas()


def col(df, c):
    return pd.to_numeric(df[c], errors="coerce").to_numpy(float) if c in df else np.full(len(df), np.nan)


def year_of(s):
    y = pd.to_numeric(pd.Series(s).astype(str).str[:4], errors="coerce")
    return y.where((y >= 1800) & (y <= 2035)).to_numpy(float)


class Supply:
    # columns of the per-catchment matrix that is summed upstream
    M = ["ppt_now", "ppt_last", "ppt_norm", "swe_now", "swe_last", "swe_med", "res_now", "res_last", "res_avg",
         "res_cap", "q_now", "q_last", "area", "n_snotel", "n_res", "n_gauge"]

    def __init__(self, graph: Path, ids: pd.Series, year: int, log=print):
        self.year, n = year, len(ids)
        self.n = n
        row = pd.Series(np.arange(n), index=ids.values)
        y0, y1 = year, year - 1
        # ---- catchments and what is summed upstream
        cat = nodes(graph, "catchment", ["id", "AreaSqKm", "TotDASqKm", "precip_mm_yr",
                                         f"ppt_wy_mm_{y0}", f"ppt_wy_mm_{y1}"])
        C = len(cat)
        cidx = pd.Series(np.arange(C), index=cat.id.values)
        area = np.nan_to_num(col(cat, "AreaSqKm"))
        pn, p0, p1 = col(cat, "precip_mm_yr"), col(cat, f"ppt_wy_mm_{y0}"), col(cat, f"ppt_wy_mm_{y1}")
        ok = lambda v: np.isfinite(v) & (v > 0) & (v < 6000)          # mm per year; anything else is not rain
        self.ppt_ok = bool(np.mean(ok(p0)) > 0.5 and np.mean(ok(pn)) > 0.5)
        if not self.ppt_ok:
            log(f"  supply: catchment precipitation looks wrong (median {np.nanmedian(p0):.0f} mm), left out")
        A = np.zeros((C, len(self.M)))
        m = ok(pn) & ok(p0) & ok(p1) if self.ppt_ok else np.zeros(C, bool)
        A[m, 0], A[m, 1], A[m, 2] = area[m] * p0[m], area[m] * p1[m], area[m] * pn[m]
        A[:, 12] = area

        def stations(node, cols, fill):
            t = nodes(graph, node, ["id"] + cols)
            ce = edges(graph, "contains", "catchment", node)
            t = t.merge(ce.rename(columns={"src": "cat", "dst": "id"}), on="id")
            t["ci"] = cidx.reindex(t.cat).to_numpy()
            t = t[t.ci.notna()]
            fill(t, t.ci.astype(int).to_numpy())

        def snotel(t, ci):
            a, b, c = col(t, f"swe_apr1_in_{y0}"), col(t, f"swe_apr1_in_{y1}"), col(t, "swe_apr1_median_in")
            k = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (c > 0)
            for j, v in ((3, a), (4, b), (5, c)):
                np.add.at(A[:, j], ci[k], v[k])
            np.add.at(A[:, 13], ci[k], 1)

        def reservoir(t, ci):
            a, b, c = col(t, f"storage_mar_acft_{y0}"), col(t, f"storage_mar_acft_{y1}"), col(t, "storage_mar_avg_acft")
            cap = col(t, "capacity")
            k = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (c > 0)
            for j, v in ((6, a), (7, b), (8, c), (9, np.nan_to_num(cap))):
                np.add.at(A[:, j], ci[k], v[k])
            np.add.at(A[:, 14], ci[k], 1)

        def gauge(t, ci):
            a, b = col(t, f"mean_cfs_{y0}"), col(t, f"mean_cfs_{y1}")
            k = np.isfinite(a) & np.isfinite(b) & (b > 0)
            for j, v in ((10, a), (11, b)):
                np.add.at(A[:, j], ci[k], v[k])
            np.add.at(A[:, 15], ci[k], 1)

        for node, cols, fill in (("snotel_station", [f"swe_apr1_in_{y0}", f"swe_apr1_in_{y1}", "swe_apr1_median_in"], snotel),
                                 ("reservoir_station", [f"storage_mar_acft_{y0}", f"storage_mar_acft_{y1}",
                                                        "storage_mar_avg_acft", "capacity"], reservoir),
                                 ("stream_gauge", [f"mean_cfs_{y0}", f"mean_cfs_{y1}"], gauge)):
            if (graph / "nodes" / f"{node}.parquet").exists():
                stations(node, cols, fill)
        self.acc = self.upstream(graph, cidx, col(cat, "TotDASqKm"), A)
        # ---- catchment -> HUC8
        hc = edges(graph, "contains", "huc12", "catchment")
        huc8 = pd.Series(hc.src.str.replace("huc12:", "", regex=False).str[:8].values, index=hc.dst.values)
        huc8 = huc8[~huc8.index.duplicated()]
        # ---- field -> its own catchment
        ct = edges(graph, "contains", "catchment", "field")
        ct = ct[ct.dst.isin(row.index)].drop_duplicates("dst")
        self.own = np.full(n, -1)
        self.own[row.loc[ct.dst].to_numpy()] = cidx.reindex(ct.src).fillna(-1).astype(int).to_numpy()
        self.huc8 = np.full(n, None, dtype=object)
        self.huc8[row.loc[ct.dst].to_numpy()] = huc8.reindex(ct.src).to_numpy()
        # ---- field -> rights -> active diversion points
        dp = nodes(graph, "diversion_point", ["id", "STATUS", "TYPE", "PRIORITY", "SOURCE", "CFS"])
        dp = dp[~dp.STATUS.fillna("").isin(INACTIVE) & (dp.TYPE != "Abandonded Well")]
        dc = edges(graph, "contains", "catchment", "diversion_point").drop_duplicates("dst")
        dp = dp.merge(dc.rename(columns={"src": "cat", "dst": "id"}), on="id", how="left")
        dp["ci"] = cidx.reindex(dp.cat).fillna(-1).astype(int).to_numpy()
        dp["h8"] = huc8.reindex(dp.cat).to_numpy()
        dp["yr"] = year_of(dp.PRIORITY)
        dp["surface"] = dp.TYPE.isin(SURFACE)
        cov = edges(graph, "covers", "place_of_use", "field")
        cov = cov[cov.dst.isin(row.index)]
        fp = pd.DataFrame({"row": row.loc[cov.dst].to_numpy(), "pou": cov.src.to_numpy()})
        uo = edges(graph, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
        ur = edges(graph, "under_right", "diversion_point", "water_right").rename(columns={"src": "id", "dst": "right"})
        fr = fp.merge(uo, on="pou")[["row", "right"]].drop_duplicates()
        rp = fr.merge(ur, on="right").merge(dp, on="id").drop_duplicates(["row", "id"])
        # seniority: share of active points of the same kind in the same HUC8 with an earlier priority year
        self.senior_year = np.full(n, np.nan)
        self.senior_rank = np.full(n, np.nan)
        self.kind = np.full(n, "no water right found", dtype=object)
        self.sources = [[] for _ in range(n)]           # source catchments
        self.src_from = np.full(n, "own", dtype=object)    # rights, canal or own
        self.river = [set() for _ in range(n)]          # (HUC8, source name) of surface points
        ref = {}
        for (h, s), g in dp[dp.yr.notna() & dp.h8.notna()].groupby(["h8", "surface"]):
            ref[(h, s)] = np.sort(g.yr.to_numpy())
        for r, g in rp.groupby("row"):
            surf = g[g.surface]
            self.kind[r] = ("surface water (river, canal, spring)" if len(surf) == len(g) else
                            "surface water and wells" if len(surf) else "wells only (groundwater)")
            use = surf if len(surf) else g
            yr = use.yr.dropna()
            if len(yr):
                y_ = yr.min()
                self.senior_year[r] = y_
                h = use.h8.dropna()
                ys = ref.get((h.iloc[0], bool(len(surf)))) if len(h) else None
                if ys is not None and len(ys) > 10:
                    self.senior_rank[r] = np.searchsorted(ys, y_) / len(ys)
            self.sources[r] = sorted(set(surf.ci[surf.ci >= 0]))
            if self.sources[r]:
                self.src_from[r] = "rights"
            for h, s in zip(surf.h8, surf.SOURCE.fillna("").astype(str)):
                s = " ".join(s.upper().split())
                if len(s) > 2 and not any(w in s for w in GENERIC) and h is not None:
                    self.river[r].add((h, s))
        # ---- canal systems: delivery area -> upstream along the canal network -> intake points
        self.canal = np.full(n, None, dtype=object)
        self.canal_info = {}
        if (graph / "nodes" / "delivery_area.parquet").exists():
            self._canals(graph, row, dp)
        has = np.array([len(s) > 0 for s in self.sources])
        log(f"  supply: {np.mean(self.kind != 'no water right found'):.0%} of fields with a water right, "
            f"{has.mean():.0%} with a surface source; {np.mean(self.canal != None):.0%} on a canal system "
            f"({len(self.canal_info)} systems); stations: {int(A[:, 13].sum())} SNOTEL, {int(A[:, 14].sum())} "
            f"reservoirs, {int(A[:, 15].sum())} gauges")

    @staticmethod
    def upstream(graph, cidx, totda, A):
        """Sum A over each catchment and everything upstream of it (flows_to; where a catchment has several
        downstream catchments only the main path, the one with the largest drainage area, carries it on)."""
        ft = edges(graph, "flows_to", "catchment", "catchment")
        s, d = cidx.reindex(ft.src).to_numpy(), cidx.reindex(ft.dst).to_numpy()
        k = np.isfinite(s) & np.isfinite(d)
        s, d = s[k].astype(int), d[k].astype(int)
        e = pd.DataFrame({"s": s, "d": d, "da": np.nan_to_num(totda[d], nan=-1)})
        e = e[e.s != e.d].sort_values("da", ascending=False).drop_duplicates("s")
        C = len(A)
        down = np.full(C, -1)
        down[e.s.to_numpy()] = e.d.to_numpy()
        indeg = np.bincount(down[down >= 0], minlength=C)
        acc = A.copy()
        q = deque(np.flatnonzero(indeg == 0))
        seen = 0
        while q:
            c = q.popleft()
            seen += 1
            t = down[c]
            if t >= 0:
                acc[t] += acc[c]
                indeg[t] -= 1
                if indeg[t] == 0:
                    q.append(t)
        return acc        # catchments on a loop (seen < C) keep their own values

    def _canals(self, graph, row, dp):
        da = nodes(graph, "delivery_area", ["id", "DistributionSystem"])
        cov = edges(graph, "covers", "delivery_area", "field")
        cov = cov[cov.dst.isin(row.index)]
        sh = pq.read_table(graph / "edges" / "covers.parquet", columns=["src", "dst", "share"],
                           filters=[("src_type", "==", "delivery_area")]).to_pandas()
        cov = cov.merge(sh, on=["src", "dst"], how="left").sort_values("share", ascending=False).drop_duplicates("dst")
        dt = edges(graph, "delivers_to", "network_node", "delivery_area")
        nf = pq.read_table(graph / "edges" / "flows_to.parquet",
                           columns=["src", "dst", "FlowlineType", "FlowlineName"],
                           filters=[("src_type", "==", "network_node")]).to_pandas()
        up = {}
        for a, b, t, nm in zip(nf.src, nf.dst, nf.FlowlineType, nf.FlowlineName):
            up.setdefault(b, []).append((a, t, nm))
        di = edges(graph, "diverts_into", "diversion_point", "network_node")
        pts = dp.set_index("id")
        into = di[di.src.isin(pts.index)].groupby("dst").src.apply(list).to_dict()
        name = da.set_index("id").DistributionSystem.fillna("").astype(str).str.strip(" *")
        info = {}
        for a in cov.src.unique():
            key = name.get(a) or a
            start = dt.src[dt.dst == a].tolist()
            seen, qd, canals, rivers, srcs = set(start), deque(start), [], [], set()
            while qd and len(seen) < 400:
                v = qd.popleft()
                for p in into.get(v, []):
                    if pts.surface.get(p, False) and pts.ci.get(p, -1) >= 0:
                        srcs.add(int(pts.ci[p]))
                for u, t, nm in up.get(v, []):
                    nm = str(nm) if isinstance(nm, str) and nm.strip() else None
                    if nm:
                        (rivers if t == 0 else canals).append(nm)
                    if u not in seen:
                        seen.add(u)
                        qd.append(u)
            d = info.setdefault(key, {"canals": [], "rivers": [], "sources": set()})
            d["canals"] += [c for c in dict.fromkeys(canals) if c not in d["canals"]]
            d["rivers"] += [c for c in dict.fromkeys(rivers) if c not in d["rivers"]]
            d["sources"] |= srcs
        akey = {a: (name.get(a) or a) for a in cov.src.unique()}
        rr = row.loc[cov.dst].to_numpy()
        for r, a in zip(rr, cov.src):
            self.canal[r] = akey[a]
            if not self.sources[r]:                      # canal intake as the source when no right was found
                self.sources[r] = sorted(info[akey[a]]["sources"])
                if self.sources[r]:
                    self.src_from[r] = "canal"
        self.canal_info = info

    # ------------------------------------------------------------------ per field
    def values(self, r):
        """Upstream values for field r at its main source: of its surface sources (from its rights, else its canal's
        intake) the one with the largest area upstream (sources on one river would otherwise count the same
        stations twice); else its own catchment."""
        src = self.sources[r] or ([self.own[r]] if self.own[r] >= 0 else [])
        if not src:
            return None, False
        return self.acc[max(src, key=lambda c: self.acc[c, 12])], bool(self.sources[r])

    @staticmethod
    def pct(a, b):
        return round(100 * a / b) if b > 0 and np.isfinite(a) else None

    def facts(self, r):
        v, surf = self.values(r)
        out = {"water_source": self.kind[r]}
        if np.isfinite(self.senior_year[r]):
            rk = self.senior_rank[r]
            out["seniority"] = {"earliest_priority_year": int(self.senior_year[r])}
            if np.isfinite(rk):
                out["seniority"]["rank_in_basin"] = (f"{'senior' if rk < 0.33 else 'junior' if rk > 0.67 else 'middle'}"
                                                     f" (older than {100 - round(100 * rk)}% of active rights "
                                                     f"of this kind in the basin)")
        if v is None:
            return out | {"supply": "no catchment found"}
        g = dict(zip(self.M, v))
        out["supply_measured_upstream_of"] = {"rights": "its main surface diversion point",
                                              "canal": "its canal's intake on the river",
                                              "own": "its own catchment (no surface source found)"}[self.src_from[r]]
        out["upstream"] = {"area_km2": round(g["area"]), "snotel_stations": int(g["n_snotel"]),
                           "reservoirs": int(g["n_res"]), "stream_gauges": int(g["n_gauge"])}

        def yr(k):
            d = {}
            if self.ppt_ok:
                d["precipitation_pct_of_normal"] = self.pct(g[f"ppt_{k}"], g["ppt_norm"])
            if g["n_snotel"]:
                d["snowpack_apr1_pct_of_median"] = self.pct(g[f"swe_{k}"], g["swe_med"])
            if g["n_res"]:
                d["reservoir_storage_march_pct_of_average"] = self.pct(g[f"res_{k}"], g["res_avg"])
                if g["res_cap"] > 0:
                    d["reservoir_storage_march_pct_of_capacity"] = self.pct(g[f"res_{k}"], g["res_cap"])
            return {a: b for a, b in d.items() if b is not None}

        out[f"this_year_{self.year}"] = yr("now")
        out[f"last_year_{self.year - 1}"] = yr("last")
        if g["n_gauge"] and g["q_last"] > 0:
            out["river_flow_this_year_vs_last_year"] = f"x{g['q_now'] / g['q_last']:.2f}"
        return out

    def matrix(self):
        """Model inputs per field: log ratios of this year's and last year's supply to normal, the change, flow
        ratio, seniority, surface share; standardized, missing -> 0, plus missing flags."""
        n = self.n
        Z = np.full((n, 10), np.nan)
        lr = lambda a, b: np.log(a / b) if b > 0 and a > 0 else np.nan
        for r in range(n):
            v, surf = self.values(r)
            if v is not None:
                g = dict(zip(self.M, v))
                if self.ppt_ok:
                    Z[r, 0], Z[r, 1] = lr(g["ppt_now"], g["ppt_norm"]), lr(g["ppt_last"], g["ppt_norm"])
                if g["n_snotel"]:
                    Z[r, 2], Z[r, 3] = lr(g["swe_now"], g["swe_med"]), lr(g["swe_last"], g["swe_med"])
                if g["n_res"]:
                    Z[r, 4], Z[r, 5] = lr(g["res_now"], g["res_avg"]), lr(g["res_last"], g["res_avg"])
                if g["n_gauge"]:
                    Z[r, 6] = lr(g["q_now"], g["q_last"])
                Z[r, 9] = float(surf)
            Z[r, 7] = self.senior_rank[r]
            Z[r, 8] = float(self.canal[r] is not None)
        keep = np.isfinite(Z).mean(0) > 0.05
        Z = Z[:, keep]
        Zm = np.isfinite(Z)
        mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
        return np.hstack([np.where(Zm, (Z - mu) / sd, 0.0), ~Zm]).astype(np.float32)

    def groups(self):
        """Extra graph links: fields on the same canal system, fields drawing from the same named river or creek
        in the same HUC8. {name: (rows, group ids)} like the other group links."""
        out = {}
        r = np.flatnonzero(self.canal != None)
        out["canal_system"] = (r, pd.factorize(self.canal[r])[0])
        rows, keys = [], []
        for i, s in enumerate(self.river):
            for k in s:
                rows.append(i)
                keys.append("|".join(k))
        out["same_river"] = (np.array(rows, int), pd.factorize(np.array(keys, dtype=object))[0] if keys else
                             np.array([], int))
        return out
