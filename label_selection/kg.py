"""Field-to-field links from the knowledge graph, for one list of fields (one year).

Links (both fields must be in the list, so links to fields outside it are not counted)
  touching      Field -adjacent_to- Field
  place_of_use  same PlaceOfUse     (PlaceOfUse -covers-> Field)
  same_right    same WaterRight     (WaterRight -used_on-> PlaceOfUse -covers-> Field)
  same_source   same DiversionPoint (DiversionPoint -under_right-> WaterRight ...; active points only)
  delivery      same DeliveryArea   (DeliveryArea -covers-> Field)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import edges

INACTIVE = {"Lapsed", "Abandoned", "Withdrawn", "Forfeited", "Terminated", "Rejected", "Expired", "Disallowed"}


def touching(graph: Path, ids: pd.Series):
    """(i, j) row pairs of touching fields, both directions."""
    row = pd.Series(np.arange(len(ids)), index=ids.values)
    a = edges(graph, "adjacent_to", "field", "field")
    a = a[a.src.isin(row.index) & a.dst.isin(row.index)]
    i, j = row.loc[a.src].to_numpy(), row.loc[a.dst].to_numpy()
    keep = i != j
    return np.r_[i[keep], j[keep]], np.r_[j[keep], i[keep]]


def groups(graph: Path, ids: pd.Series) -> dict:
    """{link name: DataFrame(row, group)}: which group node each field belongs to."""
    row = pd.Series(np.arange(len(ids)), index=ids.values)
    out = {}
    cov = edges(graph, "covers", "place_of_use", "field")
    cov = cov[cov.dst.isin(row.index)]
    fp = pd.DataFrame({"row": row.loc[cov.dst].to_numpy(), "pou": cov.src.to_numpy()})
    out["place_of_use"] = fp.rename(columns={"pou": "group"})
    uo = edges(graph, "used_on", "water_right", "place_of_use").rename(columns={"src": "right", "dst": "pou"})
    fr = fp.merge(uo, on="pou")[["row", "right"]].drop_duplicates()
    out["same_right"] = fr.rename(columns={"right": "group"})
    dp = pq.read_table(graph / "nodes" / "diversion_point.parquet", columns=["id", "STATUS", "TYPE"]).to_pandas()
    active = dp.id[~dp.STATUS.fillna("").isin(INACTIVE) & (dp.TYPE != "Abandonded Well")]
    ur = edges(graph, "under_right", "diversion_point", "water_right").rename(columns={"src": "point", "dst": "right"})
    ur = ur[ur.point.isin(active)]
    out["same_source"] = fr.merge(ur, on="right")[["row", "point"]].drop_duplicates().rename(columns={"point": "group"})
    cov = edges(graph, "covers", "delivery_area", "field")
    cov = cov[cov.dst.isin(row.index)]
    out["delivery"] = pd.DataFrame({"row": row.loc[cov.dst].to_numpy(), "group": cov.src.to_numpy()})
    return out


def linked_fields(graph: Path, fields: pd.DataFrame) -> np.ndarray:
    """For each field: how many other fields of the same HUC8 it is linked to by any link above
    (each linked field counted once, however many links join them). Done one HUC8 at a time."""
    N = len(fields)
    h8 = fields.huc8.to_numpy()
    ti, tj = touching(graph, fields.id)
    gr = groups(graph, fields.id)
    deg = np.zeros(N, dtype=np.int64)
    for h in np.unique(h8):
        rows = np.flatnonzero(h8 == h)
        local = np.full(N, -1)
        local[rows] = np.arange(len(rows))
        n = len(rows)
        keep = (local[ti] >= 0) & (local[tj] >= 0)
        codes = [local[ti[keep]].astype(np.int64) * n + local[tj[keep]]]
        for g in gr.values():
            g = g[local[g.row.to_numpy()] >= 0]
            for _, m in g.groupby("group").row:
                m = local[m.to_numpy()]
                if len(m) > 1:
                    codes.append(np.repeat(m, len(m)).astype(np.int64) * n + np.tile(m, len(m)))
        c = np.unique(np.concatenate(codes))
        i, j = c // n, c % n
        deg[rows] = np.bincount(i[i != j], minlength=n)
    return deg
