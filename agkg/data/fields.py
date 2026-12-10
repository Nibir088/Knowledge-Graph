"""The field-year table every step reads: one row per agricultural field and survey year.

columns: id, year, OBJECTID, Acres, lon, lat, catchment, huc12, huc8, huc6, prev_id, prev_iou,
         label_<task> (class index, -1 = no label), raw label columns, huc8_role, split
         (split by years x HUC8s; with --temporal off the pipeline uses split_space instead)
"""
from __future__ import annotations

import pandas as pd

from ..config import AG_FILTER, PREV_IOU, TASKS
from ..eval.splits import assign, huc8_roles
from ..kg import KG


def build_fields(kg: KG, test_huc8=None, val_huc8=None) -> pd.DataFrame:
    cols = ["id", "year", "OBJECTID", "Acres", "lon", "lat", AG_FILTER[0]] + sorted({t.column for t in TASKS.values()})
    f = kg.node("field", cols)
    f = f[f[AG_FILTER[0]] == AG_FILTER[1]].drop(columns=[AG_FILTER[0]]).reset_index(drop=True)
    cf = kg.edge("contains", "catchment", "field")
    f["catchment"] = f["id"].map(cf.drop_duplicates("dst").set_index("dst")["src"])
    hc = kg.edge("contains", "huc12", "catchment")
    f["huc12"] = f["catchment"].map(hc.drop_duplicates("dst").set_index("dst")["src"])
    f["huc8"] = f["huc12"].str[6:14]
    f["huc6"] = f["huc8"].str[:6]
    py = kg.edge("previous_year", "field", "field", ["iou"])
    py = py[py["iou"] >= PREV_IOU].drop_duplicates("src").set_index("src")
    f["prev_id"] = f["id"].map(py["dst"])
    f["prev_iou"] = f["id"].map(py["iou"])
    for name, t in TASKS.items():
        f[f"label_{name}"] = t.label(f[t.column])
    roles = huc8_roles(f["huc8"].dropna(), test_huc8, val_huc8)
    f["huc8_role"] = f["huc8"].map(roles).fillna("train")
    f["split"] = assign(f, roles)
    return f
