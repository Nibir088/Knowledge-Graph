"""Field-year embeddings: mean of every pixel inside the field (scripts/field_pixels.py output).

reads   <graph>/features/aef/year=<y>/*.parquet       field, x, y, epsg, A00..A63
        <graph>/features/tessera/year=<y>/*.parquet   field, x, y, epsg, T000..T127
writes  <work>/embeddings.parquet   id, aef_00..aef_63, tes_000..tes_127, n_aef, n_tes (pixels averaged)
A field with no pixel of a source gets NaN for it (the base model fills 0 and adds a missing flag).
Files are read one at a time and summed per field, so memory stays at one file.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

SOURCES = {"aef": ("A", "aef_{:02d}"), "tessera": ("T", "tes_{:03d}")}


def source_means(root: Path, prefix: str, fmt: str) -> pd.DataFrame | None:
    parts = sorted(root.glob("year=*/*.parquet"))
    if not parts:
        return None
    acc = []
    for p in parts:
        t = pq.read_table(p).to_pandas()
        if t.empty:
            continue
        cols = sorted(c for c in t.columns if c.startswith(prefix) and c[1:].isdigit())
        g = t[cols].astype("float64").groupby(t["field"].astype(str))
        s = g.sum()
        s["_n"] = g.size()
        acc.append(s)
    if not acc:
        return None
    s = pd.concat(acc).groupby(level=0).sum()  # a field can span files (blocks / tiles): add up
    n = s.pop("_n")
    m = (s.values / n.values[:, None]).astype("float32")
    out = pd.DataFrame(m, columns=[fmt.format(i) for i in range(m.shape[1])])
    out.insert(0, "id", s.index.values)
    out[f"n_{'aef' if prefix == 'A' else 'tes'}"] = n.values.astype("int64")
    return out


def build_embeddings(graph: Path, fields: pd.DataFrame) -> pd.DataFrame:
    out = fields[["id"]].copy()
    for src, (prefix, fmt) in SOURCES.items():
        m = source_means(Path(graph) / "features" / src, prefix, fmt)
        if m is None:
            print(f"[embeddings] no {src} pixels under {graph}/features/{src} (skipped)")
            continue
        out = out.merge(m, on="id", how="left")
        n = f"n_{'aef' if prefix == 'A' else 'tes'}"
        print(f"[embeddings] {src}: {out[n].notna().mean():.1%} of field-years have pixels")
    return out
