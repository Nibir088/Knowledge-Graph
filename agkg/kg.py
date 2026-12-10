"""Read-only access to the Parquet knowledge graph (nodes/<type>.parquet, edges/<rel>.parquet)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


class KG:
    def __init__(self, graph: Path):
        self.path = Path(graph)
        if not (self.path / "nodes").exists():
            raise SystemExit(f"{self.path} is not a graph folder (no nodes/)")

    def has_node(self, t: str) -> bool:
        return (self.path / "nodes" / f"{t}.parquet").exists()

    def node_columns(self, t: str) -> list[str]:
        return pq.read_schema(self.path / "nodes" / f"{t}.parquet").names

    @lru_cache(maxsize=32)
    def _node(self, t: str, cols: tuple | None) -> pd.DataFrame:
        p = self.path / "nodes" / f"{t}.parquet"
        names = pq.read_schema(p).names
        cols = [c for c in cols if c in names] if cols else [c for c in names if c != "geometry"]
        return pq.read_table(p, columns=cols).to_pandas()

    def node(self, t: str, cols=None) -> pd.DataFrame:
        """Attributes of a node type (no geometry unless asked). Missing columns are skipped."""
        if not self.has_node(t):
            return pd.DataFrame(columns=["id"])
        return self._node(t, tuple(cols) if cols else None).copy()

    def edge(self, rel: str, src_type: str | None = None, dst_type: str | None = None, cols=None) -> pd.DataFrame:
        p = self.path / "edges" / f"{rel}.parquet"
        if not p.exists():
            return pd.DataFrame(columns=["src", "dst"])
        filt = []
        if src_type:
            filt.append(("src_type", "==", src_type))
        if dst_type:
            filt.append(("dst_type", "==", dst_type))
        names = pq.read_schema(p).names
        cols = ["src", "dst"] + [c for c in (cols or []) if c in names]
        return pq.read_table(p, columns=cols, filters=filt or None).to_pandas()
