"""Train / validation / test split of the field-years of a knowledge graph.

One rule, one parameter (--by) for the unit that is kept whole:

  huc2 ... huc12   all fields in the same HUC go to the same split (HUC of the field's catchment)
  basin            WRLU `Basin` column of the field
  subarea          WRLU `SubArea` column
  county           WRLU `County` column
  field            one physical field: field-years linked by previous_year edges are one unit,
                   so the same field is never in two splits (no information across years)
  field_year       every field-year on its own (the same field can be in train in 2021 and test in 2022)

--frac gives the share of FIELD-YEARS wanted in train / validation / test. Units are shuffled with --seed and
each unit goes to the split that is furthest below its target, so the shares come out close to --frac;
the reached shares are in the report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLUMN_UNITS = {"basin": "Basin", "subarea": "SubArea", "county": "County"}
HUC_UNITS = {f"huc{n}": n for n in (2, 4, 6, 8, 10, 12)}
UNITS = list(HUC_UNITS) + list(COLUMN_UNITS) + ["field", "field_year"]
LABELS = ["LU_Group", "IRR_Method", "CropGroup"]
SPLITS = ("train", "val", "test")


def read_edges(graph: Path, rel: str, src_type: str, dst_type: str, cols=()) -> pd.DataFrame:
    p = graph / "edges" / f"{rel}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["src", "dst", *cols])
    names = pq.read_schema(p).names
    return pq.read_table(p, columns=["src", "dst", *[c for c in cols if c in names]],
                         filters=[("src_type", "==", src_type), ("dst_type", "==", dst_type)]).to_pandas()


def read_fields(graph: Path, years=None, landuse="Agricultural") -> pd.DataFrame:
    p = graph / "nodes" / "field.parquet"
    names = pq.read_schema(p).names
    cols = [c for c in ["id", "year", "Landuse", "Acres", *COLUMN_UNITS.values(), *LABELS] if c in names]
    f = pq.read_table(p, columns=cols).to_pandas()
    if years:
        f = f[f["year"].isin(years)]
    if landuse != "all":
        f = f[f["Landuse"] == landuse]
    return f.reset_index(drop=True)


def physical_field(graph: Path, ids: pd.Series, link_iou: float) -> pd.Series:
    """Id of the oldest field-year in each previous_year chain (field-years linked across years share it)."""
    e = read_edges(graph, "previous_year", "field", "field", ["iou"])
    if link_iou > 0:
        e = e[e["iou"] >= link_iou]
    e = e[e["src"].isin(ids) & e["dst"].isin(ids)].drop_duplicates("src")
    prev = e.set_index("src")["dst"]
    root = ids.copy()
    for _ in range(20):                       # follow the chain back (5 survey years need 4 steps)
        nxt = root.map(prev).fillna(root)
        if (nxt == root).all():
            break
        root = nxt
    return root


def unit_of(graph: Path, f: pd.DataFrame, by: str, link_iou: float) -> pd.Series:
    if by == "field_year":
        return f["id"]
    if by == "field":
        return physical_field(graph, f["id"], link_iou).values
    if by in COLUMN_UNITS:
        col = COLUMN_UNITS[by]
        if col not in f:
            raise SystemExit(f"the field nodes have no '{col}' column")
        return f[col].astype("string")
    cf = read_edges(graph, "contains", "catchment", "field").drop_duplicates("dst").set_index("dst")["src"]
    hc = read_edges(graph, "contains", "huc12", "catchment").drop_duplicates("dst").set_index("dst")["src"]
    huc12 = f["id"].map(cf).map(hc).str.replace("huc12:", "", regex=False)
    return huc12.str[:HUC_UNITS[by]]


def assign(unit: pd.Series, frac, seed: int) -> pd.Series:
    """Units in random order; each goes to the split furthest below its share of field-years."""
    size = unit.value_counts()
    order = size.index.to_numpy()
    np.random.default_rng(seed).shuffle(order)
    target = np.asarray(frac, float) * size.sum()
    have = np.zeros(3)
    role = {}
    # every split with a share > 0 first gets one unit (else a few large units can leave a split empty)
    first = [k for k in np.argsort(-target) if target[k] > 0][:len(order)]
    for k, u in zip(first[::-1], order[:len(first)]):
        role[u] = SPLITS[k]
        have[k] += size[u]
    for u in order[len(first):]:
        k = int(np.argmax(target - have))
        role[u] = SPLITS[k]
        have[k] += size[u]
    return unit.map(role)


def make_split(graph, out, by, frac, seed=0, years=None, landuse="Agricultural", link_iou=0.0, log=print):
    graph, out = Path(graph), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if by not in UNITS:
        raise SystemExit(f"--by must be one of {UNITS}")
    if len(frac) != 3 or abs(sum(frac) - 1) > 1e-6 or min(frac) < 0:
        raise SystemExit("--frac needs three shares (train val test) that add up to 1")
    f = read_fields(graph, years, landuse)
    log(f"[split] {len(f):,} field-years (landuse = {landuse}, years = {sorted(f['year'].unique().tolist())})")
    f["unit"] = unit_of(graph, f, by, link_iou)
    f["split"] = "none"
    ok = f["unit"].notna() & (f["unit"].astype(str) != "")
    f.loc[ok, "split"] = assign(f.loc[ok, "unit"].astype(str), frac, seed).values
    f["field"] = physical_field(graph, f["id"], link_iou).values
    f[["id", "year", "unit", "field", "split"]].to_parquet(out / "split.parquet", index=False)
    settings = {"graph": str(graph), "by": by, "frac": list(frac), "seed": seed, "years": years,
                "landuse": landuse, "link_iou": link_iou}
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    report(graph, f, settings, out)
    log(f"[split] {out / 'split.parquet'}, {out / 'split_report.md'}")
    return f


def report(graph: Path, f: pd.DataFrame, settings: dict, out: Path):
    L = ["# Split report", "", f"settings: `{json.dumps(settings)}`", ""]
    n = len(f)
    L += ["## Size", "", "| split | units | field-years | share | physical fields | acres |", "|---|---:|---:|---:|---:|---:|"]
    for s in (*SPLITS, "none"):
        g = f[f["split"] == s]
        if len(g) or s != "none":
            acres = f"{g['Acres'].sum():,.0f}" if "Acres" in g else "-"
            L.append(f"| {s} | {g['unit'].nunique():,} | {len(g):,} | {len(g) / n:.1%} | {g['field'].nunique():,} | {acres} |")
    if (f["split"] == "none").any():
        L += ["", f"'none' = no {settings['by']} for the field-year (not placed in any split)."]
    L += ["", "## Field-years per year", "", "| year | " + " | ".join(SPLITS) + " |", "|---|" + "---:|" * 3]
    for y, g in f.groupby("year"):
        L.append(f"| {y} | " + " | ".join(f"{(g['split'] == s).sum():,}" for s in SPLITS) + " |")
    # same physical field in more than one split
    k = f[f["split"] != "none"].groupby("field")["split"].nunique()
    L += ["", "## Leakage checks", "",
          f"- physical fields found in more than one split: {(k > 1).sum():,} of {len(k):,}"]
    adj = read_edges(graph, "adjacent_to", "field", "field")
    sp = f.set_index("id")["split"]
    adj = adj[adj["src"].isin(sp.index) & adj["dst"].isin(sp.index)]
    a, b = sp.loc[adj["src"]].values, sp.loc[adj["dst"]].values
    for s in ("val", "test"):
        ids = pd.Index(np.r_[adj["src"].values[(a == s) & (b == "train")], adj["dst"].values[(b == s) & (a == "train")]])
        tot = (f["split"] == s).sum()
        L.append(f"- {s} field-years with an adjacent field (same year) in train: {ids.nunique():,} of {tot:,} "
                 f"({ids.nunique() / max(tot, 1):.1%})")
    for col in LABELS:
        if col not in f:
            continue
        t = pd.crosstab(f[col].fillna("(none)"), f["split"], normalize="columns").reindex(columns=list(SPLITS))
        c = pd.crosstab(f[col].fillna("(none)"), f["split"]).reindex(columns=list(SPLITS)).fillna(0)
        t = t.loc[c.sum(1).sort_values(ascending=False).index]
        L += ["", f"## {col} (share of field-years in each split)", "", "| value | " + " | ".join(SPLITS) + " | field-years |",
              "|---|" + "---:|" * 4]
        for v, r in t.iterrows():
            L.append(f"| {v} | " + " | ".join(f"{x:.1%}" for x in r.fillna(0)) + f" | {int(c.loc[v].sum()):,} |")
    if f["unit"].nunique() <= 200:
        L += ["", "## Units in each split", ""]
        for s in SPLITS:
            u = sorted(f.loc[f["split"] == s, "unit"].dropna().astype(str).unique())
            L.append(f"- {s} ({len(u)}): {', '.join(u)}")
    (out / "split_report.md").write_text("\n".join(L) + "\n")
