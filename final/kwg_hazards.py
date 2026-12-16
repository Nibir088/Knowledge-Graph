"""python final/kwg_hazards.py --kwg KWG_FOLDER --graph GRAPH --out FOLDER [--threads 8] [--memory 48GB]

Take Utah hazard events (drought, flood, hail, wind, winter, frost, heat, fire) out of a
KnowWhereGraph dump (Parquet files with columns subject, predicate, object) and mark every
field with the hazards of its county in its survey year and the year before.

1 Counties: nodes whose kwg hasFIPS is 49xxx (Utah county codes).
2 Places in Utah: nodes linked to a county by sfWithin / sfContains / sfOverlaps / sfEquals /
  sfCrosses, either way round. Places linked to more than --max-counties counties (the state,
  large regions) are dropped, so an event linked to the whole state is not given to every county.
3 Hazards: nodes of a hazard type (NOAA_...Event, NIFC_Wildfire, MTBS_FireObservation) placed in a
  county by, in this order:
    spatial  a spatial link to a county or a Utah place
    via      a link to a node (for example a fire's point of origin) that has such a spatial link
    fips     the hazard's own hasFIPS 49xxx
4 Details: links out of each hazard are followed for --hops steps (dates, impact observations,
  their results), and all those triples are kept.
5 Table: one row per hazard and county: type, group, start, end, crop damage, property damage,
  acres burnt.
6 Fields: for each field (County, year): per hazard group the number of events and, for drought,
  the days in drought; crop and property damage; fire acres; for the field's year (_y0) and the
  year before (_y1).

Outputs in FOLDER:
  utah_hazard_triples.parquet  every triple kept in step 4 (root = the hazard)
  utah_hazards.csv             step 5
  county_year_hazards.csv      the per-county, per-year numbers used for the fields
  field_hazards.parquet        step 6: id, year, County, fips and the hazard columns
  kwg_hazards.md               counts, coverage by year and one example of each hazard type
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

KWG = "http://stko-kwg.geog.ucsb.edu/lod/ontology/"
SOSA = "http://www.w3.org/ns/sosa/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SAME_AS = "http://www.w3.org/2002/07/owl#sameAs"
GEO = "http://www.opengis.net/ont/geosparql#"
HAS_FIPS = KWG + "hasFIPS"
SPATIAL = [KWG + p for p in ("sfWithin", "sfContains", "sfOverlaps", "sfEquals", "sfCrosses")]
# links that are kept but not followed further
NO_EXPAND = SPATIAL + [
    RDF_TYPE, SAME_AS, KWG + "sfTouches", KWG + "isPartOfEpisode",
    GEO + "hasGeometry", GEO + "hasDefaultGeometry", GEO + "hasDefaultGeoemtry",
    SOSA + "observedProperty", SOSA + "usedProcedure", SOSA + "hasFeatureOfInterest",
    "http://qudt.org/schema/qudt/hasUnit",
]
HAZARD_TYPE = r"(NOAA_[A-Za-z]+Event|NIFC_Wildfire|MTBS_FireObservation)$"

UT_COUNTIES = {
    "Beaver": "49001", "Box Elder": "49003", "Cache": "49005", "Carbon": "49007", "Daggett": "49009",
    "Davis": "49011", "Duchesne": "49013", "Emery": "49015", "Garfield": "49017", "Grand": "49019",
    "Iron": "49021", "Juab": "49023", "Kane": "49025", "Millard": "49027", "Morgan": "49029",
    "Piute": "49031", "Rich": "49033", "Salt Lake": "49035", "San Juan": "49037", "Sanpete": "49039",
    "Sevier": "49041", "Summit": "49043", "Tooele": "49045", "Uintah": "49047", "Utah": "49049",
    "Wasatch": "49051", "Washington": "49053", "Wayne": "49055", "Weber": "49057",
}

# hazard group from the type name, first match wins
GROUPS = [
    ("drought", r"Drought"),
    ("frost", r"Frost|Freeze|ColdWindChill|ExtremeCold"),
    ("heat", r"Heat"),
    ("flood", r"Flood"),
    ("hail", r"Hail"),
    ("wind", r"Wind|Tornado|DustStorm|DustDevil|Funnel"),
    ("winter", r"Winter|Snow|Blizzard|Ice|Sleet|Avalanche"),
    ("fire", r"NIFC_Wildfire|WildfireEvent"),
    ("burn_area", r"MTBS"),
]
GROUP_NAMES = [g for g, _ in GROUPS] + ["other"]


def short(iri: str) -> str:
    return re.split(r"[/#]", iri.rstrip("/"))[-1]


def group_of(type_name: str) -> str:
    for g, pat in GROUPS:
        if re.search(pat, type_name):
            return g
    return "other"


def literal(o) -> str | None:
    if not isinstance(o, str) or not o.startswith('"'):
        return None
    return o[1:o.rfind('"')] if o.rfind('"') > 0 else o[1:]


_NUM = re.compile(r"(-?\d+(?:\.\d+)?)\s*([KkMmBb])?\b")


def number(o) -> float:
    v = literal(o) if isinstance(o, str) and o.startswith('"') else o
    if v is None:
        return np.nan
    m = _NUM.search(str(v).replace(",", "").replace("$", ""))
    if not m:
        return np.nan
    x = float(m.group(1))
    return x * {"k": 1e3, "m": 1e6, "b": 1e9}.get((m.group(2) or "").lower(), 1.0)


_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def date_of(o):
    v = literal(o)
    if v is None:
        return pd.NaT
    m = _DATE.search(v)
    return pd.to_datetime(m.group(1), errors="coerce") if m else pd.NaT


def q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def in_list(items) -> str:
    return "(" + ", ".join(q(x) for x in items) + ")"


class Dump:
    def __init__(self, folder: Path, work: Path, threads: int, memory: str):
        work.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(work / "kwg_work.duckdb"))
        self.con.execute(f"SET threads={threads}")
        self.con.execute(f"SET memory_limit={q(memory)}")
        self.con.execute(f"SET temp_directory={q(str(work / 'duckdb_tmp'))}")
        self.con.execute("SET preserve_insertion_order=false")
        files = sorted(str(p) for p in Path(folder).glob("*.parquet"))
        if not files:
            raise SystemExit(f"no .parquet files in {folder}")
        self.con.execute(f"CREATE OR REPLACE VIEW t AS SELECT subject AS s, predicate AS p, object AS o "
                         f"FROM read_parquet([{', '.join(q(f) for f in files)}])")

    def sql(self, s: str):
        return self.con.execute(s)

    def df(self, s: str) -> pd.DataFrame:
        return self.con.execute(s).df()


def log(msg: str, t0: float):
    print(f"{msg}  ({time.time() - t0:.0f} s)", flush=True)


def find_hazards(d: Dump, max_counties: int, t0: float):
    sp = in_list(SPATIAL)
    # 1 counties
    d.sql(f"""CREATE OR REPLACE TABLE fips AS
              SELECT s AS node, regexp_extract(o, '(\\d+)', 1) AS code FROM t WHERE p = {q(HAS_FIPS)}""")
    d.sql("""CREATE OR REPLACE TABLE ut_fips AS SELECT node, code FROM fips
             WHERE length(code) = 5 AND code LIKE '49%'""")
    d.sql(f"""CREATE OR REPLACE TABLE haz AS SELECT DISTINCT s AS hazard, o AS type FROM t
              WHERE p = {q(RDF_TYPE)} AND regexp_matches(o, {q(HAZARD_TYPE)})""")
    d.sql("""CREATE OR REPLACE TABLE county AS SELECT node, code FROM ut_fips
             WHERE node NOT IN (SELECT hazard FROM haz)""")
    n_c = d.df("SELECT count(DISTINCT code) n, count(*) m FROM county").iloc[0]
    log(f"1 Utah county nodes: {n_c.m} nodes, {n_c.n} county codes; hazards in the dump: "
        f"{d.df('SELECT count(*) n FROM haz').n[0]}", t0)

    # 2 places linked to a county
    d.sql(f"""CREATE OR REPLACE TABLE place AS
              WITH l AS (
                SELECT t.o AS node, c.code FROM t JOIN county c ON t.s = c.node WHERE t.p IN {sp}
                UNION SELECT t.s AS node, c.code FROM t JOIN county c ON t.o = c.node WHERE t.p IN {sp})
              SELECT node, code FROM l WHERE node IN (
                SELECT node FROM l GROUP BY node HAVING count(DISTINCT code) <= {max_counties})
                AND node NOT IN (SELECT node FROM fips WHERE length(code) < 5)
              UNION SELECT node, code FROM county""")
    log(f"2 Utah places (incl. counties): {d.df('SELECT count(DISTINCT node) n FROM place').n[0]}", t0)

    # 3 hazards placed in a county
    d.sql(f"""CREATE OR REPLACE TABLE hz_spatial AS
              SELECT DISTINCT h.hazard, pl.code, 'spatial' AS how FROM (
                SELECT s AS a, o AS b FROM t WHERE p IN {sp}
                  AND s IN (SELECT hazard FROM haz) AND o IN (SELECT node FROM place)
                UNION ALL
                SELECT o AS a, s AS b FROM t WHERE p IN {sp}
                  AND o IN (SELECT hazard FROM haz) AND s IN (SELECT node FROM place)) x
              JOIN haz h ON x.a = h.hazard JOIN place pl ON x.b = pl.node""")
    # one step out: hazard -> node (point of origin, geometry owner ...) -> spatial link to a place
    d.sql(f"""CREATE OR REPLACE TABLE hz_out AS
              SELECT s AS hazard, p AS via, o AS node FROM t
              WHERE s IN (SELECT hazard FROM haz) AND s NOT IN (SELECT hazard FROM hz_spatial)
                AND o LIKE 'http%' AND p NOT IN {in_list(NO_EXPAND)}""")
    d.sql(f"""CREATE OR REPLACE TABLE hz_via AS
              SELECT DISTINCT o.hazard, pl.code, 'via ' || regexp_extract(o.via, '([^/#]+)$', 1) AS how
              FROM (SELECT s AS a, o AS b FROM t WHERE p IN {sp}
                      AND s IN (SELECT node FROM hz_out) AND o IN (SELECT node FROM place)
                    UNION ALL
                    SELECT o AS a, s AS b FROM t WHERE p IN {sp}
                      AND o IN (SELECT node FROM hz_out) AND s IN (SELECT node FROM place)) x
              JOIN hz_out o ON x.a = o.node JOIN place pl ON x.b = pl.node""")
    d.sql("""CREATE OR REPLACE TABLE hz_fips AS
             SELECT DISTINCT f.node AS hazard, f.code, 'fips' AS how FROM ut_fips f
             WHERE f.node IN (SELECT hazard FROM haz)
               AND f.node NOT IN (SELECT hazard FROM hz_spatial)
               AND f.node NOT IN (SELECT hazard FROM hz_via)""")
    d.sql("""CREATE OR REPLACE TABLE ut_haz AS
             SELECT x.hazard, x.code, x.how, h.type FROM (
               SELECT * FROM hz_spatial UNION ALL SELECT * FROM hz_via UNION ALL SELECT * FROM hz_fips) x
             JOIN haz h USING (hazard)""")
    log(f"3 Utah hazards: {d.df('SELECT count(DISTINCT hazard) n FROM ut_haz').n[0]}", t0)


def follow(d: Dump, hops: int, t0: float):
    d.sql("CREATE OR REPLACE TABLE front AS SELECT DISTINCT hazard AS root, hazard AS node FROM ut_haz")
    d.sql("CREATE OR REPLACE TABLE seen AS SELECT root, node FROM front")
    d.sql("CREATE OR REPLACE TABLE tree (root VARCHAR, s VARCHAR, p VARCHAR, o VARCHAR, hop INTEGER)")
    for h in range(hops):
        n = d.df("SELECT count(*) n FROM front").n[0]
        if n == 0:
            break
        d.sql("""CREATE OR REPLACE TABLE step_raw AS SELECT s, p, o FROM t
                 WHERE s IN (SELECT DISTINCT node FROM front)""")
        d.sql(f"""INSERT INTO tree SELECT f.root, r.s, r.p, r.o, {h} FROM step_raw r
                  JOIN front f ON r.s = f.node""")
        d.sql(f"""CREATE OR REPLACE TABLE front AS
                  SELECT DISTINCT f.root, r.o AS node FROM step_raw r JOIN front f ON r.s = f.node
                  WHERE r.p NOT IN {in_list(NO_EXPAND)} AND r.o LIKE 'http%'
                    AND NOT EXISTS (SELECT 1 FROM seen WHERE seen.root = f.root AND seen.node = r.o)""")
        d.sql("INSERT INTO seen SELECT root, node FROM front")
        log(f"4 hop {h + 1}: {d.df('SELECT count(*) n FROM tree').n[0]} triples kept", t0)


def hazard_table(tree: pd.DataFrame, ut_haz: pd.DataFrame) -> pd.DataFrame:
    # dates: date literals on time-like links anywhere under the hazard
    tl = tree[tree.p.str.contains(r"inXSDDate|Date|Time|startFix|endFix", regex=True)
              & ~tree.p.str.contains(r"program|declaration|report|updated|Created|Edited", case=False, regex=True)]
    tl = tl.assign(date=tl.o.map(date_of)).dropna(subset=["date"])
    se = tl.groupby("root").date.agg(["min", "max"])
    years = tree[tree.p.str.endswith("inXSDgYear")].assign(y=lambda x: x.o.map(number)).groupby("root").y.min()

    # observations: observedProperty -> value from hasSimpleResult, or hasResult -> numericValue
    obs = tree[tree.p == SOSA + "observedProperty"][["root", "s", "o"]].rename(columns={"s": "obs", "o": "prop"})
    simple = tree[tree.p == SOSA + "hasSimpleResult"][["root", "s", "o"]].rename(columns={"s": "obs", "o": "v1"})
    res = tree[tree.p == SOSA + "hasResult"][["root", "s", "o"]].rename(columns={"s": "obs", "o": "r"})
    numv = tree[tree.p.str.endswith("numericValue")][["root", "s", "o"]].rename(columns={"s": "r", "o": "v2"})
    ov = obs.merge(simple, on=["root", "obs"], how="left").merge(res, on=["root", "obs"], how="left")
    ov = ov.merge(numv, on=["root", "r"], how="left")
    ov["value"] = ov.v1.map(number).fillna(ov.v2.map(number))
    ov["prop"] = ov.prop.map(short).str.split(".").str[-1]
    props = ov.groupby(["root", "prop"]).value.sum(min_count=1).unstack()

    h = ut_haz.copy()
    h["type_name"] = h.type.map(short)
    h["group"] = h.type_name.map(group_of)
    h["start"] = h.hazard.map(se["min"]) if len(se) else pd.NaT
    h["end"] = h.hazard.map(se["max"]) if len(se) else pd.NaT
    h["year_only"] = h.hazard.map(years) if len(years) else np.nan
    for col, pat in (("crop_damage", r"damageCrops"), ("property_damage", r"damageProperty"),
                     ("acres_burnt", r"[Aa]cres")):
        cols = [c for c in props.columns if re.search(pat, c)]
        h[col] = h.hazard.map(props[cols].sum(axis=1, min_count=1)) if cols else np.nan
    h["fips"] = h.code
    return h[["hazard", "type_name", "group", "fips", "how", "start", "end", "year_only",
              "crop_damage", "property_damage", "acres_burnt"]]


def county_year(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in h.itertuples(index=False):
        if pd.notna(r.start):
            end = r.end if pd.notna(r.end) else r.start
            y0, y1 = r.start.year, min(end.year, r.start.year + 3)
            for y in range(y0, y1 + 1):
                a = max(r.start, pd.Timestamp(y, 1, 1))
                b = min(end, pd.Timestamp(y, 12, 31))
                days = (b - a).days + 1
                first = y == y0  # money and acres counted once, in the start year
                rows.append((r.fips, y, r.group, 1, days, r.crop_damage if first else 0,
                             r.property_damage if first else 0, r.acres_burnt if first else 0))
        elif pd.notna(r.year_only):
            rows.append((r.fips, int(r.year_only), r.group, 1, np.nan, r.crop_damage,
                         r.property_damage, r.acres_burnt))
    e = pd.DataFrame(rows, columns=["fips", "year", "group", "n", "days", "crop", "prop", "acres"])
    if e.empty:
        return pd.DataFrame(columns=["fips", "year"])
    n = e.pivot_table(index=["fips", "year"], columns="group", values="n", aggfunc="sum", fill_value=0)
    n = n.reindex(columns=GROUP_NAMES, fill_value=0).add_prefix("n_")
    dd = e[e.group == "drought"].groupby(["fips", "year"]).days.sum().rename("drought_days")
    m = e.groupby(["fips", "year"])[["crop", "prop"]].sum(min_count=1).rename(
        columns={"crop": "crop_damage", "prop": "property_damage"})
    fa = e[e.group.isin(["fire", "burn_area"])].groupby(["fips", "year"]).acres.sum(min_count=1).rename("fire_acres")
    return pd.concat([n, dd, m, fa], axis=1).fillna(0).reset_index()


def field_table(graph: Path, cy: pd.DataFrame) -> pd.DataFrame:
    f = pd.read_parquet(graph / "nodes" / "field.parquet", columns=["id", "year", "County"])
    f["fips"] = f.County.astype(str).str.strip().str.title().map(
        {k.title(): v for k, v in UT_COUNTIES.items()})
    out = f.copy()
    vals = [c for c in cy.columns if c not in ("fips", "year")]
    for lag, suf in ((0, "_y0"), (1, "_y1")):
        x = cy.copy()
        x["year"] = x.year + lag
        x = x.rename(columns={c: c + suf for c in vals})
        out = out.merge(x, on=["fips", "year"], how="left")
    cols = [c for c in out.columns if c.endswith(("_y0", "_y1"))]
    out[cols] = out[cols].fillna(0)
    return out


def report(out: Path, h: pd.DataFrame, cy: pd.DataFrame, fields: pd.DataFrame, tree: pd.DataFrame,
           us_counts: pd.DataFrame):
    L = ["# Utah hazards from KnowWhereGraph", ""]
    L += ["## Hazards in the whole dump, by type", "", "| type | in dump | in Utah |", "|---|---:|---:|"]
    ut = h.drop_duplicates("hazard").type_name.value_counts()
    for r in us_counts.itertuples(index=False):
        L.append(f"| {short(r.type)} | {r.n:,} | {int(ut.get(short(r.type), 0)):,} |")
    L += ["", "## How Utah hazards were placed in a county", "", "| how | hazards |", "|---|---:|"]
    for k, v in h.drop_duplicates("hazard").how.value_counts().items():
        L.append(f"| {k} | {v:,} |")
    L += ["", f"Hazards with a start date: {h.drop_duplicates('hazard').start.notna().mean():.0%}; "
              f"with crop damage: {(h.drop_duplicates('hazard').crop_damage.fillna(0) > 0).mean():.0%}", ""]
    hh = h.drop_duplicates("hazard").assign(year=lambda x: x.start.dt.year.fillna(x.year_only))
    if hh.year.notna().any():
        t = hh.pivot_table(index="year", columns="group", values="hazard", aggfunc="count", fill_value=0)
        L += ["## Utah hazards by year (distinct events)", "", "| year | " + " | ".join(t.columns) + " |",
              "|---|" + "---:|" * len(t.columns)]
        for y, r in t.iterrows():
            L.append(f"| {int(y)} | " + " | ".join(str(int(v)) for v in r) + " |")
        L.append("")
    fy = fields.groupby("year").agg(fields=("id", "size"), county=("fips", lambda s: s.notna().mean()))
    hz_cols = [c for c in fields.columns if c.startswith("n_") and c.endswith("_y0")]
    fy["with_hazard_y0"] = fields.assign(a=fields[hz_cols].sum(axis=1) > 0).groupby("year").a.mean()
    L += ["## Fields", "", "| year | fields | county matched | any hazard that year |", "|---|---:|---:|---:|"]
    for y, r in fy.iterrows():
        L.append(f"| {y} | {int(r.fields):,} | {r.county:.0%} | {r.with_hazard_y0:.0%} |")
    unmatched = sorted(fields.loc[fields.fips.isna(), "County"].astype(str).unique())[:20]
    if unmatched:
        L.append(f"\nCounty names not matched: {', '.join(unmatched)}")
    L += ["", "## One example of each hazard type (triples kept under it)", ""]
    for tn, g in h.drop_duplicates("hazard").groupby("type_name"):
        root = g.hazard.iloc[0]
        L += [f"### {tn}", "", "```"]
        for r in tree[tree.root == root].head(30).itertuples(index=False):
            L.append(f"{short(r.s)}  {short(r.p)}  {r.o if not r.o.startswith('http') else short(r.o)}")
        L += ["```", ""]
    (out / "kwg_hazards.md").write_text("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kwg", required=True, type=Path, help="folder with the dump's .parquet files")
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory", default="48GB")
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--max-counties", type=int, default=3)
    a = ap.parse_args(argv)
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    d = Dump(a.kwg, a.out, a.threads, a.memory)
    find_hazards(d, a.max_counties, t0)
    follow(d, a.hops, t0)
    tree = d.df("SELECT * FROM tree")
    tree.to_parquet(a.out / "utah_hazard_triples.parquet", index=False)
    ut_haz = d.df("SELECT * FROM ut_haz")
    us_counts = d.df("SELECT type, count(*) n FROM haz GROUP BY type ORDER BY n DESC")
    h = hazard_table(tree, ut_haz)
    h.to_csv(a.out / "utah_hazards.csv", index=False)
    cy = county_year(h)
    cy.to_csv(a.out / "county_year_hazards.csv", index=False)
    fields = field_table(a.graph, cy)
    fields.to_parquet(a.out / "field_hazards.parquet", index=False)
    report(a.out, h, cy, fields, tree, us_counts)
    log(f"done: {h.hazard.nunique()} Utah hazards, {len(cy)} county-years, {len(fields)} fields -> {a.out}", t0)


if __name__ == "__main__":
    main()
