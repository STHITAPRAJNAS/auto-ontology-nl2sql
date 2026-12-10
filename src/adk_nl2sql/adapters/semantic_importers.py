"""Import semantic-layer files from free tools into the ontology, with no runtime dependency on them:

- Wren AI MDL (JSON; Apache-2.0): model/column descriptions, relationships, metric measures.
- dbt MetricFlow semantic models + metrics (YAML; Apache-2.0 since 0.209): entity joins,
  descriptions, simple/ratio metrics.
- Snowflake Cortex Analyst semantic model (YAML): tables, relationships, table metrics,
  verified queries.
- Databricks Genie space export (`serialized_space` JSON): tables, text instructions, example SQL.
- LookML (via `lkml`): views, dimensions, measures, explore joins.

Curated question/SQL pairs and instructions are returned, not stored: the operation lints and runs
them as the steward first.

Only tables that already exist in the harvested catalog are touched; anything else is reported
in `skipped` rather than invented, so a stale file cannot plant tables the warehouse lacks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import lkml
import sqlglot
import sqlglot.expressions as exp
import yaml

from ..models import CanonicalMetric, JoinCardinality, JoinEdge, OntologyCertStatus
from ..ontology.ast_linter import canonical_sql
from ..ontology.graph import EnterpriseOntologyGraph

_WREN_JOIN = {"ONE_TO_ONE": "1:1", "ONE_TO_MANY": "1:N", "MANY_TO_ONE": "N:1", "MANY_TO_MANY": "M:N"}
_MF_AGG = {"sum": "SUM({})", "count": "COUNT({})", "count_distinct": "COUNT(DISTINCT {})",
           "average": "AVG({})", "avg": "AVG({})", "min": "MIN({})", "max": "MAX({})",
           "sum_boolean": "SUM(CASE WHEN {} THEN 1 ELSE 0 END)"}


class _Importer:
    def __init__(self, onto: EnterpriseOntologyGraph, status: str,
                 can_access: Callable[[str], bool] | None, dialect: str | None = None) -> None:
        self.onto = onto
        self.dialect = dialect  # the file's SQL dialect; metrics are stored as `canonical_sql`
        self.can_access = can_access or (lambda _fqn: True)
        self.status = OntologyCertStatus(status)
        self.counts = {"tables": 0, "joins": 0, "metrics": 0}
        self.skipped: list[str] = []
        self.metric_ids: list[str] = []
        self.curated: list[tuple[str, str, str]] = []  # (name, question, sql)
        self.instructions: list[str] = []

    def asset(self, name: str, loose: bool = False):
        # `loose` also matches a fully qualified file name against a shorter catalog fqn.
        key = name.strip().strip("`\"").lower()
        hits = [a for fqn, a in self.onto.assets.items()
                if (fqn.lower() == key or fqn.lower().endswith("." + key)
                    or (loose and key.endswith("." + fqn.lower()))) and self.can_access(fqn)]
        if len(hits) != 1:
            # Hidden tables read as "not in catalog" so the skip list does not reveal them.
            self.skipped.append(f"table '{name}': {'ambiguous' if hits else 'not in catalog'}")
            return None
        return hits[0]

    def column(self, asset, name: str) -> str | None:
        return next((c for c in asset.columns if c.lower() == name.strip().strip("`\"").lower()), None)

    def describe(self, asset, description: str, col_docs: dict[str, str]) -> None:
        if description:
            asset.description = description
        for name, doc in col_docs.items():
            col = self.column(asset, name)
            if col and doc:
                asset.columns[col].comment = doc
        self.onto.upsert_asset(asset)
        self.counts["tables"] += 1

    def join(self, la, lc: str, ra, rc: str, card: str) -> None:
        lcol, rcol = self.column(la, lc), self.column(ra, rc)
        if not (lcol and rcol):
            self.skipped.append(f"join {la.asset_fqn}.{lc} = {ra.asset_fqn}.{rc}: column not found")
            return
        self.onto.upsert_join_edge(JoinEdge(
            left_asset=la.asset_fqn, left_col=lcol, right_asset=ra.asset_fqn, right_col=rcol,
            cardinality=JoinCardinality(card), confidence=0.97, provenance="declared_fk",
            cert_status=self.status,
        ))
        self.counts["joins"] += 1

    def metric(self, metric_id: str, name: str, sql: str, asset, description: str = "",
               filters: list[str] | None = None, grain: list[str] | None = None) -> None:
        try:
            sql = canonical_sql(sql, self.dialect)
            filters = [canonical_sql(f, self.dialect) for f in filters or []]
        except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, sqlglot.errors.UnsupportedError):
            self.skipped.append(f"metric '{metric_id}': unparseable expression {sql!r}")
            return
        metric_id = metric_id.strip().lower().replace(" ", "_")  # same id rule as operations.py
        old = self.onto.get_metric(metric_id)
        if old and not all(self.can_access(t) for t in old.source_assets):
            # Same wording as a hidden table: the steward may not overwrite or learn of it.
            self.skipped.append(f"{metric_id}: not in catalog")
            return
        self.onto.upsert_metric(CanonicalMetric(
            metric_id=metric_id, display_name=name, canonical_sql_expr=sql,
            description=description, source_assets=[asset.asset_fqn],
            required_filters=filters, sql_dialect=self.dialect, default_grain=grain or [],
            cert_status=self.status,
        ))
        self.counts["metrics"] += 1
        self.metric_ids.append(metric_id)

    def result(self) -> dict[str, Any]:
        return {**self.counts, "skipped": self.skipped, "metric_ids": self.metric_ids,
                "curated": self.curated, "instructions": self.instructions}


def import_wren_mdl(onto: EnterpriseOntologyGraph, mdl: dict[str, Any] | str,
                    status: str = "verified",
                    can_access: Callable[[str], bool] | None = None, *,
                    dialect: str | None = None) -> dict[str, Any]:
    doc = json.loads(mdl) if isinstance(mdl, str) else mdl
    if not isinstance(doc, dict):
        raise ValueError("top level must be a mapping")
    imp = _Importer(onto, status, can_access, dialect)
    by_model = {}
    for m in doc.get("models") or []:
        ref = m.get("tableReference") or {}
        a = imp.asset(ref.get("table") or m["name"])
        if a is None:
            continue
        by_model[m["name"]] = a
        imp.describe(a, (m.get("properties") or {}).get("description", ""),
                     {c["name"]: (c.get("properties") or {}).get("description", "")
                      for c in m.get("columns") or [] if not c.get("isCalculated")})
    for r in doc.get("relationships") or []:
        try:
            cond = sqlglot.parse_one(r["condition"])
        except sqlglot.errors.ParseError:
            cond = None
        cols = list(cond.find_all(exp.Column)) if isinstance(cond, exp.EQ) else []
        if len(cols) != 2 or not all(c.table in by_model for c in cols):
            imp.skipped.append(f"relationship '{r.get('name')}': condition not a model column equality")
            continue
        left, right = cols  # joinType is written from the first model's side, as is our cardinality
        imp.join(by_model[left.table], left.name, by_model[right.table], right.name,
                 _WREN_JOIN.get(str(r.get("joinType", "")).upper(), "N:1"))
    for m in doc.get("metrics") or []:
        a = by_model.get(m.get("baseObject", ""))
        if a is None:
            imp.skipped.append(f"metric '{m.get('name')}': base object not imported")
            continue
        grain = [d["name"] for d in m.get("dimension") or []]
        for ms in m.get("measure") or []:
            imp.metric(f"{m['name']}.{ms['name']}", ms["name"], ms["expression"], a,
                       (m.get("properties") or {}).get("description", ""), grain=grain)
    return imp.result()


def import_metricflow(onto: EnterpriseOntologyGraph, yaml_text: str,
                      status: str = "verified",
                      can_access: Callable[[str], bool] | None = None, *,
                      dialect: str | None = None) -> dict[str, Any]:
    docs = [d for d in yaml.safe_load_all(yaml_text) if isinstance(d, dict)]
    sms = [sm for d in docs for sm in d.get("semantic_models") or []]
    metrics = [m for d in docs for m in d.get("metrics") or []]
    imp = _Importer(onto, status, can_access, dialect)
    models: dict[str, dict[str, Any]] = {}  # semantic model name -> {asset, measures, dims, entities}
    measures: dict[str, tuple[Any, str, dict[str, str]]] = {}  # measure -> (asset, sql, dims)
    for sm in sms:
        ref = re.search(r"ref\(\s*['\"]([^'\"]+)['\"]\s*\)", str(sm.get("model", "")))
        a = imp.asset(ref.group(1) if ref else sm["name"])
        if a is None:
            continue
        dims = {d["name"]: str(d.get("expr") or d["name"]) for d in sm.get("dimensions") or []}
        ents = {e["name"]: (e.get("type"), str(e.get("expr") or e["name"])) for e in sm.get("entities") or []}
        models[sm["name"]] = {"asset": a, "entities": ents}
        imp.describe(a, sm.get("description", ""),
                     {d["name"]: d.get("description", "") for d in sm.get("dimensions") or []})
        for ms in sm.get("measures") or []:
            tmpl = _MF_AGG.get(str(ms.get("agg", "")).lower())
            if tmpl is None:
                imp.skipped.append(f"measure '{ms['name']}': agg '{ms.get('agg')}' not supported")
                continue
            measures[ms["name"]] = (a, tmpl.format(ms.get("expr") or ms["name"]), dims)
            if ms.get("create_metric"):
                imp.metric(ms["name"], ms.get("label") or ms["name"], measures[ms["name"]][1], a,
                           ms.get("description", ""))
    # Foreign entity in one model + primary/unique entity of the same name in another = a join.
    for name_a, ma in models.items():
        for ent, (etype, expr_a) in ma["entities"].items():
            if etype != "foreign":
                continue
            for name_b, mb in models.items():
                tb = mb["entities"].get(ent)
                if name_b != name_a and tb and tb[0] in ("primary", "unique", "natural"):
                    imp.join(ma["asset"], expr_a, mb["asset"], tb[1], "N:1")

    def measure_ref(tp: Any) -> tuple[str, str]:
        return (tp, "") if isinstance(tp, str) else (tp.get("name", ""), str(tp.get("filter") or ""))

    def resolve_filter(flt: str, dims: dict[str, str], metric_name: str) -> list[str] | None:
        if not flt:
            return []
        # `{{ Dimension('entity__dim') }}` -> the dimension's column expression.
        out = re.sub(r"\{\{\s*Dimension\(\s*['\"](?:\w+__)?(\w+)['\"]\s*\)\s*\}\}",
                     lambda m: dims.get(m.group(1), m.group(0)), flt)
        if "{{" in out:
            imp.skipped.append(f"metric '{metric_name}': filter {flt!r} uses unsupported Jinja")
            return None
        return [out]

    for m in metrics:
        mtype, tp, name = m.get("type"), m.get("type_params") or {}, m["name"]
        if mtype == "simple":
            mname, mflt = measure_ref(tp.get("measure"))
            if mname not in measures:
                imp.skipped.append(f"metric '{name}': measure '{mname}' not imported")
                continue
            a, sql, dims = measures[mname]
            filters = resolve_filter(mflt or str(m.get("filter") or ""), dims, name)
            if filters is not None:
                imp.metric(name, m.get("label") or name, sql, a, m.get("description", ""), filters)
        elif mtype == "ratio":
            num, den = (measures.get(measure_ref(tp.get(k))[0]) for k in ("numerator", "denominator"))
            if not (num and den) or num[0] is not den[0]:
                imp.skipped.append(f"metric '{name}': ratio needs measures from one imported table")
                continue
            imp.metric(name, m.get("label") or name, f"({num[1]}) / NULLIF({den[1]}, 0)", num[0],
                       m.get("description", ""))
        else:
            imp.skipped.append(f"metric '{name}': type '{mtype}' not supported yet")
    return imp.result()


_CARD = {"many_to_one": "N:1", "one_to_many": "1:N", "one_to_one": "1:1", "many_to_many": "M:N"}
_LOOKML_AGG = ("sum", "average", "min", "max", "count_distinct")


def _bare_column(expr: str) -> str | None:
    """The column name when `expr` is one unqualified column, else None."""
    try:
        node = sqlglot.parse_one(expr, read="snowflake")
    except sqlglot.errors.ParseError:
        return None
    return node.name if isinstance(node, exp.Column) and not node.table else None


def _sub_logical_columns(tree: exp.Expression, cols: dict[str, str]) -> exp.Expression:
    """Replace Cortex logical column names with their physical `expr`."""
    # shortcut: also rewrites a SELECT alias named like a logical column; a bad rewrite fails lint or
    # execution and is skipped, never stored. Resolve per table scope if that shows up.
    def fix(node: exp.Expression) -> exp.Expression:
        if not isinstance(node, exp.Column) or node.name.lower() not in cols:
            return node
        bare = _bare_column(cols[node.name.lower()])
        if bare is not None:
            node.set("this", exp.to_identifier(bare))  # keep the table qualifier
            return node
        return sqlglot.parse_one(cols[node.name.lower()], read="snowflake")
    return tree.transform(fix)


# `dialect` here is the WRITE dialect of the curated verified queries; in the other importers it
# is the file's READ dialect.
def import_cortex_yaml(onto: EnterpriseOntologyGraph, yaml_text: str, status: str = "verified",
                       can_access: Callable[[str], bool] | None = None, *,
                       dialect: str = "duckdb") -> dict[str, Any]:
    """Snowflake Cortex Analyst semantic model / semantic view YAML.

    Fields: docs.snowflake.com/en/user-guide/views-semantic/semantic-view-yaml-spec and
    .../snowflake-cortex/cortex-analyst/verified-query-repository (logical tables as `__name`).
    """
    doc = yaml.safe_load(yaml_text) or {}
    if not isinstance(doc, dict):
        raise ValueError("top level must be a mapping")
    imp = _Importer(onto, status, can_access)
    tables: dict[str, Any] = {}  # logical name (lower) -> asset
    col_maps: dict[str, dict[str, str]] = {}  # logical name -> {logical column -> expr}
    for t in doc.get("tables") or []:
        base = t.get("base_table") or {}
        parts = [str(base[k]) for k in ("database", "schema", "table") if base.get(k)]
        if not parts:
            imp.skipped.append(f"table '{t.get('name')}': no base_table")
            continue
        a = imp.asset(".".join(parts), loose=True)
        if a is None:
            continue
        lname = str(t["name"]).lower()
        fields = [f for k in ("dimensions", "time_dimensions", "facts") for f in t.get(k) or []]
        cols = {str(f["name"]).lower(): str(f.get("expr") or f["name"]) for f in fields}
        tables[lname], col_maps[lname] = a, cols
        imp.describe(a, t.get("description", ""),
                     {bare: f.get("description", "") for f in fields
                      if (bare := _bare_column(str(f.get("expr") or f["name"])))})
        for m in t.get("metrics") or []:
            try:
                expr = _sub_logical_columns(sqlglot.parse_one(str(m["expr"]), read="snowflake"), cols)
            except sqlglot.errors.ParseError:
                imp.skipped.append(f"metric '{m.get('name')}': unparseable expression {m.get('expr')!r}")
                continue
            imp.metric(m["name"], m["name"], expr.sql(), a, m.get("description", ""))
    for m in doc.get("metrics") or []:
        imp.skipped.append(f"metric '{m.get('name')}': derived metric not supported")
    for r in doc.get("relationships") or []:
        left, right = (str(r.get(k, "")).lower() for k in ("left_table", "right_table"))
        rcols = r.get("relationship_columns") or []
        if left not in tables or right not in tables:
            imp.skipped.append(f"relationship '{r.get('name')}': table not imported")
            continue
        if len(rcols) != 1 or rcols[0].get("type"):
            imp.skipped.append(f"relationship '{r.get('name')}': only single-column equality joins")
            continue
        lc, rc = (str(rcols[0][k]) for k in ("left_column", "right_column"))
        # relationship_type is legacy (newer specs infer it); default to many-to-one.
        imp.join(tables[left], _bare_column(col_maps[left].get(lc.lower(), lc)) or lc,
                 tables[right], _bare_column(col_maps[right].get(rc.lower(), rc)) or rc,
                 _CARD.get(str(r.get("relationship_type", "")).lower(), "N:1"))
    all_cols = {k: v for lname in reversed(list(col_maps)) for k, v in col_maps[lname].items()}
    for q in doc.get("verified_queries") or []:
        name = str(q.get("name") or q.get("question"))
        try:
            tree = sqlglot.parse_one(str(q["sql"]), read="snowflake")
        except (sqlglot.errors.ParseError, KeyError):
            imp.skipped.append(f"verified query '{name}': unparseable SQL")
            continue
        missing = [t.name for t in tree.find_all(exp.Table)
                   if t.name.startswith("__") and t.name[2:].lower() not in tables]
        if missing:
            imp.skipped.append(f"verified query '{name}': table '{missing[0][2:]}' not in catalog")
            continue

        def physical(node: exp.Expression) -> exp.Expression:
            if isinstance(node, exp.Table) and node.name.startswith("__"):
                new = exp.to_table(tables[node.name[2:].lower()].asset_fqn)
                return new.as_(node.alias or node.name)  # columns may be qualified by the old name
            return node
        sql = _sub_logical_columns(tree.transform(physical), all_cols).sql(dialect=dialect)
        imp.curated.append((name, str(q.get("question", "")), sql))
    return imp.result()


def _genie_text(parts: Any) -> str:
    """Genie stores text as an array of strings."""
    # shortcut: join rule inferred from the docs' examples, not a live export; check one when available.
    if isinstance(parts, str):
        return parts
    parts = [str(p) for p in parts or []]
    return ("" if all(p[-1:].isspace() for p in parts[:-1]) else "\n").join(parts)


# `dialect` here is the WRITE dialect of the curated verified queries; in the other importers it
# is the file's READ dialect.
def import_genie_space(onto: EnterpriseOntologyGraph, content: str, status: str = "verified",
                       can_access: Callable[[str], bool] | None = None, *,
                       dialect: str = "duckdb") -> dict[str, Any]:
    """Databricks Genie `serialized_space` JSON (GET /api/2.0/genie/spaces/{id}?include_serialized_space=true).

    Fields: docs.databricks.com/aws/en/genie-agents/conversation-api.
    """
    doc = json.loads(content) if isinstance(content, str) else content
    if not isinstance(doc, dict):
        raise ValueError("top level must be a mapping")
    imp = _Importer(onto, status, can_access)
    for t in (doc.get("data_sources") or {}).get("tables") or []:
        a = imp.asset(str(t.get("identifier", "")), loose=True)
        if a is not None:
            imp.describe(a, _genie_text(t.get("description")), {})
    instr = doc.get("instructions") or {}
    for ti in instr.get("text_instructions") or []:
        imp.instructions += [ln.strip() for ln in _genie_text(ti.get("content")).splitlines() if ln.strip()]
    for ex in instr.get("example_question_sqls") or []:
        question = _genie_text(ex.get("question")).strip()
        name = str(ex.get("id") or question)
        if ex.get("parameters"):
            imp.skipped.append(f"verified query '{name}': parameterized example (:name) cannot be executed")
            continue
        try:
            sql = sqlglot.transpile(_genie_text(ex.get("sql")), read="databricks", write=dialect)[0]
        except (sqlglot.errors.ParseError, IndexError):
            imp.skipped.append(f"verified query '{name}': unparseable SQL")
            continue
        imp.curated.append((name, question, sql))
    return imp.result()


def import_lookml(onto: EnterpriseOntologyGraph, content: str, status: str = "verified",
                  can_access: Callable[[str], bool] | None = None, *,
                  dialect: str | None = None) -> dict[str, Any]:
    """LookML views and explores, parsed with `lkml` (raises SyntaxError on bad input).

    Fields: docs.cloud.google.com/looker/docs/reference/param-view-sql-table-name,
    param-field-description, param-measure-types, param-explore-join-relationship.
    """
    doc = lkml.load(content)
    imp = _Importer(onto, status, can_access, dialect)
    views: dict[str, tuple[Any, dict[str, str]]] = {}  # view -> (asset, {dimension -> column})
    for v in doc.get("views") or []:
        name = v["name"]
        if v.get("derived_table"):
            imp.skipped.append(f"view '{name}': derived_table not supported")
            continue
        a = imp.asset(str(v.get("sql_table_name") or name), loose=True)
        if a is None:
            continue
        dims, docs = {}, {}
        for d in v.get("dimensions") or []:
            # A dimension's sql defaults to ${TABLE}.<name>.
            m = re.fullmatch(r"\$\{TABLE\}\.(\w+)", str(d.get("sql") or "${TABLE}." + d["name"]).strip())
            if m:
                dims[d["name"]], docs[m.group(1)] = m.group(1), d.get("description", "")
        views[name] = (a, dims)
        imp.describe(a, v.get("description", ""), docs)
        for ms in v.get("measures") or []:
            mtype, mid = str(ms.get("type", "count")), f"{name}.{ms['name']}"
            if any(k.startswith("filters") for k in ms):  # lkml names the list form `filters__all`
                imp.skipped.append(f"measure '{mid}': filtered measures not supported")
                continue
            if mtype == "count":
                imp.metric(mid, ms.get("label") or ms["name"], "COUNT(*)", a, ms.get("description", ""))
                continue
            if mtype not in _LOOKML_AGG:
                imp.skipped.append(f"measure '{mid}': type '{mtype}' not supported")
                continue
            sql = re.sub(r"\$\{TABLE\}\.", "", str(ms.get("sql", "")))
            sql = re.sub(rf"\$\{{(?:{re.escape(name)}\.)?(\w+)\}}",
                         lambda m, d=dims: d.get(m.group(1), m.group(0)), sql)
            if "${" in sql or not sql.strip():
                imp.skipped.append(f"measure '{mid}': sql references fields outside the view")
                continue
            imp.metric(mid, ms.get("label") or ms["name"], _MF_AGG[mtype].format(sql), a,
                       ms.get("description", ""))
    for e in doc.get("explores") or []:
        aliases = {e["name"]: e.get("from") or e.get("view_name") or e["name"]}
        aliases.update({j["name"]: j.get("from") or j["name"] for j in e.get("joins") or []})
        for j in e.get("joins") or []:
            m = re.fullmatch(r"\s*\$\{(\w+)\.(\w+)\}\s*=\s*\$\{(\w+)\.(\w+)\}\s*", str(j.get("sql_on", "")))
            label = f"join '{e['name']}.{j['name']}'"
            if not m or j["name"] not in (m.group(1), m.group(3)):
                imp.skipped.append(f"{label}: sql_on must be one equality with the joined view")
                continue
            sides = [(m.group(1), m.group(2)), (m.group(3), m.group(4))]
            if sides[0][0] == j["name"]:  # relationship is written from the explore side
                sides.reverse()
            resolved = [views.get(aliases.get(al, al)) for al, _ in sides]
            if not all(resolved):
                imp.skipped.append(f"{label}: view not imported")
                continue
            (la, ldims), (ra, rdims) = resolved
            imp.join(la, ldims.get(sides[0][1], sides[0][1]), ra, rdims.get(sides[1][1], sides[1][1]),
                     _CARD.get(str(j.get("relationship", "many_to_one")), "N:1"))
    return imp.result()
