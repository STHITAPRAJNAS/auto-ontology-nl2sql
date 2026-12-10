"""Tests for Hexagonal Multi-Provider Adapters, Semantic YAML Bi-Sync, and Cross-DB Federation."""

from __future__ import annotations

import pyarrow as pa
import pytest

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    CanonicalMetric,
    DatabricksUnityAdapter,
    DuckDBAdapter,
    FederatedQueryExecutor,
    PostgresRlsAdapter,
    ProviderRegistry,
    SnowflakeCortexAdapter,
)
from adk_nl2sql.adapters.duckdb_adapter import is_truncated
from adk_nl2sql.ontology.ast_linter import AccessRefusal

_P = AuthPrincipal(user_id="u", allowed_catalogs=("*",))


@pytest.mark.asyncio
async def test_multi_provider_semantic_yaml_bisync_and_dialect_transpilation() -> None:
    metric = CanonicalMetric(
        metric_id="net_realized_revenue",
        display_name="Net Realized Revenue",
        synonyms=["realized sales", "net rev"],
        description="Completed order net revenue excluding voided transactions",
        canonical_sql_expr="SUM(CASE WHEN status = 'COMPLETED' THEN net_amount ELSE 0 END)",
        source_assets=["main.finance.fact_orders"],
        required_filters=["is_deleted = FALSE"],
        default_grain=["order_date", "region_code"],
    )

    # 1. Databricks Unity Catalog Metric Views YAML export + roundtrip import
    dbx_backing = DuckDBAdapter(provider_id="dbx_back")
    dbx = DatabricksUnityAdapter(provider_id="databricks_prod", local_backing=dbx_backing)
    dbx_report, _ = await dbx.sync_semantic_layer([metric])
    yaml_text = next(iter(dbx_report.exported_definitions.values()))
    assert "version: 0.1" in yaml_text
    assert "measures:" in yaml_text
    _, dbx_imported = await dbx.sync_semantic_layer([], import_payload=yaml_text)
    assert len(dbx_imported) == 1
    assert dbx_imported[0].metric_id == "net_realized_revenue"

    # 2. Snowflake Cortex Analyst semantic_model.yaml export + roundtrip import
    sf_backing = DuckDBAdapter(provider_id="sf_back")
    sf = SnowflakeCortexAdapter(provider_id="snowflake_fin", local_backing=sf_backing)
    sf_report, _ = await sf.sync_semantic_layer([metric])
    cortex_yaml = sf_report.exported_definitions["cortex_semantic_model.yaml"]
    assert "base_table:" in cortex_yaml
    _, sf_imported = await sf.sync_semantic_layer([], import_payload=cortex_yaml)
    assert len(sf_imported) == 1
    assert sf_imported[0].metric_id == "net_realized_revenue"

    # 3. PostgreSQL QUALIFY automatic lowering into window subquery
    pg_backing = DuckDBAdapter(provider_id="pg_back")
    pg_backing.execute_ddl(
        "CREATE TABLE accounts (id INT, region VARCHAR, arr DOUBLE);"
        "INSERT INTO accounts VALUES (1, 'NA', 500), (2, 'NA', 300), (3, 'EU', 400);"
    )
    pg = PostgresRlsAdapter(provider_id="postgres_crm", local_backing=pg_backing)
    qualify_sql = (
        "SELECT region, id, arr FROM accounts "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY region ORDER BY arr DESC) = 1"
    )
    transpiled_pg = pg.transpile_sql(qualify_sql, source_dialect="databricks")
    assert "QUALIFY" not in transpiled_pg.upper()
    tbl = await pg.execute_arrow(pg.engine_sql(qualify_sql, source_dialect="databricks"), AuthPrincipal(user_id="u1", allowed_catalogs=("*",)))
    rows = sorted(tbl.to_pylist(), key=lambda r: r["region"])
    assert len(rows) == 2
    assert rows[0]["arr"] == 400.0
    assert rows[1]["arr"] == 500.0


@pytest.mark.asyncio
async def test_cross_provider_federated_arrow_join_databricks_and_snowflake() -> None:
    # Snowflake holds enterprise billing invoices
    sf_back = DuckDBAdapter(provider_id="sf_back")
    sf_back.execute_ddl(
        """
        CREATE TABLE fact_invoices (enterprise_id VARCHAR, billed_usd DOUBLE);
        INSERT INTO fact_invoices VALUES ('ENT-1', 150000.0), ('ENT-2', 90000.0);
        """
    )
    sf = SnowflakeCortexAdapter(provider_id="snowflake_fin", local_backing=sf_back)

    # Databricks holds Lakehouse DBU consumption telemetry
    dbx_back = DuckDBAdapter(provider_id="dbx_back")
    dbx_back.execute_ddl(
        """
        CREATE TABLE workspace_usage (enterprise_id VARCHAR, dbu_consumed DOUBLE);
        INSERT INTO workspace_usage VALUES ('ENT-1', 4200.0), ('ENT-2', 1800.0);
        """
    )
    dbx = DatabricksUnityAdapter(provider_id="databricks_prod", local_backing=dbx_back)

    registry = ProviderRegistry()
    registry.register(dbx, is_default=True)
    registry.register(sf)
    registry.bind_asset("fact_invoices", "snowflake_fin")
    registry.bind_asset("workspace_usage", "databricks_prod")

    fed = FederatedQueryExecutor(registry)
    sql = """
        SELECT i.enterprise_id, i.billed_usd, u.dbu_consumed
        FROM fact_invoices i
        JOIN workspace_usage u ON i.enterprise_id = u.enterprise_id
        ORDER BY i.billed_usd DESC
    """
    arrow_tbl, used_providers = await fed.execute_federated_sql(
        sql, principal=AuthPrincipal(user_id="exec_vp", allowed_catalogs=("*",))
    )
    assert used_providers == ["databricks_prod", "snowflake_fin"]
    rows = arrow_tbl.to_pylist()
    assert len(rows) == 2
    assert rows[0] == {"enterprise_id": "ENT-1", "billed_usd": 150000.0, "dbu_consumed": 4200.0}


# Imported semantic-layer SQL is stored in its source dialect with that tag, comments dropped.
@pytest.mark.asyncio
async def test_semantic_layer_imports_are_tagged_with_their_dialect() -> None:
    dbx = DatabricksUnityAdapter(provider_id="d", local_backing=DuckDBAdapter(provider_id="db"))
    _, [m] = await dbx.sync_semantic_layer([], import_payload=(
        "source: s.t\nfilter: '`is_deleted` = FALSE /* c */'\nmeasures:\n  - name: m\n    expr: SUM(`amt`)\n"))
    assert (m.sql_dialect, m.canonical_sql_expr, m.required_filters) == (
        "databricks", "SUM(`amt`)", ["`is_deleted` = FALSE"])
    sf = SnowflakeCortexAdapter(provider_id="s", local_backing=DuckDBAdapter(provider_id="sb"))
    _, [m] = await sf.sync_semantic_layer([], import_payload=(
        "tables:\n  - base_table: {table: t}\n    measures:\n      - name: m\n        expr: TO_CHAR(d, 'YYYY') /* c */\n"))
    assert (m.sql_dialect, m.canonical_sql_expr) == ("snowflake", "TO_CHAR(d, 'YYYY')")


# The same text under a new tag can mean something else, so Tier-0 templates must not survive it.
def test_schema_hash_includes_the_metric_dialect_tag() -> None:
    from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph

    onto = EnterpriseOntologyGraph()
    metric = CanonicalMetric(metric_id="r", display_name="r", canonical_sql_expr="SUM(a) / SUM(b)")
    onto.upsert_metric(metric)
    before = onto.schema_version_hash()
    onto.upsert_metric(metric.model_copy(update={"sql_dialect": "postgres"}))
    assert onto.schema_version_hash() != before
    after = onto.schema_version_hash()  # a retag between two dialects changes it too
    onto.upsert_metric(metric.model_copy(update={"sql_dialect": "snowflake"}))
    assert onto.schema_version_hash() != after


# An untagged metric keeps the legacy hash, so existing Tier-0 templates stay valid.
def test_untagged_metric_keeps_the_legacy_hash() -> None:
    import hashlib
    import json

    from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph

    onto = EnterpriseOntologyGraph()
    onto.upsert_metric(CanonicalMetric(metric_id="r", display_name="r", canonical_sql_expr="SUM(a) / SUM(b)"))
    raw = json.dumps({"assets": {}, "metrics": {"r": "SUM(a) / SUM(b)"}}, sort_keys=True).encode("utf-8")
    assert onto.schema_version_hash() == hashlib.sha256(raw).hexdigest()[:16]


# A cross-provider join is rewritten into DuckDB by sqlglot, and that output is re-checked with the
# duckdb function rule: the helpers sqlglot writes (ARRAY_EXTRACT, JSON_VALID, ERROR) must pass.
@pytest.mark.asyncio
@pytest.mark.parametrize(("dialect", "expr", "want"), [
    ("snowflake", "REGEXP_SUBSTR(x.s, '[a-z]+')", "ab"),
    ("snowflake", "TRY_PARSE_JSON(x.j)", "[1,2]"),
    ("snowflake", "TO_BOOLEAN('true')", True),
    ("postgres", "json_array_length(x.j::json)", 2),
])
async def test_cross_provider_join_runs_sqlglot_duckdb_helpers(dialect: str, expr: str, want: object) -> None:
    back = DuckDBAdapter(provider_id="b")
    back.execute_ddl("CREATE TABLE tx (k INT, s VARCHAR, j VARCHAR); INSERT INTO tx VALUES (1, 'ab,c', '[1,2]');")
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl("CREATE TABLE ty (k INT, v INT); INSERT INTO ty VALUES (1, 10);")
    adapter = {"snowflake": SnowflakeCortexAdapter, "postgres": PostgresRlsAdapter}[dialect]
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    reg.register(adapter(provider_id="p", local_backing=back))
    reg.bind_asset("tx", "p")
    reg.bind_asset("ty", "duck")
    tbl, used = await FederatedQueryExecutor(reg).execute_federated_sql(
        f"SELECT {expr} AS r, y.v FROM tx x JOIN ty y ON x.k = y.k", principal=AuthPrincipal(user_id="u", allowed_catalogs=("*",)),
        source_dialect=dialect)
    assert sorted(used) == ["duck", "p"] and tbl.to_pylist() == [{"r": want, "v": 10}]


# A Postgres function DuckDB lacks is refused in the cross-provider join, and the error says where.
@pytest.mark.asyncio
async def test_cross_provider_refusal_names_the_duckdb_join() -> None:
    from adk_nl2sql.ontology.ast_linter import UnnamedTableError

    back = DuckDBAdapter(provider_id="b")
    back.execute_ddl("CREATE TABLE tx (k INT, j VARCHAR);")
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl("CREATE TABLE ty (k INT, v INT);")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    reg.register(PostgresRlsAdapter(provider_id="p", local_backing=back))
    reg.bind_asset("tx", "p")
    reg.bind_asset("ty", "duck")
    with pytest.raises(UnnamedTableError, match=r"FUNCTION_NOT_ALLOWED: `jsonb_typeof`.*cross-provider join .* DuckDB"):
        await FederatedQueryExecutor(reg).execute_federated_sql(
            "SELECT jsonb_typeof(x.j::jsonb) AS r, y.v FROM tx x JOIN ty y ON x.k = y.k",
            principal=AuthPrincipal(user_id="u", allowed_catalogs=("*",)), source_dialect="postgres")


# The execution-boundary re-check keeps a refusal's own code (no `[RBAC_ACCESS_DENIED] TYPE_...`).
def test_boundary_refusal_keeps_its_code() -> None:
    from adk_nl2sql.agents.runtime import boundary_refusal_message
    from adk_nl2sql.ontology.ast_linter import UnnamedTableError

    assert boundary_refusal_message(UnnamedTableError("TYPE_NOT_ALLOWED: cast to `string` is not allowed.")) == (
        "[TYPE_NOT_ALLOWED] cast to `string` is not allowed.")
    assert boundary_refusal_message(PermissionError("RBAC_ACCESS_DENIED: reads ['hr']")) == (
        "[RBAC_ACCESS_DENIED] reads ['hr']")
    assert boundary_refusal_message(ValueError("bad: x")) == "[SQL_RENDER_ERROR] bad: x"  # not a refusal
    assert boundary_refusal_message(PermissionError("SQL: x")) == "[RBAC_ACCESS_DENIED] SQL: x"  # closed code set
    import sqlglot.errors  # sqlglot's own errors are render errors too, never refusals
    for err in (sqlglot.errors.ParseError, sqlglot.errors.TokenError, sqlglot.errors.UnsupportedError):
        assert boundary_refusal_message(err("bad")) == "[SQL_RENDER_ERROR] bad", err


# Every function name sqlglot introduces when writing a vetted or typed function of a provider
# dialect as DuckDB is itself allowed on duckdb, or DuckDB has no such function (the engine refuses).
def test_every_duckdb_helper_sqlglot_emits_is_vetted() -> None:
    import duckdb
    import sqlglot
    import sqlglot.expressions as exp
    from sqlglot.dialects.dialect import Dialect

    from adk_nl2sql.ontology import ast_linter as L

    duck_fns = {r[0].lower() for r in duckdb.connect().execute("SELECT function_name FROM duckdb_functions()").fetchall()}
    bad = set()
    for d in ("snowflake", "postgres", "databricks", "bigquery"):
        names = {k.lower() for k in Dialect.get_or_raise(d).parser_class.FUNCTIONS} | L._SAFE_FUNCTIONS | L._SAFE_FUNCTIONS_BY_DIALECT[d]
        for name in names:
            for args in ("a", "a, b", "a, b, c"):
                try:
                    src = sqlglot.parse_one(f"SELECT {name}({args}) FROM t", read=d)
                    if any(L.forbidden_function(f, d) for f in src.find_all(exp.Func)):
                        continue
                    out = sqlglot.parse_one(src.sql("duckdb"), read="duckdb")
                except Exception:
                    continue
                before = {L._func_name(f) for f in src.find_all(exp.Func)}
                bad |= {(d, name, L._func_name(f)) for f in out.find_all(exp.Func)
                        if L._func_name(f) not in before and L._func_name(f) in duck_fns and L.forbidden_function(f, "duckdb")}
    assert not bad


def test_databricks_long_beyond_int32_stays_int64() -> None:
    import pyarrow as pa

    from adk_nl2sql.adapters.databricks_adapter import DatabricksUnityAdapter
    t = DatabricksUnityAdapter._arrow_result([{"name": "n", "type_name": "LONG"}], [["3000000000"], ["-5"]])
    assert t.schema.field("n").type == pa.int64() and t.column("n").to_pylist() == [3000000000, -5]


# X2: the REST path fetches row_limit + 1 rows and flags truncation; None = unbounded.
@pytest.mark.parametrize("cls,rest", [(SnowflakeCortexAdapter, "_execute_snowflake_rest"),
                                      (DatabricksUnityAdapter, "_execute_statement_rest")])
async def test_remote_results_over_the_limit_are_flagged(monkeypatch, cls, rest) -> None:
    adapter = cls(provider_id="r")
    sent = []

    async def fake(sql, principal):
        sent.append(sql)
        return pa.table({"a": [1, 2, 3]})
    monkeypatch.setattr(adapter, rest, fake)
    run = adapter.engine_sql("SELECT a FROM t")
    cut = await adapter.execute_arrow(run, _P, row_limit=2)
    assert cut.num_rows == 2 and is_truncated(cut) and sent[-1].endswith("LIMIT 3")
    whole = await adapter.execute_arrow(run, _P, row_limit=None)
    assert whole.num_rows == 3 and not is_truncated(whole) and "LIMIT" not in sent[-1]


# X3: Databricks JSON_ARRAY strings are typed by the manifest; duplicate names are kept.
def test_databricks_result_is_typed_by_the_manifest() -> None:
    cols = [{"name": "n", "type_name": "INT"}, {"name": "n", "type_name": "DECIMAL", "type_precision": 10,
                                                  "type_scale": 2},
            {"name": "d", "type_name": "DATE"}, {"name": "s", "type_name": "STRING"},
            {"name": "bad", "type_name": "INT"}]
    tbl = DatabricksUnityAdapter._arrow_result(cols, [["1", "2.50", "2024-01-31", "x", "nope"]])
    assert [str(t) for t in tbl.schema.types] == ["int32", "decimal128(10, 2)", "date32[day]", "string", "string"]
    assert tbl.column_names == ["n", "n", "d", "s", "bad"]


# N1: the join's own refusal of a name it does not bind carries the join hint.
async def test_federated_join_refusal_carries_the_join_hint(monkeypatch) -> None:
    a, b = DuckDBAdapter(provider_id="a"), DuckDBAdapter(provider_id="b")
    a.register_arrow_table("ta", pa.table({"k": [1]}))
    b.register_arrow_table("tb", pa.table({"k": [1]}))
    reg = ProviderRegistry()
    reg.register(a, is_default=True)
    reg.register(b)
    reg.bind_asset("ta", "a")
    reg.bind_asset("tb", "b")
    orig = DuckDBAdapter.check_engine_sql

    def check(self, sql, principal):
        if self not in (a, b):  # the ephemeral join engine
            raise AccessRefusal("RBAC_ACCESS_DENIED: on j this SQL reads ['c'], which 'u' is not granted.")
        return orig(self, sql, principal)
    monkeypatch.setattr(DuckDBAdapter, "check_engine_sql", check)
    with pytest.raises(AccessRefusal, match="cross-provider join reads only"):
        await FederatedQueryExecutor(reg).execute_federated_sql(
            "SELECT * FROM ta JOIN tb ON ta.k = tb.k", principal=_P, source_dialect="duckdb")


async def test_duckdb_profiling_reads_only_the_current_databases_columns() -> None:
    d = DuckDBAdapter(provider_id="d", allow_external_access=True)
    d.execute_ddl("CREATE TABLE m (k INT); INSERT INTO m VALUES (1); ATTACH ':memory:' AS ext; "
                  "CREATE TABLE ext.m (z VARCHAR); INSERT INTO ext.m VALUES ('secret')")
    assert [s.column_name for s in await d.profile_columns("m")] == ["k"]


def test_duckdb_constraints_of_an_attached_twin_are_not_the_current_tables() -> None:
    d = DuckDBAdapter(provider_id="d", allow_external_access=True)
    d.execute_ddl("CREATE TABLE c (id INT); CREATE TABLE o (cid INT); ATTACH ':memory:' AS ext; "
                  "CREATE TABLE ext.c (id INT PRIMARY KEY); CREATE TABLE ext.o (cid INT REFERENCES ext.c (id))")
    assert d._declared_constraints("main", "o") == ([], {})
    assert d._declared_constraints("main", "c") == ([], {})


async def test_duckdb_harvest_reads_only_its_own_database() -> None:
    # An attached database is not harvested: stored names have no database part, so its tables
    # would be read (and counted) as the current database's.
    d = DuckDBAdapter(provider_id="d", allow_external_access=True)
    d.execute_ddl("CREATE TABLE m (k INT); ATTACH ':memory:' AS ext; CREATE TABLE ext.e (k INT); CREATE TABLE ext.m (z INT)")
    reg = ProviderRegistry()
    reg.register(d)
    onto = await AutoOntologyInducer(reg).induce()
    assert [(a.asset_fqn, list(a.columns)) for a in onto.assets.values()] == [("m", ["k"])]
