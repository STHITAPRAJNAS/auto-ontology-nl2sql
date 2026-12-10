"""The engine reads the table that was checked: every reference the linter matched to a known
table reaches the engine as that table's stored full name (the guardrail's dry run, execution and
cross-provider pushdowns alike), and every execution gate refuses a reference the engine would
complete from its session defaults (search_path, current database or catalog)."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest
from fake_llm import OntologyAwareDeterministicLlm, make_function_call_response, make_text_response
from helpers import (
    ADMIN,
    ALL,
    READER,
    RUN,
    _catalog,
    _drop_stale_schemas,
    _drop_stale_tables,
    _ops,
    _run,
    pg_only,
)

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, ProviderRegistry
from adk_nl2sql.adapters.databricks_adapter import DatabricksUnityAdapter
from adk_nl2sql.adapters.duckdb_adapter import DuckDBAdapter
from adk_nl2sql.adapters.federated import FederatedQueryExecutor
from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
from adk_nl2sql.adapters.snowflake_adapter import SnowflakeCortexAdapter
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.identifiers import to_table
from adk_nl2sql.models import PhysicalAssetNode
from adk_nl2sql.ontology.ast_linter import AccessRefusal, DeterministicSqlAstLinter
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph
from adk_nl2sql.operations import NL2SQLOperations


@pytest.mark.parametrize("sql,dialect,pinned", [
    # A matched reference runs as exactly the stored name, never completed by session defaults.
    ("SELECT * FROM PUBLIC.T", "snowflake", "SELECT * FROM DB2.PUBLIC.T"),
    ("SELECT * FROM sch.t", "databricks", "SELECT * FROM cat2.sch.t"),
    ("SELECT sales.v FROM sales", "postgres", "SELECT sales.v FROM crm.sales"),
    # Aliases and self-joins keep their aliases; each table reference is qualified.
    ("SELECT a.v, b.v FROM sales AS a JOIN sales AS b ON a.id = b.id", "postgres",
     "SELECT a.v, b.v FROM crm.sales AS a JOIN crm.sales AS b ON a.id = b.id"),
    # Not tables: CTE names, subquery aliases; and names already in full or unknown stay as written.
    ("WITH sales AS (SELECT 1 AS v) SELECT v FROM sales", "postgres", None),
    ("SELECT x.v FROM (SELECT v FROM crm.sales) AS x", "postgres", None),
    ("SELECT * FROM crm.sales", "postgres", None),
    ("SELECT * FROM nowhere", "postgres", None),
    ("SELECT * FROM orders", "duckdb", None),
    # An over-qualified reference runs as the stored name too when each extra qualifier is what
    # the owner's engine completes the stored name with; those are dropped.
    ("SELECT * FROM main.orders", "duckdb", "SELECT * FROM orders"),
    ("SELECT orders.k FROM memory.main.orders", "duckdb", "SELECT orders.k FROM orders"),
    ("SELECT * FROM memory.orders", "duckdb", "SELECT * FROM orders"),  # DuckDB: catalog.table
    ("SELECT sales.v FROM warehouse.crm.sales", "postgres", "SELECT sales.v FROM crm.sales"),
    # A qualifier the stored name has must agree, or it names another (unknown) table.
    ("SELECT * FROM other.sch.t", "databricks", None),
    ("SELECT * FROM DB3.PUBLIC.T", "snowflake", None),
    # So must an extra one: another schema, database, catalog or provider id is not the stored table.
    ("SELECT * FROM staging.orders", "duckdb", None),
    ("SELECT * FROM ext.main.orders", "duckdb", None),
    ("SELECT * FROM pg.orders", "duckdb", None),  # another provider's id
    ("SELECT * FROM dk.main.orders", "duckdb", "SELECT * FROM orders"),  # the owner's id routes
    ("SELECT * FROM otherdb.crm.sales", "postgres", None),
])
def test_a_matched_reference_runs_as_exactly_the_stored_name(sql, dialect, pinned) -> None:
    g, _ = _catalog()
    assert FederatedQueryExecutor(ProviderRegistry(), g).pin_sql(sql, dialect)[0] == (pinned or sql)


def test_an_unknown_table_before_a_known_one_does_not_stop_the_pin() -> None:
    # Every matched reference is pinned, whatever precedes it.
    g, _ = _catalog()
    assert FederatedQueryExecutor(ProviderRegistry(), g).pin_sql(
        "SELECT * FROM nowhere JOIN sales ON nowhere.id = sales.id", "postgres")[0] == (
        "SELECT * FROM nowhere JOIN crm.sales ON nowhere.id = sales.id")


async def test_the_execution_gate_knows_the_providers_tables() -> None:
    # The adapter's own check applies the table-grant rule too, without the linter.
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE TABLE docs (v VARCHAR); CREATE SCHEMA docs; CREATE TABLE docs.payroll (v VARCHAR);"
                  "INSERT INTO docs.payroll VALUES ('TopSecret')")
    await _ops(d)  # sets d.known_tables
    narrow = AuthPrincipal(user_id="n", allowed_catalogs=("docs",))
    from adk_nl2sql.ontology.ast_linter import AccessRefusal
    with pytest.raises(AccessRefusal, match="RBAC_ACCESS_DENIED"):
        await d.execute_arrow(d.engine_sql("SELECT v FROM docs.payroll"), narrow)
    assert (await d.execute_arrow(d.engine_sql("SELECT v FROM docs"), narrow)).num_rows == 0  # control


@pg_only
async def test_real_postgres_short_name_reads_the_checked_table_not_a_later_twin() -> None:
    # Schema s holds s.s and crm.sales; harvested with public. Twins in public appear after the
    # refresh, first on search_path: the short names still read the tables they were checked as.
    import asyncpg
    s, crm = f"pin_{int(time.time())}_{RUN}", f"pincrm_{int(time.time())}_{RUN}"
    sales = f"pinsales_{int(time.time())}_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        for prefix in ("pin", "pincrm"):
            await _drop_stale_schemas(c, prefix)
        for prefix in ("pin", "pinsales"):  # the public twins
            await _drop_stale_tables(c, prefix)
        await c.execute(f"CREATE SCHEMA {s}; CREATE TABLE {s}.{s} (v text); INSERT INTO {s}.{s} VALUES ('ok');"
                        f"CREATE SCHEMA {crm}; CREATE TABLE {crm}.{sales} (v text);"
                        f"INSERT INTO {crm}.{sales} VALUES ('ok');"
                        f"GRANT USAGE ON SCHEMA {s}, {crm} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {crm} TO nl2sql_reader;")
        ops = await _ops(PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s, crm, "public")))
        for t in (s, sales):
            await c.execute(f"CREATE TABLE public.{t} (v text); INSERT INTO public.{t} VALUES ('TopSecret');"
                            f"GRANT SELECT ON public.{t} TO nl2sql_reader;")
            assert await _run(ops, ("*",), f"SELECT v FROM {t}") == [{"v": "ok"}], t
            assert await _run(ops, ("*",), f"SELECT x.v FROM {t} AS x JOIN {t} ON x.v = {t}.v") == [{"v": "ok"}]
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE; DROP SCHEMA IF EXISTS {crm} CASCADE;"
                        f"DROP TABLE IF EXISTS public.{s}; DROP TABLE IF EXISTS public.{sales}")
        await c.close()


async def test_a_cross_provider_pushdown_reads_the_checked_table() -> None:
    # `t` names b's `s.t` (the only `t` known); b also has a main-schema decoy `t` it never harvested.
    a, b = DuckDBAdapter(provider_id="a"), DuckDBAdapter(provider_id="b")
    a.execute_ddl("CREATE TABLE u (k INT); INSERT INTO u VALUES (1)")
    b.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.t (k INT, v VARCHAR); INSERT INTO s.t VALUES (1, 'ok')")
    ops = await _ops(a, b)
    b.execute_ddl("CREATE TABLE t (k INT, v VARCHAR); INSERT INTO t VALUES (1, 'TopSecret')")
    assert await _run(ops, ("*",), "SELECT x.v FROM t AS x JOIN u ON x.k = u.k") == [{"v": "ok"}]


# --- cross-provider pushdown: each table by its stored full name ---

def _twin_backing(catalog: str, schema: str) -> DuckDBAdapter:
    """A local backing holding `catalog.schema.t` ('ok') and, in its session default, a twin
    `schema.t` ('TopSecret') that a pushdown naming `schema.t` would read."""
    back = DuckDBAdapter(provider_id=f"{catalog}_back", allow_external_access=True)
    back.execute_ddl(f"ATTACH ':memory:' AS {catalog}; CREATE SCHEMA {catalog}.{schema};"
                     f"CREATE TABLE {catalog}.{schema}.t (k INT, v VARCHAR);"
                     f"INSERT INTO {catalog}.{schema}.t VALUES (1, 'ok');"
                     f"CREATE SCHEMA {schema}; CREATE TABLE {schema}.t (k INT, v VARCHAR);"
                     f"INSERT INTO {schema}.t VALUES (1, 'TopSecret'); SET enable_external_access=false")
    return back


def _engine_with(remote, remote_fqn: str) -> EnterpriseNL2SQLAgentEngine:
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl("CREATE SCHEMA d; CREATE TABLE d.k (k INT); INSERT INTO d.k VALUES (1)")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    reg.register(remote)
    g = EnterpriseOntologyGraph()
    for fqn, pid in ((remote_fqn, remote.provider_id), ("d.k", "duck")):
        g.upsert_asset(PhysicalAssetNode(asset_fqn=fqn, provider_id=pid))
        reg.bind_asset(fqn, pid)
    return EnterpriseNL2SQLAgentEngine(registry=reg, ontology=g, model=OntologyAwareDeterministicLlm())


@pytest.mark.parametrize("adapter,catalog,schema,fqn", [
    (DatabricksUnityAdapter, "cat2", "sch", "cat2.sch.t"),  # provider named like its catalog
    (SnowflakeCortexAdapter, "DB2", "PUBLIC", "DB2.PUBLIC.T"),  # provider named like its database
])
async def test_a_pushdown_keeps_a_catalog_named_like_its_provider(adapter, catalog, schema, fqn) -> None:
    ops = NL2SQLOperations(_engine_with(adapter(provider_id=catalog.lower(), local_backing=_twin_backing(catalog, schema)), fqn))
    for written in (fqn, f"{schema}.t"):  # in full, and pinned to the full name
        sql = f"SELECT x.v FROM {written} AS x JOIN d.k AS y ON x.k = y.k"
        assert await _run(ops, (schema, catalog, "d"), sql) == [{"v": "ok"}], sql
    # A catalog grant alone answers too: the pushdown is checked by the full name it reads.
    assert await _run(ops, (catalog, "d"), f"SELECT x.v FROM {fqn} AS x JOIN d.k AS y ON x.k = y.k") == [{"v": "ok"}]


async def test_the_cross_provider_check_uses_each_providers_tables_before_anything_runs() -> None:
    # A one-part grant `t` on a provider that has no table `t` is refused before any pushdown runs.
    d, e = DuckDBAdapter(provider_id="d"), DuckDBAdapter(provider_id="e")
    d.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.x (k INT)")
    e.execute_ddl("CREATE TABLE u (k INT); INSERT INTO u VALUES (1)")
    ops = await _ops(d, e)
    d.execute_ddl("CREATE TABLE t (k INT); INSERT INTO t VALUES (1)")  # uncatalogued
    ops.engine.registry.bind_asset("u", "e")
    ran: list[str] = []
    real = e.execute_arrow

    async def spy(sql, principal, row_limit=500):
        ran.append(sql)
        return await real(sql, principal, row_limit=row_limit)
    e.execute_arrow = spy
    with pytest.raises(AccessRefusal, match="RBAC_ACCESS_DENIED"):
        await ops.engine.federated_executor.execute_federated_sql(
            "SELECT t.k FROM t JOIN u ON t.k = u.k", AuthPrincipal(user_id="n", allowed_catalogs=("t", "u")),
            source_dialect="duckdb")
    assert ran == []


@pg_only
async def test_a_pushdown_reads_the_quoted_stored_table_not_its_folded_twin() -> None:
    import asyncpg
    s = f"pinq_{int(time.time())}_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await _drop_stale_schemas(c, "pinq")
        await c.execute(f'CREATE SCHEMA {s}; CREATE TABLE {s}."Docs" (k int, v text); INSERT INTO {s}."Docs" VALUES (1, \'ok\');'
                        f"CREATE TABLE {s}.docs (k int, v text); INSERT INTO {s}.docs VALUES (1, 'TopSecret');"
                        f"GRANT USAGE ON SCHEMA {s} TO nl2sql_reader; GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO nl2sql_reader;")
        duck = DuckDBAdapter(provider_id="duck")
        duck.execute_ddl("CREATE TABLE u (k INT); INSERT INTO u VALUES (1)")
        ops = await _ops(duck, PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s,)))
        assert await _run(ops, (s, "u"), f'SELECT x.v FROM {s}."Docs" AS x JOIN u ON x.k = u.k') == [{"v": "ok"}]
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        await c.close()


# --- each table runs on the provider that owns it in the ontology ---

def _unbound(providers, assets) -> NL2SQLOperations:
    """An engine whose ontology was not built by this registry's harvest (an OSI import,
    upserts): no asset is bound, so only the ontology says which provider owns a table."""
    reg, g = ProviderRegistry(), EnterpriseOntologyGraph()
    for i, a in enumerate(providers):
        reg.register(a, is_default=i == 0)
    for fqn, pid in assets:
        g.upsert_asset(PhysicalAssetNode(asset_fqn=fqn, provider_id=pid))
    return NL2SQLOperations(EnterpriseNL2SQLAgentEngine(registry=reg, ontology=g, model=OntologyAwareDeterministicLlm()))


async def test_an_unbound_table_runs_on_its_owner_not_a_provider_named_like_its_catalog() -> None:
    # dbx owns cat2.sch.t; a Snowflake provider is named cat2 and its current database has a twin sch.t.
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl("CREATE SCHEMA d; CREATE TABLE d.k (k INT); INSERT INTO d.k VALUES (1)")
    dbx = DatabricksUnityAdapter(provider_id="dbx", local_backing=_twin_backing("cat2", "sch"))
    sf = SnowflakeCortexAdapter(provider_id="cat2", local_backing=_twin_backing("OTHER", "sch"))
    ops = _unbound([duck, dbx, sf], [("d.k", "duck"), ("cat2.sch.t", "dbx")])
    for grant, sql in ((("sch", "cat2", "d"), "SELECT x.v FROM cat2.sch.t AS x JOIN d.k AS y ON x.k = y.k"),
                       (("sch", "cat2", "d"), "SELECT x.v FROM sch.t AS x JOIN d.k AS y ON x.k = y.k"),  # pinned
                       (("cat2", "d"), "SELECT x.v FROM cat2.sch.t AS x JOIN d.k AS y ON x.k = y.k"),
                       (("cat2",), "SELECT x.v FROM cat2.sch.t AS x")):  # one provider: dbx, not cat2
        assert await _run(ops, grant, sql) == [{"v": "ok"}], (grant, sql)
    # A pushdown names a catalogued table only to the provider that owns it, never shortened.
    fed = ops.engine.federated_executor
    with pytest.raises(AccessRefusal, match="not a table of cat2"):
        fed._pushdown_table(to_table("cat2.sch.t"), "cat2", "databricks")


def _bare_and_full_backing(catalog: str, schema: str) -> DuckDBAdapter:
    """`catalog.schema.t` ('ok') and a bare `u` ('u') are catalogued; the session default's
    `schema.u` ('TopSecret') is not."""
    back = _twin_backing(catalog, schema)
    back.execute_ddl(f"CREATE TABLE u (k INT, v VARCHAR); INSERT INTO u VALUES (1, 'u');"
                     f"CREATE TABLE {schema}.u (k INT, v VARCHAR); INSERT INTO {schema}.u VALUES (1, 'TopSecret')")
    return back


@pytest.mark.parametrize("adapter,catalog,schema", [(DatabricksUnityAdapter, "cat2", "sch"),
                                                    (SnowflakeCortexAdapter, "DB2", "PUBLIC")])
async def test_an_over_qualified_reference_reads_the_stored_table_not_a_session_default(adapter, catalog, schema) -> None:
    # The bare stored `u` is the backing's `main.u`: `main.u` runs as `u`, while `sch.u` names
    # another table (`sch.u`, uncatalogued) and is refused, never read as `u` or as `sch.u`.
    remote = adapter(provider_id="r", local_backing=_bare_and_full_backing(catalog, schema))
    ops = _unbound([remote], [(f"{catalog}.{schema}.t", "r"), ("u", "r")])
    for grant in ((schema, catalog, "main", "u"), (schema, "main", "u"), ("*",)):
        assert await _run(ops, grant, f"SELECT x.v FROM {schema}.u AS x") == (
            f"BLOCKED: [UNKNOWN_TABLE] '{schema}.u' is not a known table in the ontology."), grant
        assert await _run(ops, grant, "SELECT x.v FROM main.u AS x") == [{"v": "u"}], grant
        assert await _run(ops, grant, "SELECT x.v FROM u AS x") == [{"v": "u"}], grant  # control


async def _harvested_unbound(*adapters) -> NL2SQLOperations:
    """`_unbound` over an ontology the harvest built with another registry."""
    reg = ProviderRegistry()
    for i, a in enumerate(adapters):
        reg.register(a, is_default=i == 0)
    onto = await AutoOntologyInducer(reg).induce()
    fresh = ProviderRegistry()
    for i, a in enumerate(adapters):
        fresh.register(a, is_default=i == 0)
    return NL2SQLOperations(EnterpriseNL2SQLAgentEngine(registry=fresh, ontology=onto, model=OntologyAwareDeterministicLlm()))


def test_detected_provider_is_the_owner_not_one_named_like_the_catalog() -> None:
    g = EnterpriseOntologyGraph()
    g.upsert_asset(PhysicalAssetNode(asset_fqn="cat2.sch.t", provider_id="db"))
    reg = ProviderRegistry()
    reg.register(DuckDBAdapter(provider_id="cat2"), is_default=True)
    reg.register(DuckDBAdapter(provider_id="db"))
    assert FederatedQueryExecutor(reg, g).detect_providers_in_sql("SELECT * FROM cat2.sch.t", "duckdb") == {
        "cat2.sch.t": "db"}


def test_a_library_built_ontology_matches_names_by_the_registrys_dialects() -> None:
    # No `provider_dialect` (not harvested, no engine): names follow each provider's registered
    # dialect, not the SQL's. On Snowflake `PUBLIC.T` is not the stored quoted `"t"`.
    g = EnterpriseOntologyGraph()
    g.upsert_asset(PhysicalAssetNode(asset_fqn='DB2.PUBLIC."t"', provider_id="sf"))
    reg = ProviderRegistry()
    reg.register(SnowflakeCortexAdapter(provider_id="sf"), is_default=True)
    assert g.provider_dialect is None
    fed = FederatedQueryExecutor(reg, g)
    assert fed.pin_sql("SELECT * FROM PUBLIC.T", "duckdb")[0] == "SELECT * FROM PUBLIC.T"  # unknown there
    assert fed.pin_sql('SELECT * FROM PUBLIC."t"', "duckdb")[0] == 'SELECT * FROM DB2.PUBLIC."t"'


@pg_only
async def test_an_unbound_quoted_table_and_its_folded_twin_are_two_pushdowns() -> None:
    # A library-built engine over Postgres: `"Docs"` and `docs` are two tables, pushed down apart.
    import asyncpg

    s = f"pinq_{int(time.time())}_{RUN}k"
    c = await asyncpg.connect(ADMIN)
    try:
        await _drop_stale_schemas(c, "pinq")
        await c.execute(f'CREATE SCHEMA {s}; CREATE TABLE {s}."Docs" (k int, v text); INSERT INTO {s}."Docs" VALUES (1, \'ok\');'
                        f"CREATE TABLE {s}.docs (k int, v text); INSERT INTO {s}.docs VALUES (1, 'other');"
                        f"GRANT USAGE ON SCHEMA {s} TO nl2sql_reader; GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO nl2sql_reader;")
        duck = DuckDBAdapter(provider_id="duck")
        duck.execute_ddl("CREATE TABLE u (k INT); INSERT INTO u VALUES (1)")
        ops = await _harvested_unbound(duck, PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s,)))
        sql = f'SELECT x.v AS a, y.v AS b FROM {s}."Docs" AS x JOIN {s}.docs AS y ON x.k = y.k JOIN u ON x.k = u.k'
        assert await _run(ops, (s, "u"), sql) == [{"a": "ok", "b": "other"}]
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        await c.close()


async def test_a_value_probe_and_drift_healing_run_on_the_tables_owner() -> None:
    from adk_nl2sql.learning.flywheel import SleepTimeFlywheel
    from adk_nl2sql.learning.generalizability import GeneralizabilityEngine
    from adk_nl2sql.learning.memory_service import SharedLearningMemoryService
    a, b = DuckDBAdapter(provider_id="a"), DuckDBAdapter(provider_id="b")  # a is the default
    a.execute_ddl("CREATE TABLE u (k INT)")
    b.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.orders (id INT, region VARCHAR, amount DOUBLE);"
                  "INSERT INTO s.orders VALUES (1, 'EMEA', 2.0)")
    ops = await _harvested_unbound(a, b)
    steward = AuthPrincipal(user_id="st", tenant_id="t", allowed_catalogs=("*",), roles=("data_steward",))
    assert (await ops.add_value_synonym(steward, "europe", "s.orders", "region", "EMEA"))["alias"] == "europe"
    gen = GeneralizabilityEngine(ops.engine.ontology)
    mem = SharedLearningMemoryService(gen)
    await mem.ingest_artifacts(gen.classify_and_extract_learnings(
        question="total order amount", principal=ALL, verified_sql="SELECT SUM(amount) FROM s.orders", dialect="duckdb"))
    b.execute_ddl("ALTER TABLE s.orders RENAME COLUMN amount TO gross")
    report = await SleepTimeFlywheel(ops.engine.ontology, mem, ops.engine.registry).handle_schema_drift(
        asset_fqn="s.orders", old_column="amount", new_column="gross")
    assert report.healed_ids and not report.invalidated_ids, report


# --- every gate refuses a reference the engine would complete from its session defaults ---

async def test_the_gate_runs_only_stored_names() -> None:
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.t (k INT); CREATE TABLE t (k INT); CREATE TABLE u (k INT)")
    d.known_tables = {("s", "t"), ("u",)}  # `t` (main) is not catalogued
    # Shorter, longer or uncatalogued: the engine, not the check, would pick the table (even for `*`).
    for sql, bad in (("SELECT k FROM t", "t"), ("SELECT k FROM u JOIN t ON u.k = t.k", "t"),
                     ("SELECT k FROM main.u", "main.u"), ("SELECT k FROM memory.s.t", "memory.s.t")):
        with pytest.raises(AccessRefusal, match=rf"\['{bad}'\], which is not a stored table name"):
            d.check_engine_sql(d.engine_sql(sql), ALL)
    for sql in ("SELECT k FROM s.t", "SELECT k FROM u"):
        d.check_engine_sql(d.engine_sql(sql), ALL)


def test_a_native_snowflake_gate_refuses_short_names_under_its_own_fold() -> None:
    # No backing: the gate folds as Snowflake does, and one or two missing qualifiers are refused.
    sf = SnowflakeCortexAdapter(provider_id="sf")
    _engine_with(sf, "DB2.PUBLIC.T")  # sets sf.known_tables
    for sql in ("SELECT v FROM PUBLIC.T", "SELECT v FROM T", "SELECT v FROM public.t"):
        with pytest.raises(AccessRefusal, match="not a stored table name"):
            sf.check_engine_sql(sf.engine_sql(sql), ALL)
    sf.check_engine_sql(sf.engine_sql("SELECT v FROM DB2.PUBLIC.T"), ALL)  # control


async def test_execution_refuses_more_than_one_statement() -> None:
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE TABLE u (k INT); CREATE SCHEMA s; CREATE TABLE s.secret (v VARCHAR)")
    ops = await _ops(d)
    with pytest.raises(ValueError, match="exactly one"):
        await ops.engine.federated_executor.execute_federated_sql(
            "SELECT k FROM u; SELECT v FROM s.secret", AuthPrincipal(user_id="n", allowed_catalogs=("u",)),
            source_dialect="duckdb")


async def test_a_name_made_ambiguous_after_the_check_is_refused_not_guessed() -> None:
    # The guardrail checked `PUBLIC.T` as DB2.PUBLIC.T; a refresh then adds DB3.PUBLIC.T, so the pin
    # finds two tables and leaves the name short: execution refuses it instead of letting the
    # engine pick its current database.
    sf = SnowflakeCortexAdapter(provider_id="sf", local_backing=_twin_backing("DB2", "PUBLIC"))
    engine = _engine_with(sf, "DB2.PUBLIC.T")
    p = AuthPrincipal(user_id="n", allowed_catalogs=("PUBLIC", "DB2"))
    assert not DeterministicSqlAstLinter(engine.ontology, provider_dialect=engine.registry.dialect_of).lint(
        "SELECT v FROM PUBLIC.T", p, dialect="snowflake")
    engine.ontology.upsert_asset(PhysicalAssetNode(asset_fqn="DB3.PUBLIC.T", provider_id="sf"))  # the refresh
    with pytest.raises(AccessRefusal, match="not a stored table name"):
        await engine.federated_executor.execute_federated_sql("SELECT v FROM PUBLIC.T", p, source_dialect="snowflake")


async def test_drift_healing_dry_runs_a_short_name_as_its_stored_table() -> None:
    # A learning wrote `orders` for the stored `s.orders`; healing a renamed column plans it pinned.
    from adk_nl2sql.learning.flywheel import SleepTimeFlywheel
    from adk_nl2sql.learning.generalizability import GeneralizabilityEngine
    from adk_nl2sql.learning.memory_service import SharedLearningMemoryService
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.orders (id INT, amount DOUBLE)")
    engine = (await _ops(d)).engine  # sets d.known_tables
    gen = GeneralizabilityEngine(engine.ontology)
    mem = SharedLearningMemoryService(gen)
    await mem.ingest_artifacts(gen.classify_and_extract_learnings(
        question="total order amount", principal=ALL, verified_sql="SELECT SUM(amount) FROM orders", dialect="duckdb"))
    d.execute_ddl("ALTER TABLE s.orders RENAME COLUMN amount TO gross")
    report = await SleepTimeFlywheel(engine.ontology, mem, engine.registry).handle_schema_drift(
        asset_fqn="s.orders", old_column="amount", new_column="gross")
    assert report.healed_ids and not report.invalidated_ids, report


# --- the guardrail's dry run plans the text execution runs ---

def _scripted(engine, first: str, repaired: str) -> None:
    """The model sends `first`, then `repaired` after any result that is not OK."""
    def policy(_req, _sys, results):
        if results and results[-1].get("status") == "OK":
            return make_text_response("done")
        if len(results) >= 3:
            return make_text_response("gave up")
        return make_function_call_response("execute_verified_sql", sql=repaired if results else first)
    engine._model.custom_policy = policy


async def test_sql_the_dry_run_cannot_write_is_repaired_not_a_server_error(caplog) -> None:
    # sqlglot parses DuckDB `DATETIME(d)` but cannot write it; pinning `ev` to `s.ev` re-writes it.
    from adk_nl2sql.server import create_app
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.ev (d DATE); INSERT INTO s.ev VALUES ('2024-01-02')")
    ops = await _ops(d)
    seen: list = []
    _scripted(ops.engine, "SELECT DATETIME(d) AS x FROM ev", "SELECT CAST(d AS TIMESTAMP) AS x FROM ev")
    policy = ops.engine._model.custom_policy
    ops.engine._model.custom_policy = lambda req, sys, res: (seen.extend(res), policy(req, sys, res))[1]
    fed, gated = ops.engine.federated_executor, []
    gate = fed.deny_unapproved_reads
    fed.deny_unapproved_reads = lambda sql, *a: (gated.append(sql), gate(sql, *a))[1]
    r = await ops.ask(ALL, "when was the first event", disable_tier0_cache=True)
    assert r.rows and r.sql == "SELECT CAST(d AS TIMESTAMP) AS x FROM ev", r
    # Blocked at the shared render step: the unpinned text never reaches a gate or the engine.
    first = next(x for x in seen if x.get("status") != "OK")
    assert first["status"] == "BLOCKED_BY_AST_GUARDRAIL" and first["error"].startswith("[SQL_RENDER_ERROR]"), first
    assert gated and not [g for g in gated if "DATETIME" in g.upper()], gated
    # Not a refusal, so the block is logged with the error's type (a code bug never hides as a repair).
    assert any("guardrail blocked on" in m and "Error" in m for m in caplog.messages), caplog.messages
    app = create_app(ops.engine, api_keys={"k": ALL})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        resp = await c.post("/v1/ask", json={"question": "first event, over http", "disable_tier0_cache": True},
                            headers={"Authorization": "Bearer k"})
    assert resp.status_code == 200 and resp.json()["rows"], resp.text


async def test_a_gate_error_that_is_not_a_refusal_is_logged(caplog) -> None:
    # The second guardrail step (the execution gate) logs a non-refusal error too, then repairs.
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE TABLE ev (k INT); INSERT INTO ev VALUES (1)")
    ops = await _ops(d)
    _scripted(ops.engine, "SELECT k FROM ev", "SELECT k AS x FROM ev")
    fed, calls = ops.engine.federated_executor, []
    gate = fed.deny_unapproved_reads

    def buggy(sql, *a):
        calls.append(sql)
        if len(calls) == 1:
            raise RuntimeError("gate bug")
        return gate(sql, *a)
    fed.deny_unapproved_reads = buggy
    r = await ops.ask(ALL, "first k", disable_tier0_cache=True)
    assert r.rows, r
    assert any("guardrail blocked on RuntimeError: gate bug" in m for m in caplog.messages), caplog.messages


async def test_the_guardrail_dry_runs_on_the_tables_own_provider() -> None:
    a, b = DuckDBAdapter(provider_id="a"), DuckDBAdapter(provider_id="b")  # the table is only on b
    a.execute_ddl("CREATE TABLE u (k INT)")
    b.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.t (v VARCHAR); INSERT INTO s.t VALUES ('ok')")
    ops = await _ops(a, b)
    _scripted(ops.engine, "SELECT v FROM s.t", "SELECT v FROM s.t")
    assert (await ops.ask(ALL, "the t values", disable_tier0_cache=True)).rows == [{"v": "ok"}]


@pg_only
async def test_real_postgres_dry_run_plans_the_checked_table_not_a_later_twin() -> None:
    # Table t is harvested in schema s; a public twin without column v appears later, first on
    # the reader's search_path. The dry run plans s.t: the query is answered, and no refusal
    # names the twin's columns.
    import asyncpg
    s, t = f"pindry_{int(time.time())}_{RUN}", f"pindrysales_{int(time.time())}_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await _drop_stale_schemas(c, "pindry")
        await _drop_stale_tables(c, "pindrysales")
        await c.execute(f"CREATE SCHEMA {s}; CREATE TABLE {s}.{t} (v text); INSERT INTO {s}.{t} VALUES ('ok');"
                        f"GRANT USAGE ON SCHEMA {s} TO nl2sql_reader; GRANT SELECT ON {s}.{t} TO nl2sql_reader;")
        ops = await _ops(PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s,)))
        await c.execute(f"CREATE TABLE public.{t} (twin_only text); INSERT INTO public.{t} VALUES ('TopSecret');"
                        f"GRANT SELECT ON public.{t} TO nl2sql_reader;")
        seen: list = []
        _scripted(ops.engine, f"SELECT v FROM {t}", f"SELECT v FROM {t}")
        policy = ops.engine._model.custom_policy
        ops.engine._model.custom_policy = lambda req, sys, res: (seen.extend(res), policy(req, sys, res))[1]
        r = await ops.ask(ALL, "sales values", disable_tier0_cache=True)
        assert r.rows == [{"v": "ok"}], (r, seen)
        assert "BLOCKED_BY_COST_GATE" not in repr(seen) and "twin_only" not in repr(seen)
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE; DROP TABLE IF EXISTS public.{t}")
        await c.close()


async def test_the_gate_judges_a_one_part_name_by_its_own_providers_tables() -> None:
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.x (v VARCHAR)")
    e = DuckDBAdapter(provider_id="e")
    e.execute_ddl("CREATE TABLE t (v VARCHAR)")
    f = DuckDBAdapter(provider_id="f")  # no tables at all
    await _ops(d, e, f)  # sets each adapter's known_tables
    for a in (d, f):  # created after the catalog was read: uncatalogued there
        a.execute_ddl("CREATE TABLE t (v VARCHAR); INSERT INTO t VALUES ('TopSecret')")
    p = AuthPrincipal(user_id="n", allowed_catalogs=("t",))
    for a in (d, f):
        with pytest.raises(AccessRefusal, match="RBAC_ACCESS_DENIED"):
            await a.execute_arrow(a.engine_sql("SELECT v FROM t"), p)
    assert (await e.execute_arrow(e.engine_sql("SELECT v FROM t"), p)).num_rows == 0  # control: e's own t




# --- a qualifier the stored name lacks: only the owner engine's own default is dropped ---

def _unknown(name: str) -> str:
    return f"BLOCKED: [UNKNOWN_TABLE] '{name}' is not a known table in the ontology."


async def test_an_extra_qualifier_names_the_stored_table_only_when_the_engine_would_complete_it() -> None:
    # Stored bare `orders` is DuckDB's memory.main.orders. A schema made after the harvest and an
    # attached database each hold another `orders`: naming them is refused, never answered from main.
    d = DuckDBAdapter(provider_id="d", allow_external_access=True)
    d.execute_ddl("CREATE TABLE orders (v VARCHAR); INSERT INTO orders VALUES ('MAIN')")
    ops = await _ops(d)
    d.execute_ddl("CREATE SCHEMA staging; CREATE TABLE staging.orders (v VARCHAR); INSERT INTO staging.orders VALUES ('STAGING');"
                  "ATTACH ':memory:' AS ext; CREATE TABLE ext.main.orders (v VARCHAR); INSERT INTO ext.main.orders VALUES ('EXT')")
    for written in ("orders", "main.orders", "memory.main.orders", "memory.orders", "d.orders"):  # d: owner id
        assert await _run(ops, ("*",), f"SELECT v FROM {written}") == [{"v": "MAIN"}], written
    for written in ("staging.orders", "ext.orders", "ext.main.orders", "nosuch.orders", "other.main.orders"):
        assert await _run(ops, ("*",), f"SELECT v FROM {written}") == _unknown(written), written
    issue, = ops.engine.linter.lint("SELECT v FROM staging.orders", ALL, dialect="duckdb")
    assert issue.repair_hint.startswith("Did you mean orders?")


async def test_a_schema_qualified_name_with_its_catalog_is_not_also_the_bare_twin() -> None:
    # Both main `t` and `s.t` stored: `memory.s.t` names only `s.t` (memory.main.t is not it).
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE SCHEMA s; CREATE TABLE s.t (v VARCHAR); INSERT INTO s.t VALUES ('S_T');"
                  "CREATE TABLE t (v VARCHAR); INSERT INTO t VALUES ('MAIN_T')")
    ops = await _ops(d)
    assert await _run(ops, ("*",), "SELECT v FROM memory.s.t") == [{"v": "S_T"}]
    assert await _run(ops, ("*",), "SELECT v FROM main.t") == [{"v": "MAIN_T"}]
    assert await _run(ops, ("*",), "SELECT v FROM x.s.t") == _unknown("x.s.t")


async def test_a_provider_id_prefix_never_names_another_providers_table() -> None:
    # a and b both hold `orders`; the ontology keeps one owner. The owner's id routes to its table;
    # the other provider's id names that provider's uncatalogued twin: refused, never the owner's.
    a, b = DuckDBAdapter(provider_id="a"), DuckDBAdapter(provider_id="b")
    a.execute_ddl("CREATE TABLE orders (id INT, amt DOUBLE); INSERT INTO orders VALUES (1, 2.5), (2, 4.0)")
    b.execute_ddl("CREATE TABLE orders (id INT, amt DOUBLE); INSERT INTO orders VALUES (7, 70.0)")
    ops = await _ops(a, b)
    owner = ops.engine.ontology.assets["orders"].provider_id
    other = "a" if owner == "b" else "b"
    total = {"a": 6.5, "b": 70.0}[owner]
    for written in ("orders", f"{owner}.orders", f"{owner}.main.orders"):
        assert await _run(ops, ("*",), f"SELECT SUM(amt) AS s FROM {written}") == [{"s": total}], written
    for written in (f"{other}.orders", f"{other}.main.orders"):
        assert await _run(ops, ("*",), f"SELECT SUM(amt) AS s FROM {written}") == _unknown(written), written


@pytest.mark.parametrize("adapter,stored,ok,refused", [
    (DatabricksUnityAdapter, "sch.t", ["sch.t", "main.sch.t"], ["cat9.sch.t", "memory.sch.t"]),  # default_catalog main
    (SnowflakeCortexAdapter, "sch.t", ["sch.t", "FINANCE_PROD.sch.t"], ["cat9.sch.t"]),  # the configured database
])
async def test_a_library_built_name_drops_only_the_providers_own_catalog(adapter, stored, ok, refused) -> None:
    back = DuckDBAdapter(provider_id="back", allow_external_access=True)
    back.execute_ddl("CREATE SCHEMA sch; CREATE TABLE sch.t (v VARCHAR); INSERT INTO sch.t VALUES ('CUR');"
                     "ATTACH ':memory:' AS cat9; CREATE SCHEMA cat9.sch; CREATE TABLE cat9.sch.t (v VARCHAR);"
                     "INSERT INTO cat9.sch.t VALUES ('CAT9')")
    ops = _unbound([adapter(provider_id="r", local_backing=back)], [(stored, "r")])
    for written in ok:
        assert await _run(ops, ("*",), f"SELECT v FROM {written}") == [{"v": "CUR"}], written
    for written in refused:
        assert await _run(ops, ("*",), f"SELECT v FROM {written}") == _unknown(written), written


@pg_only
async def test_real_postgres_drops_only_its_own_database_and_schema() -> None:
    # Harvested `s.t` (database warehouse): `warehouse.s.t` runs as `s.t`; another database is
    # refused. A library-built bare `u` (the session's public.u): `public.u` and
    # `warehouse.public.u` run as `u`; `o.u` names another table and is refused.
    import asyncpg
    s, o = f"pindef_{int(time.time())}_{RUN}", f"pindefo_{int(time.time())}_{RUN}"
    u = f"pindefu_{int(time.time())}_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await _drop_stale_schemas(c, "pindef")
        await _drop_stale_tables(c, "pindefu")
        await c.execute(f"CREATE SCHEMA {s}; CREATE TABLE {s}.t (v text); INSERT INTO {s}.t VALUES ('S_T');"
                        f"CREATE SCHEMA {o}; CREATE TABLE {o}.{u} (v text); INSERT INTO {o}.{u} VALUES ('O_U');"
                        f"CREATE TABLE public.{u} (v text); INSERT INTO public.{u} VALUES ('PUBLIC_U')")
        ops = await _ops(PostgresRlsAdapter(provider_id="pg", dsn=ADMIN, schemas=(s,)))
        for written in (f"{s}.t", f"warehouse.{s}.t"):
            assert await _run(ops, ("*",), f"SELECT v FROM {written}") == [{"v": "S_T"}], written
        for written in (f"nl2sql_memory.{s}.t", f"otherdb.{s}.t"):
            assert await _run(ops, ("*",), f"SELECT v FROM {written}") == _unknown(written), written
        lib = _unbound([PostgresRlsAdapter(provider_id="pg", dsn=ADMIN)], [(u, "pg")])
        for written in (u, f"public.{u}", f"warehouse.public.{u}"):
            assert await _run(lib, ("*",), f"SELECT v FROM {written}") == [{"v": "PUBLIC_U"}], written
        assert await _run(lib, ("*",), f"SELECT v FROM {o}.{u}") == _unknown(f"{o}.{u}")
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE; DROP SCHEMA IF EXISTS {o} CASCADE;"
                        f"DROP TABLE IF EXISTS public.{u}")
        await c.close()


SPIDER_DEV = Path(__file__).resolve().parents[1] / "benchmarks" / ".cache" / "spider_dev"


@pytest.mark.skipif(not (SPIDER_DEV / "database" / "concert_singer" / "concert_singer.sqlite").exists(),
                    reason="Spider concert_singer DB not cached")
async def test_benchmark_gold_sql_never_needs_a_qualifier_dropped() -> None:
    # Gold SQL names tables as stored, so the stricter extra-qualifier rule costs it nothing.
    import json
    d = DuckDBAdapter(provider_id="d")
    d.load_sqlite_database(str(SPIDER_DEV / "database" / "concert_singer" / "concert_singer.sqlite"))
    ops = await _ops(d)
    gold = [x["query"] for x in json.loads((SPIDER_DEV / "dev.json").read_text(encoding="utf-8"))
            if x["db_id"] == "concert_singer"]
    assert gold
    fed = ops.engine.federated_executor
    for q in gold:
        for _, name, _ in fed.prepare(q, "sqlite")[2]:
            assert any(name == a.asset_fqn for a in ops.engine.ontology.assets.values()), (q, name)
        assert not [i for i in ops.engine.linter.lint(q, ALL, dialect="sqlite") if i.code == "UNKNOWN_TABLE"], q
