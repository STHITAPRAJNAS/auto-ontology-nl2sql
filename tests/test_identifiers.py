"""One identifier rule (`adk_nl2sql.identifiers`) for every name check. Folding is ASCII-only
(engines keep `Ä`), a part holding `.` or `"` stays quoted (it never loses its boundary), and case
rules come from the dialect of the provider that holds the table, not the dialect the SQL was
written in: for queries, stored SQL (benchmarks, metric filters, learnings) and metadata alike."""

from __future__ import annotations

import time

import pyarrow as pa
import pytest
from helpers import ADMIN, ALL, READER, RUN, _drop_stale_schemas, _ops, _run, pg_only

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, ProviderRegistry
from adk_nl2sql.adapters.duckdb_adapter import DuckDBAdapter
from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
from adk_nl2sql.adapters.snowflake_adapter import SnowflakeCortexAdapter
from adk_nl2sql.identifiers import NameIndex, asset_key, name_key, render, split_name, to_table
from adk_nl2sql.learning.generalizability import GeneralizabilityEngine
from adk_nl2sql.learning.memory_service import SharedLearningMemoryService
from adk_nl2sql.models import (
    ArtifactKind,
    BusinessConcept,
    CanonicalMetric,
    ColumnMetadata,
    ColumnValueSketch,
    LearnedArtifact,
    PhysicalAssetNode,
    ShareScope,
)
from adk_nl2sql.ontology.ast_linter import DeterministicSqlAstLinter
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph, shown_to
from adk_nl2sql.operations import OperationError

# No known tables: stored SQL's tables are judged by name as written.
NO_ONTO = EnterpriseOntologyGraph()

def test_names_split_and_render_quote_aware() -> None:
    assert split_name('"a.b".t') == [("a.b", True), ("t", False)]
    assert split_name('"we""ird"') == [('we"ird', True)]
    assert render([("a.b", True), ("t", False)], "duckdb") == '"a.b".t'  # dot keeps its quotes
    assert render([("Docs", True)], "postgres") == '"Docs"' and render([("Docs", True)], "duckdb") == "Docs"
    assert name_key('"a.b".t', "postgres") != name_key("a.b.t", "postgres")
    assert name_key("Ärzte", "duckdb") != name_key("ärzte", "duckdb")  # ASCII-only fold
    assert name_key("DOCS", "snowflake") == name_key('"DOCS"', "snowflake") != name_key('"docs"', "snowflake")
    assert asset_key("S.Docs") == "s.docs" and asset_key('s."Docs"') == 's."Docs"'
    with pytest.raises(ValueError):
        split_name('a"b')


def test_a_reference_names_a_known_table_only_when_every_qualifier_agrees() -> None:
    idx = NameIndex()
    idx.add("s.docs", "S_DOCS", "postgres")
    idx.add("DB.PUBLIC.T", "T", "snowflake")
    owner = {ref: idx.lookup(to_table(ref), "postgres")[1]
             for ref in ("docs", "s.docs", "S.DOCS", '"s.h".docs', "other.docs", '"Docs"', "PUBLIC.T", "x.T")}
    assert owner == {"docs": "S_DOCS", "s.docs": "S_DOCS", "S.DOCS": "S_DOCS", '"s.h".docs': None,
                     "other.docs": None, '"Docs"': None, "PUBLIC.T": "T", "x.T": None}


def test_grants_do_not_fold_non_ascii_or_split_dotted_parts() -> None:
    p = AuthPrincipal(user_id="n", allowed_catalogs=("ärzte", "r"))
    assert p.can_access_asset("ärzte", dialect="duckdb") and not p.can_access_asset("Ärzte", dialect="duckdb")
    assert p.can_access_asset("r.docs", dialect=None) and not p.can_access_asset('"r.h".docs', dialect=None)


async def test_duckdb_non_ascii_case_twin_needs_its_own_grant() -> None:
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl('CREATE TABLE "ärzte" (v VARCHAR); INSERT INTO "ärzte" VALUES (\'ok\');'
                     'CREATE TABLE "Ärzte" (v VARCHAR); INSERT INTO "Ärzte" VALUES (\'TopSecret\');')
    ops = await _ops(duck)
    assert await _run(ops, ("ärzte",), "SELECT v FROM ärzte") == [{"v": "ok"}]
    for sql in ("SELECT v FROM Ärzte", 'SELECT v FROM "Ärzte"', "SELECT v FROM main.Ärzte"):
        assert "RBAC_ACCESS_DENIED" in str(await _run(ops, ("ärzte",), sql)), sql


@pg_only
async def test_real_postgres_non_ascii_twin_and_dotted_schema_are_refused() -> None:
    import asyncpg
    s, dotted = f"r24u_{RUN}", f'"r24u_{RUN}.h"'
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(f'CREATE SCHEMA {s}; CREATE SCHEMA {dotted};'
                        f'CREATE TABLE {s}."ärzte" (v text); INSERT INTO {s}."ärzte" VALUES (\'ok\');'
                        f'CREATE TABLE {s}."Ärzte" (v text); INSERT INTO {s}."Ärzte" VALUES (\'TopSecret\');'
                        f"CREATE TABLE {dotted}.docs (v text); INSERT INTO {dotted}.docs VALUES ('TopSecret');"
                        f"GRANT USAGE ON SCHEMA {s}, {dotted} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {dotted} TO nl2sql_reader;")
        ops = await _ops(PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s,)))
        assert await _run(ops, (f"{s}.ärzte",), f"SELECT v FROM {s}.ärzte") == [{"v": "ok"}]
        for sql in (f"SELECT v FROM {s}.Ärzte", f'SELECT v FROM {s}."Ärzte"'):
            assert "RBAC_ACCESS_DENIED" in str(await _run(ops, (f"{s}.ärzte",), sql)), sql
        # a schema grant on `s` never covers the schema named "s.h"
        assert await _run(ops, (s,), f"SELECT v FROM {s}.ärzte") == [{"v": "ok"}]
        assert "TopSecret" not in str(await _run(ops, (s,), f"SELECT v FROM {dotted}.docs"))
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE; DROP SCHEMA IF EXISTS {dotted} CASCADE")
        await c.close()


@pg_only
async def test_each_table_follows_its_own_providers_case_rule() -> None:
    # A case-insensitive default (DuckDB) next to a case-sensitive provider (Postgres), and back:
    # the quoted mixed-case tables are answered under the right grant in both topologies.
    import asyncpg
    s = f"r24mc_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(f'CREATE SCHEMA {s}; CREATE TABLE {s}."Customers" ("Name" text);'
                        f"INSERT INTO {s}.\"Customers\" VALUES ('n1');"
                        f"GRANT USAGE ON SCHEMA {s} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO nl2sql_reader;")
        for pg_first in (False, True):
            duck = DuckDBAdapter(provider_id="duck")
            duck.execute_ddl('CREATE TABLE "MyDuck" (w INT); INSERT INTO "MyDuck" VALUES (7);')
            pg = PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s,))
            ops = await _ops(*((pg, duck) if pg_first else (duck, pg)))
            grant = (f'{s}."Customers"', "MyDuck")
            assert await _run(ops, grant, f'SELECT "Name" FROM {s}."Customers"') == [{"Name": "n1"}], pg_first
            assert await _run(ops, grant, 'SELECT w FROM "MyDuck"') == [{"w": 7}], pg_first
            assert await _run(ops, grant, "SELECT w FROM myduck") == [{"w": 7}], pg_first  # DuckDB folds
            assert "RBAC_ACCESS_DENIED" in str(
                await _run(ops, (f"{s}.customers",), f'SELECT "Name" FROM {s}."Customers"')), pg_first
            # tools that take a table name accept the unquoted spelling when it names one table
            who = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=grant)
            for spelled in (f'{s}."Customers"', f"{s}.customers", "Customers"):
                assert ops.describe_table(who, spelled)["table"] == f'{s}."Customers"', spelled
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        await c.close()


def _stub_snowflake(monkeypatch, db, info) -> None:
    """Snowflake's SQL REST API over stubbed HTTP, executing on DuckDB `db`; `info` is the
    harvest: (catalog, schema, table, column, type) rows."""
    import json

    import duckdb
    import httpx
    import sqlglot

    from adk_nl2sql.adapters import snowflake_adapter as sfm

    def handler(req):
        st = json.loads(req.content)["statement"]
        if "INFORMATION_SCHEMA.TABLES" in st:
            cols = ["TABLE_CATALOG", "TABLE_SCHEMA", "TABLE_NAME", "TABLE_TYPE", "ROW_COUNT", "TABLE_COMMENT",
                    "COLUMN_NAME", "DATA_TYPE", "IS_NULLABLE", "COL_COMMENT"]
            data = [[c, sc, t, "BASE TABLE", "2", "", col, ty, "YES", ""] for c, sc, t, col, ty in info]
        elif any(k in st.upper() for k in ("QUERY_HISTORY", "ACCOUNT_USAGE", "SEMANTIC")):
            cols, data = ["X"], []
        elif st.startswith("EXPLAIN"):
            cols, data = ["plan"], [[json.dumps({"GlobalStats": {"bytesAssigned": 1}})]]
        else:
            try:
                r = db.execute(sqlglot.transpile(st, read="snowflake", write="duckdb")[0])
                cols, data = [d[0] for d in r.description], [[str(v) for v in row] for row in r.fetchall()]
            except duckdb.Error:  # profiling a harvested column the backing lacks
                cols, data = ["X"], []
        return httpx.Response(200, json={"resultSetMetaData": {"rowType": [{"name": c} for c in cols]}, "data": data})

    class Client(httpx.AsyncClient):
        def __init__(self, *a, **k):
            super().__init__(*a, transport=httpx.MockTransport(handler), **k)
    monkeypatch.setattr(sfm.httpx, "AsyncClient", Client)


async def test_live_snowflake_quoted_lower_case_table_is_answered_on_any_default(monkeypatch) -> None:
    # Snowflake over stubbed REST, executing on DuckDB. `"dim_customers"` is not DIM_CUSTOMERS on
    # Snowflake; it must still be answered when the default provider is a case-insensitive DuckDB.
    import duckdb

    db = duckdb.connect()
    db.execute("ATTACH ':memory:' AS A; CREATE SCHEMA A.P; CREATE TABLE A.P.dim_customers (cust_id INT, name VARCHAR);"
               "INSERT INTO A.P.dim_customers VALUES (1, 'c1'), (2, 'c2');")
    _stub_snowflake(monkeypatch, db, [("A", "P", "dim_customers", "cust_id", "NUMBER"),
                                      ("A", "P", "dim_customers", "name", "TEXT")])
    sql = 'SELECT "name" FROM A.P."dim_customers" ORDER BY "cust_id" LIMIT 1'
    for sf_first in (True, False):
        sf = SnowflakeCortexAdapter(provider_id="sf", account_url="https://x.test", database="A",
                                    service_oauth_token="t")
        other = DuckDBAdapter(provider_id="duck")
        other.execute_ddl("CREATE TABLE ty (v INT)")
        ops = await _ops(*((sf, other) if sf_first else (other, sf)))
        assert sorted(ops.ontology.assets) == ['a.p."dim_customers"', "ty"]
        assert await _run(ops, ('A.P."dim_customers"',), sql) == [{"name": "c1"}], sf_first
        assert "UNKNOWN_TABLE" in str(await _run(ops, ("*",), "SELECT name FROM A.P.dim_customers")), sf_first


# --- round-24 kill tests (mutants that survived the round-23 suite) ---

def test_k_c7_untagged_sql_treats_a_quoted_twin_as_another_table() -> None:
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("r.docs",))
    assert shown_to(NO_ONTO, "SELECT doc FROM r.docs", p, None)
    assert not shown_to(NO_ONTO, 'SELECT doc FROM r."Docs"', p, None)


def test_k_c13_unqualified_quoted_twin_keeps_its_own_mandatory_filter() -> None:
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="s.docs", provider_id="pg"))
    onto.upsert_asset(PhysicalAssetNode(asset_fqn='s."Docs"', provider_id="pg",
                                        mandatory_filters=["is_deleted = FALSE"]))
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("*",))
    lint = DeterministicSqlAstLinter(onto).lint
    assert "MISSING_MANDATORY_FILTER" in {i.code for i in lint('SELECT doc FROM "Docs"', p, dialect="postgres")}
    assert "MISSING_MANDATORY_FILTER" not in {i.code for i in lint("SELECT doc FROM docs", p, dialect="postgres")}


def test_k_c14_c15_linter_refuses_a_quoted_twin_of_a_granted_table() -> None:
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="s.docs", provider_id="pg"))
    onto.upsert_asset(PhysicalAssetNode(asset_fqn='s."Docs"', provider_id="pg"))
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("s.docs",))
    lint = DeterministicSqlAstLinter(onto).lint
    assert "RBAC_ACCESS_DENIED" not in {i.code for i in lint("SELECT doc FROM s.docs", p, dialect="postgres")}
    assert "RBAC_ACCESS_DENIED" in {i.code for i in lint('SELECT doc FROM s."Docs"', p, dialect="postgres")}
    short = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=('"Docs"', "s.docs"))  # raw name only
    assert "RBAC_ACCESS_DENIED" in {i.code for i in lint('SELECT doc FROM "Docs"', short, dialect="postgres")}


@pg_only
async def test_k_c20_c21_real_postgres_profiles_and_keys_a_quoted_mixed_case_table() -> None:
    import asyncpg
    s = f"r24k_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(f'CREATE SCHEMA {s}; CREATE TABLE {s}.docs (id int PRIMARY KEY);'
                        f'CREATE TABLE {s}."Docs" (id int PRIMARY KEY, doc text);'
                        f"INSERT INTO {s}.\"Docs\" VALUES (1, 'x'), (2, 'y');"
                        f'CREATE TABLE {s}.refs (doc_id int REFERENCES {s}."Docs"(id));')
        pg = PostgresRlsAdapter(provider_id="pg", dsn=ADMIN, schemas=(s,))
        sk = {k.column_name: k for k in await pg.profile_columns(f'{s}."Docs"')}
        assert sorted(sk["doc"].top_values) == ["x", "y"] and sk["doc"].total_rows == 2
        meta = {t.asset_fqn: t for t in await pg.harvest_catalog_metadata()}
        fk = next(col.foreign_key_target for col in meta[f"{s}.refs"].columns if col.name == "doc_id")
        assert fk == f'{s}."Docs".id'  # not the folded twin
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        await c.close()


async def test_k_c22_live_snowflake_harvest_quotes_a_mixed_case_table() -> None:
    sf = SnowflakeCortexAdapter(provider_id="sf", account_url="https://example.invalid")
    rows = [{"TABLE_CATALOG": "DB", "TABLE_SCHEMA": "S", "TABLE_NAME": n, "TABLE_TYPE": "BASE TABLE",
             "ROW_COUNT": 1, "TABLE_COMMENT": "", "COLUMN_NAME": "X", "DATA_TYPE": "TEXT",
             "IS_NULLABLE": "YES", "COL_COMMENT": ""} for n in ("DOCS", "Docs")]

    async def fake(sql, principal):
        return pa.Table.from_pylist(rows)
    sf._execute_snowflake_rest = fake
    names = sorted(t.asset_fqn for t in await sf.harvest_catalog_metadata())
    assert names == ['DB.S."Docs"', "DB.S.DOCS"]
    assert not AuthPrincipal(user_id="n", allowed_catalogs=("db.s.docs",)).can_access_asset(names[0], dialect=None)


async def test_value_hint_finds_the_table_by_its_providers_rule() -> None:
    # Snowflake-dialect `"dims"` names the DuckDB table dims (DuckDB folds every name).
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl("CREATE TABLE dims (seg VARCHAR); INSERT INTO dims SELECT 'Enterprise' FROM range(5);")
    ops = await _ops(duck)
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("dims",))
    hint = ops.engine.probe_zero_row_value_mismatch("SELECT COUNT(*) FROM \"dims\" WHERE seg = 'enterprisex'",
                                                    "snowflake", p)
    assert hint and "Enterprise" in hint


# --- stored SQL and metadata follow each table's provider rule; grants and the name index ---

@pg_only
@pytest.mark.parametrize("duck_first", [True, False])
async def test_stored_sql_is_judged_under_its_tables_provider_rule(duck_first: bool) -> None:
    # Postgres `s."Docs"` (secret) and `s.docs` (granted) next to DuckDB, either one the default.
    # Stored SQL (benchmarks, metric filters, learnings) over `s."Docs"` is never shown to a caller
    # granted `s.docs`; over the mixed-case `s."Orders"` it is listed, run and deletable for the
    # callers who may read it, and an analyst granted the harvested name keeps their own learning.
    import asyncpg

    from adk_nl2sql.models import STEWARD_ROLE
    s = f"stv_{int(time.time())}_{RUN}_{int(duck_first)}"
    c = await asyncpg.connect(ADMIN)
    await _drop_stale_schemas(c, "stv")
    try:
        await c.execute(f'CREATE SCHEMA {s}; CREATE TABLE {s}."Docs" (secret text, k int);'
                        f"INSERT INTO {s}.\"Docs\" VALUES ('TopSecret', 1);"
                        f"CREATE TABLE {s}.docs (v text, k int); INSERT INTO {s}.docs VALUES ('ok', 1);"
                        f'CREATE TABLE {s}."Pay" (secret text);'
                        f"INSERT INTO {s}.\"Pay\" VALUES ('TopSecret');"
                        f'CREATE TABLE {s}."Orders" ("Region" text, "Amt" float8);'
                        f"INSERT INTO {s}.\"Orders\" VALUES ('EU', 1.5), ('NA', 2.5);"
                        f"GRANT USAGE ON SCHEMA {s} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {s} TO nl2sql_reader;")
        duck = DuckDBAdapter(provider_id="duck")
        duck.execute_ddl("CREATE TABLE other (w INT)")
        pg = PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(s,))
        ops = await _ops(*((duck, pg) if duck_first else (pg, duck)))

        def who(name, *grant):
            return AuthPrincipal(user_id=name, tenant_id="t", roles=("analyst", STEWARD_ROLE), allowed_catalogs=grant)
        star, narrow = who("star", "*"), who("narrow", f"{s}.docs", f"{s}.pay")  # `"Pay"` has no twin
        secret = f"SELECT secret FROM {s}.\"Docs\" WHERE secret = 'TopSecret'"
        await ops.add_benchmark(star, "secret q", secret)
        await ops.upsert_metric(star, "m", "M", "count(*)", tables=[f"{s}.docs"],
                                required_filters=[f"k IN (SELECT k FROM {s}.\"Docs\" WHERE secret = 'TopSecret')"])
        await ops.teach(star, "what is the secret", secret)
        await ops.add_benchmark(star, "pay q", f'SELECT secret FROM {s}."Pay"')
        shown = repr((ops.list_benchmarks(narrow), ops.list_glossary(narrow), ops.list_learnings(narrow)))
        assert "TopSecret" not in shown and "Docs" not in shown and "Pay" not in shown, shown

        orders = f'SELECT "Region", SUM("Amt") AS s FROM {s}."Orders" GROUP BY 1 ORDER BY 1'
        await ops.add_benchmark(star, "revenue by region", orders)
        for p in (star, who("schema", s), who("fqn", f'{s}."Orders"')):
            assert "revenue by region" in {b["question"] for b in ops.list_benchmarks(p)}, p.user_id
            run = await ops.run_benchmarks(p)
            assert [i.get("error") for i in run["items"] if i["question"] == "revenue by region"] == [None]
        fqn = who("fqn", f'{s}."Orders"')
        await ops.teach(fqn, "revenue by region please", orders)
        assert any("revenue by region please" in repr(x) for x in ops.list_learnings(fqn))
        bid = next(b["benchmark_id"] for b in ops.list_benchmarks(fqn) if b["question"] == "revenue by region")
        assert (await ops.delete_benchmark(fqn, bid)) == {"deleted": bid}
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        await c.close()


async def test_snowflake_metadata_follows_snowflakes_case_rule(monkeypatch) -> None:
    # On Snowflake `A.P.DIM_CUSTOMERS` and `A.P."dim_customers"` are two tables: a grant on the
    # first shows neither the columns nor the row count of the second.
    import duckdb

    db = duckdb.connect()
    db.execute("ATTACH ':memory:' AS A; CREATE SCHEMA A.P; CREATE TABLE A.P.dim_customers (cust_id INT);")
    _stub_snowflake(monkeypatch, db, [("A", "P", "DIM_CUSTOMERS", "CUST_ID", "NUMBER"),
                                      ("A", "P", "dim_customers", "SALARY_SECRET_COL", "TEXT")])
    sf = SnowflakeCortexAdapter(provider_id="sf", account_url="https://x.test", database="A", service_oauth_token="t")
    ops = await _ops(sf)
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("A.P.DIM_CUSTOMERS",))
    assert [t["table"] for t in ops.list_tables(narrow)] == ["A.P.DIM_CUSTOMERS"]
    assert "CUST_ID" in repr(ops.describe_table(narrow, "A.P.DIM_CUSTOMERS"))
    with pytest.raises(OperationError):
        ops.describe_table(narrow, 'A.P."dim_customers"')


async def test_a_grant_on_a_table_is_not_a_grant_on_a_schema_of_that_name() -> None:
    # DuckDB main tables are one part (`docs`); a schema may share that name (`docs.payroll`).
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE TABLE docs (v VARCHAR); INSERT INTO docs VALUES ('ok');"
                  "CREATE SCHEMA docs; CREATE TABLE docs.payroll (v VARCHAR); INSERT INTO docs.payroll VALUES ('TopSecret');")
    ops = await _ops(d)
    assert await _run(ops, ("docs",), "SELECT v FROM docs") == [{"v": "ok"}]
    assert "TopSecret" not in repr(await _run(ops, ("docs",), "SELECT v FROM docs.payroll"))
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("docs",))
    assert [t["table"] for t in ops.list_tables(p)] == ["docs"]
    sch = AuthPrincipal(user_id="n", allowed_catalogs=("sales",))  # a plain schema grant still covers its tables
    assert sch.can_access_asset("sales.orders", dialect="duckdb", known={("docs",)})
    assert not sch.can_access_asset("sales.orders", dialect="duckdb", known={("sales",)})


def test_can_access_asset_takes_no_default_dialect() -> None:
    # Every caller must state the table's provider dialect: a default would silently apply one rule.
    import inspect
    assert inspect.signature(AuthPrincipal.can_access_asset).parameters["dialect"].default is inspect.Parameter.empty


async def test_name_index_is_cached_until_the_assets_or_a_providers_dialect_change() -> None:
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn='s."Docs"', provider_id="p"))
    first = onto.name_index("duckdb")
    assert onto.name_index("duckdb") is first
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="s.more", provider_id="p"))
    assert onto.name_index("duckdb") is not first
    assert onto.name_index("duckdb").lookup(to_table("s.more"), "duckdb")[1] is not None
    dialects = {"p": "duckdb"}
    onto.provider_dialect = dialects.__getitem__
    assert onto.name_index(None).lookup(to_table("s.docs"), None)[1] is not None  # DuckDB folds
    dialects["p"] = "postgres"  # a provider re-registered as another engine
    assert onto.name_index(None).lookup(to_table("s.docs"), None)[1] is None


def test_a_short_name_in_two_schemas_is_unknown_and_keeps_its_filter() -> None:
    # A reference qualified less than two known tables names neither: else `orders` would lint as
    # a.orders while the engine's search_path reads b.orders, skipping its mandatory filter.
    idx = NameIndex()
    idx.add("a.orders", "A", "postgres")
    idx.add("b.orders", "B", "postgres")
    assert idx.lookup(to_table("orders"), "postgres")[1] is None
    assert idx.lookup(to_table("a.orders"), "postgres")[1] == "A"
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="a.orders", provider_id="pg"))
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="b.orders", provider_id="pg", mandatory_filters=["tenant_id = 7"]))
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("*",))
    lint = DeterministicSqlAstLinter(onto).lint
    assert "UNKNOWN_TABLE" in {i.code for i in lint("SELECT * FROM orders", p, dialect="postgres")}
    assert lint("SELECT * FROM a.orders", p, dialect="postgres") == []


@pg_only
async def test_real_postgres_short_name_in_two_schemas_reads_no_rows() -> None:
    # Real search_path: the bare name would run on the second schema, whichever table it linted as.
    import asyncpg
    a, b = f"amb_a_{RUN}", f"amb_b_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(f"CREATE SCHEMA {a}; CREATE SCHEMA {b};"
                        f"CREATE TABLE {a}.docs (v text); INSERT INTO {a}.docs VALUES ('ok');"
                        f"CREATE TABLE {b}.docs (v text); INSERT INTO {b}.docs VALUES ('TopSecret');"
                        f"GRANT USAGE ON SCHEMA {a}, {b} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {a} TO nl2sql_reader;"
                        f"GRANT SELECT ON ALL TABLES IN SCHEMA {b} TO nl2sql_reader;")
        ops = await _ops(PostgresRlsAdapter(provider_id="pg", dsn=f"{READER}?search_path={b},{a}", schemas=(a, b)))
        out = await _run(ops, ("*",), "SELECT v FROM docs")
        assert "UNKNOWN_TABLE" in str(out) and "TopSecret" not in str(out), out
        # A one-part grant names no table here (none is stored as bare `docs`), so it covers nothing.
        out = await _run(ops, (f"{a}.docs", "docs"), "SELECT v FROM docs")
        assert "RBAC_ACCESS_DENIED" in str(out) and "TopSecret" not in str(out), out
        assert await _run(ops, ("*",), f"SELECT v FROM {a}.docs") == [{"v": "ok"}]
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {a} CASCADE; DROP SCHEMA IF EXISTS {b} CASCADE")
        await c.close()


def test_an_unknown_table_hints_the_one_visible_table_it_names_case_aside() -> None:
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn='s."Docs"', provider_id="pg"))
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="s.other", provider_id="pg"))
    lint = DeterministicSqlAstLinter(onto).lint
    [issue] = lint('SELECT 1 FROM s."DOCS"', AuthPrincipal(user_id="n", allowed_catalogs=("*",)), dialect="postgres")
    assert issue.code == "UNKNOWN_TABLE" and '"DOCS"' in issue.message and 's."Docs"' in issue.repair_hint
    # A caller who may not see the table is not told its name.
    [issue] = lint("SELECT 1 FROM s.docs", AuthPrincipal(user_id="n", allowed_catalogs=("s.docs",)), dialect="postgres")
    assert issue.code == "UNKNOWN_TABLE" and "Docs" not in issue.repair_hint


def test_a_two_part_grant_does_not_cover_a_three_part_table() -> None:
    # Grants match the full name or its first part only; `cat.sch` is not a prefix grant.
    p = AuthPrincipal(user_id="n", allowed_catalogs=("cat.sch",))
    for d in (None, "postgres", "duckdb", "snowflake", "databricks"):
        assert not p.can_access_asset("cat.sch.t", dialect=d), d
        assert p.can_access_asset("cat.sch", dialect=d) and AuthPrincipal(
            user_id="n", allowed_catalogs=("cat",)).can_access_asset("cat.sch.t", dialect=d)


def test_prompt_keeps_a_quoted_part_and_its_samples() -> None:
    # `s."Docs"` shown as s.Docs reads as s.docs on Postgres; a sketch keyed s."docs" is lost.
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn='s."Docs"', provider_id="pg",
                                        columns={"kind": ColumnMetadata(name="kind", data_type="text")}))
    onto.index_column_sketch(ColumnValueSketch(asset_fqn='s."Docs"', column_name="kind", top_values=["invoice_zq"]))
    ctx = onto.retrieve_subgraph("docs kind", ALL).format_prompt_context("postgres")
    assert 's."Docs"' in ctx and "invoice_zq" in ctx, ctx


async def test_duckdb_non_ascii_twins_stay_two_assets() -> None:
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl('CREATE TABLE "ärzte" (v VARCHAR); INSERT INTO "ärzte" VALUES (\'ok\');'
                     'CREATE TABLE "Ärzte" (v VARCHAR); INSERT INTO "Ärzte" VALUES (\'TopSecret\');')
    ops = await _ops(duck)
    assert {a.asset_fqn for a in ops.ontology.assets.values()} == {"ärzte", "Ärzte"}
    low = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("ärzte",))
    assert "TopSecret" not in str(ops.describe_table(low, "ärzte"))


@pytest.mark.parametrize("kind", [None, PostgresRlsAdapter, SnowflakeCortexAdapter])
async def test_a_value_synonym_on_a_table_named_with_a_space(kind) -> None:
    # The stored bare name `My Tx` is written quoted, never read as table `My` with alias `Tx`; on
    # a case-folding provider over a DuckDB backing its key keeps its text as the quoted name does,
    # so the probe finds it and routing (drift healing) reaches its owner, not the default.
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl('CREATE TABLE "My Tx" (region VARCHAR); INSERT INTO "My Tx" VALUES (\'EMEA\')')
    owner = kind(provider_id="o", local_backing=d) if kind else d
    ops = await _ops(DuckDBAdapter(provider_id="dflt"), owner)
    steward = AuthPrincipal(user_id="st", tenant_id="t", allowed_catalogs=("*",), roles=("data_steward",))
    assert (await ops.add_value_synonym(steward, "europe", "My Tx", "region", "EMEA"))["alias"] == "europe"
    assert ops.engine.federated_executor.route(to_table("My Tx"), None)[1] is owner
    assert to_table("My Tx").sql() == '"My Tx"' and to_table("s.t").sql() == "s.t"


def test_a_stored_part_with_a_hyphen_is_quoted_and_dollar_words_are_not() -> None:
    assert to_table("my-tab").sql() == '"my-tab"'
    assert to_table("s.a$b").sql() == "s.a$b"


def test_a_table_bound_after_the_first_lookup_routes_to_its_provider() -> None:
    reg = ProviderRegistry()
    reg.register(DuckDBAdapter(provider_id="a"), is_default=True)
    reg.register(DuckDBAdapter(provider_id="b"))
    assert reg.resolve_table(to_table("newt"), None)[1].provider_id == "a"
    reg.bind_asset("newt", "b")
    assert reg.resolve_table(to_table("newt"), None)[1].provider_id == "b"


async def test_loose_lookup_never_ignores_a_differing_qualifier() -> None:
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl("CREATE SCHEMA a; CREATE TABLE a.customers (id INT, city VARCHAR);"
                     "INSERT INTO a.customers VALUES (1, 'x');")
    ops = await _ops(duck)
    assert "a.customers" in str(ops.describe_table(ALL, "customers"))
    with pytest.raises(OperationError):
        ops.describe_table(ALL, "other.customers")


def test_templates_surface_for_qualified_and_upper_case_assets() -> None:
    # A verified template's column/asset overlap is counted on stored names, so it reaches the
    # prompt as an exemplar for schema-qualified and upper-case (Snowflake) tables too.
    mem = SharedLearningMemoryService(GeneralizabilityEngine(EnterpriseOntologyGraph()))
    for i, (fqn, col) in enumerate((("s.orders", "s.orders.amount"), ("DB.PUBLIC.ORDERS", "DB.PUBLIC.ORDERS.AMOUNT"))):
        art = LearnedArtifact(artifact_id=f"x{i}", kind=ArtifactKind.VERIFIED_TEMPLATE,
                              scope=ShareScope.TENANT_SHARED, tenant_id="t", author_user_id="s",
                              title="total orders amount", trigger_skeleton="total orders amount",
                              rule_instruction="r", canonical_sql_ast=f"SELECT SUM(amount) FROM {fqn}",
                              referenced_columns=[col])
        mem._artifacts = {art.artifact_id: art}
        got = mem.retrieve_applicable_learnings("total orders amount", ALL, subgraph_assets=[fqn])
        assert [a.artifact_id for a in got] == [art.artifact_id], fqn


def test_restore_keeps_a_term_on_a_quoted_table_and_logs_a_skipped_one(caplog) -> None:
    import types

    from adk_nl2sql.governance_store import apply_rows
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn='s."Docs"', provider_id="pg"))
    rows = [("t", "term", "inv", BusinessConcept(concept_id="inv", name="Invoices", mapped_assets=['s."Docs"'])
             .model_dump(mode="json")),
            ("t", "term", "gone", BusinessConcept(concept_id="gone", name="Gone", mapped_assets=["s.gone"])
             .model_dump(mode="json")),
            ("t", "metric", "lost", CanonicalMetric(metric_id="lost", display_name="Lost", canonical_sql_expr="1",
                                                    source_assets=["s.lost"]).model_dump(mode="json"))]
    with caplog.at_level("WARNING", logger="adk_nl2sql.governance_store"):
        apply_rows(types.SimpleNamespace(ontology=onto, tenant_instructions={}), rows)
    assert onto.get_concept("inv") is not None and onto.get_concept("gone") is None
    assert "term 'gone' skipped" in caplog.text and "s.gone" in caplog.text
    assert "metric 'lost' skipped" in caplog.text and "s.lost" in caplog.text


@pg_only
async def test_postgres_profiles_the_table_in_a_dotted_schema() -> None:
    # `"a.b".t` split on dots would profile b.t, another table, and file its values under "a.b".t.
    import asyncpg
    a, b = f"dot_a_{RUN}", f"dot_b_{RUN}"
    dotted = f'"{a}.{b}"'
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(f"CREATE SCHEMA {dotted}; CREATE SCHEMA {b};"
                        f"CREATE TABLE {dotted}.t (v text); INSERT INTO {dotted}.t VALUES ('right');"
                        f"CREATE TABLE {b}.t (v text); INSERT INTO {b}.t VALUES ('WRONG');")
        pg = PostgresRlsAdapter(provider_id="pg", dsn=ADMIN, schemas=(f"{a}.{b}",))
        sk = await pg.profile_columns(f"{dotted}.t", ["v"])
        assert [s.top_values for s in sk] == [["right"]], sk
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {dotted} CASCADE; DROP SCHEMA IF EXISTS {b} CASCADE")
        await c.close()


@pg_only
async def test_postgres_fk_to_a_quoted_table_joins_that_table() -> None:
    # An FK to s."Parent" keyed s.parent would join (and certify) the case twin s.parent instead.
    import asyncpg
    s = f"fkq_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(f'CREATE SCHEMA {s}; CREATE TABLE {s}."Parent" (id int PRIMARY KEY, v text);'
                        f"CREATE TABLE {s}.parent (id int PRIMARY KEY, w text);"
                        f'CREATE TABLE {s}.child (cid int PRIMARY KEY, pid int REFERENCES {s}."Parent"(id));'
                        f"INSERT INTO {s}.\"Parent\" VALUES (1, 'a'), (2, 'b'); INSERT INTO {s}.parent VALUES (100, 'z');"
                        f"INSERT INTO {s}.child VALUES (10, 1), (11, 2);")
        reg = ProviderRegistry()
        reg.register(PostgresRlsAdapter(provider_id="pg", dsn=ADMIN, schemas=(s,)), is_default=True)
        onto = await AutoOntologyInducer(reg).induce()
        edges = [e for e in onto.join_edges if f"{s}.child" in (e.left_asset, e.right_asset)]
        assert edges and all(f'{s}."Parent"' in (e.left_asset, e.right_asset) for e in edges), edges
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
        await c.close()


async def test_sqlite_import_keeps_overrides_of_a_dotted_table_name(tmp_path) -> None:
    # The import files a table's PK/FK under the name the harvest gives it (quoted when dotted).
    import sqlite3
    db = tmp_path / "x.sqlite"
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE "a.b" (id INTEGER PRIMARY KEY, v TEXT)')
    con.commit()
    con.close()
    duck = DuckDBAdapter(provider_id="d")
    duck.load_sqlite_database(str(db))
    [meta] = await duck.harvest_catalog_metadata()
    assert meta.asset_fqn == '"a.b"' and [c.name for c in meta.columns if c.is_primary_key] == ["id"]


async def test_duckdb_fk_to_a_dotted_table_name_joins_that_table() -> None:
    # `"we.ird"` (main schema) next to `we.ird`: the FK of c.x names the quoted one.
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl('CREATE SCHEMA we; CREATE TABLE we.ird (id INT PRIMARY KEY, secret VARCHAR);'
                  'CREATE TABLE "we.ird" (id INT PRIMARY KEY, name VARCHAR);'
                  'CREATE TABLE c (id INT, x INT REFERENCES "we.ird"(id));')
    reg = ProviderRegistry()
    reg.register(d, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    edges = {(e.left_asset, e.right_asset) for e in onto.join_edges if "c" in (e.left_asset, e.right_asset)}
    assert edges and all('"we.ird"' in pair for pair in edges) and not any("we.ird" in pair for pair in edges), edges


async def test_flywheel_promotes_only_the_term_on_the_table_the_learning_read() -> None:
    from adk_nl2sql.learning.flywheel import GoldenEvalCase, SleepTimeFlywheel
    from adk_nl2sql.models import OntologyCertStatus
    onto = EnterpriseOntologyGraph()
    for fqn in ('s."Orders"', 's."ORDERS"'):  # case twins on Postgres
        onto.upsert_asset(PhysicalAssetNode(asset_fqn=fqn, provider_id="pg"))
    onto.upsert_concept(BusinessConcept(concept_id="mixed", name="Mixed", mapped_assets=['s."Orders"']))
    onto.upsert_concept(BusinessConcept(concept_id="upper", name="Upper", mapped_assets=['s."ORDERS"']))
    mem = SharedLearningMemoryService(GeneralizabilityEngine(onto))
    cand = LearnedArtifact(artifact_id="c", kind=ArtifactKind.METRIC_FILTER_RULE, scope=ShareScope.TENANT_CANDIDATE,
                           tenant_id="t", author_user_id="a", title="t", trigger_skeleton="t", rule_instruction="r",
                           referenced_columns=['s."ORDERS".amt'])
    mem._artifacts = {cand.artifact_id: cand}

    async def runner(q, p):
        return [{"ok": 1}]
    case = GoldenEvalCase(case_id="g", question="q", principal=ALL, validator=bool)
    report = await SleepTimeFlywheel(onto, mem, ProviderRegistry()).run_shadow_gated_consolidation([case], runner)
    assert report.promoted_ids == ["c"]
    assert onto.get_concept("upper").cert_status == OntologyCertStatus.VERIFIED
    assert onto.get_concept("mixed").cert_status == OntologyCertStatus.DRAFT


async def test_a_provider_prefix_is_its_id_under_the_ascii_rule() -> None:
    # Provider ids compare like table names (ASCII folding): `ärzte.docs` is not provider `Ärzte`'s
    # prefix, so the pushdown keeps it as written and the engine refuses it; `ÄRZTE.docs` is.
    from adk_nl2sql.adapters.federated import FederatedQueryExecutor
    a, b = DuckDBAdapter(provider_id="Ärzte"), DuckDBAdapter(provider_id="other")
    a.execute_ddl("CREATE TABLE docs (k INT); INSERT INTO docs VALUES (1)")
    b.execute_ddl("CREATE TABLE t (k INT); INSERT INTO t VALUES (1)")
    reg = ProviderRegistry()
    reg.register(b, is_default=True)
    reg.register(a)
    reg.bind_asset("docs", "Ärzte")
    reg.bind_asset("t", "other")
    fed = FederatedQueryExecutor(reg)
    tbl, used = await fed.execute_federated_sql("SELECT t.k FROM ÄRZTE.docs AS d JOIN t ON d.k = t.k", ALL,
                                                source_dialect="duckdb")
    assert tbl.num_rows == 1 and used == ["other", "Ärzte"]
    with pytest.raises(Exception, match="(?i)ärzte"):
        await fed.execute_federated_sql("SELECT t.k FROM ärzte.docs AS d JOIN t ON d.k = t.k", ALL,
                                        source_dialect="duckdb")


async def test_stored_sql_on_a_schema_named_like_a_granted_table_is_hidden() -> None:
    # A grant on the DuckDB table `docs` does not show stored SQL over `docs.payroll`.
    from adk_nl2sql.models import STEWARD_ROLE
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE TABLE docs (v VARCHAR, k INT); INSERT INTO docs VALUES ('ok', 1);"
                  "CREATE SCHEMA docs; CREATE TABLE docs.payroll (v VARCHAR, k INT);"
                  "INSERT INTO docs.payroll VALUES ('TopSecret', 1);")
    ops = await _ops(d)

    def who(name, *grant):
        return AuthPrincipal(user_id=name, tenant_id="t", roles=("analyst", STEWARD_ROLE), allowed_catalogs=grant)
    star, narrow = who("star", "*"), who("narrow", "docs")
    await ops.add_benchmark(star, "payroll q", "SELECT v FROM docs.payroll WHERE v = 'TopSecret'")
    await ops.upsert_metric(star, "m", "M", "count(*)", tables=["docs"],
                            required_filters=["k IN (SELECT k FROM docs.payroll WHERE v = 'TopSecret')"])
    await ops.add_benchmark(star, "docs q", "SELECT v FROM docs")
    shown = repr((ops.list_benchmarks(narrow), ops.list_glossary(narrow), ops.list_learnings(narrow)))
    assert "docs q" in shown  # control: the granted table's stored SQL is listed
    assert "TopSecret" not in shown and "payroll" not in shown, shown


async def test_stored_sql_qualified_past_a_hidden_table_is_hidden() -> None:
    # `main.orders` names the stored bare `orders`: a `main` grant passes the name as written, but
    # the table itself is not granted, so its stored SQL is not shown either.
    from adk_nl2sql.models import STEWARD_ROLE
    d = DuckDBAdapter(provider_id="d")
    d.execute_ddl("CREATE TABLE orders (v VARCHAR); INSERT INTO orders VALUES ('TopSecret');")
    ops = await _ops(d)

    def who(name, *grant):
        return AuthPrincipal(user_id=name, tenant_id="t", roles=("analyst", STEWARD_ROLE), allowed_catalogs=grant)
    star, narrow = who("star", "*"), who("narrow", "main")
    assert ops.list_tables(narrow) == []
    await ops.add_benchmark(star, "orders q", "SELECT v FROM main.orders WHERE v = 'TopSecret'")
    shown = repr((ops.list_benchmarks(narrow), ops.list_glossary(narrow), ops.list_learnings(narrow)))
    assert "TopSecret" not in shown and "orders" not in shown, shown
    assert "orders q" in repr(ops.list_benchmarks(who("o", "main", "orders")))  # control: both granted


async def test_duckdb_constructor_overrides_reach_the_metadata() -> None:
    d = DuckDBAdapter(provider_id="d", table_metadata_overrides={
        "Sales.Orders": {"primary_keys": ["ID"], "foreign_keys": {"cust": "customers.id"}}})
    d.execute_ddl("CREATE SCHEMA sales; CREATE TABLE sales.orders (id INT, cust INT);"
                  "CREATE TABLE customers (id INT)")
    meta = {m.asset_fqn: m for m in await d.harvest_catalog_metadata()}
    cols = {c.name: c for c in meta["sales.orders"].columns}
    assert cols["id"].is_primary_key and cols["cust"].foreign_key_target == "customers.id"


def test_did_you_mean_filters_visibility_before_last_part_fallback() -> None:
    # N12: querying ungranted existing `b.orders` and nonexistent `z.orders` under grant `("a",)`
    # both fail the raw-name RBAC check and must return the exact same `Did you mean a.orders?`
    # repair hint without leaking whether `b.orders` exists.
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="a.orders", provider_id="pg"))
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="b.orders", provider_id="pg"))
    p = AuthPrincipal(user_id="u", tenant_id="t", allowed_catalogs=("a",))
    linter = DeterministicSqlAstLinter(onto)
    ungranted_issues = linter.lint("SELECT * FROM b.orders", p, dialect="postgres")
    missing_issues = linter.lint("SELECT * FROM z.orders", p, dialect="postgres")
    ungranted_hints = [i.repair_hint for i in ungranted_issues if i.code == "RBAC_ACCESS_DENIED"]
    missing_hints = [i.repair_hint for i in missing_issues if i.code == "RBAC_ACCESS_DENIED"]
    assert len(ungranted_hints) == 1 and ungranted_hints == missing_hints
    assert "Did you mean a.orders?" in ungranted_hints[0]
    assert "Did you mean b.orders" not in repr(ungranted_issues)


@pg_only
async def test_real_postgres_profile_columns_profiles_force_rls_under_system_principal() -> None:
    import asyncpg

    sch = f"rls_prof_{RUN}"
    c = await asyncpg.connect(ADMIN)
    try:
        await c.execute(
            f"CREATE SCHEMA {sch};"
            f"CREATE TABLE {sch}.orders (id INT PRIMARY KEY, tenant_id TEXT, region_code TEXT);"
            f"INSERT INTO {sch}.orders VALUES (1, 'acme', 'EU_DACH'), (2, 'beta', 'NA_WEST');"
            f"ALTER TABLE {sch}.orders ENABLE ROW LEVEL SECURITY;"
            f"ALTER TABLE {sch}.orders FORCE ROW LEVEL SECURITY;"
            f"CREATE POLICY p ON {sch}.orders FOR SELECT TO nl2sql_reader "
            f"USING (current_setting('app.user_id', true) = 'system' "
            f"OR tenant_id = current_setting('app.tenant_id', true));"
            f"GRANT USAGE ON SCHEMA {sch} TO nl2sql_reader;"
            f"GRANT SELECT ON ALL TABLES IN SCHEMA {sch} TO nl2sql_reader;"
        )
        pg = PostgresRlsAdapter(provider_id="pg", dsn=READER, schemas=(sch,))
        ops = await _ops(pg)
        unfiltered = AuthPrincipal(user_id="alice", tenant_id="acme", allowed_catalogs=(sch,))
        filtered = AuthPrincipal(
            user_id="eve",
            tenant_id="beta",
            allowed_catalogs=(sch,),
            row_filter_attributes={"tenant_id": "beta"},
        )
        sub_ok = ops.ontology.retrieve_subgraph("orders in EU_DACH", unfiltered)
        assert [vm.canonical_value for vm in sub_ok.value_matches] == ["EU_DACH"]
        sub_rls = ops.ontology.retrieve_subgraph("orders in EU_DACH", filtered)
        assert sub_rls.value_matches == []
        assert all(sk.top_values == [] for sk in sub_rls.column_sketches.values())
    finally:
        await c.execute(f"DROP SCHEMA IF EXISTS {sch} CASCADE")
        await c.close()
