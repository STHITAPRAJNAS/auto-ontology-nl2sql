"""Judge what runs (review 21 S-T3, C-B1..B3): every execution renders ONE engine text
(`DataPlatformPort.engine_sql`, settled by `ast_linter.engine_text`), the gate checks that text
re-read in the engine's dialect, and the adapter runs it unchanged."""

from __future__ import annotations

import logging
import re
import socket
import uuid

import pyarrow as pa
import pytest
import sqlglot
import sqlglot.expressions as exp
from fake_llm import OntologyAwareDeterministicLlm
from sqlglot.dialects.postgres import Postgres

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, ProviderRegistry
from adk_nl2sql.adapters.base import DataPlatformPort
from adk_nl2sql.adapters.databricks_adapter import DatabricksUnityAdapter
from adk_nl2sql.adapters.duckdb_adapter import DuckDBAdapter
from adk_nl2sql.adapters.federated import FederatedQueryExecutor
from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
from adk_nl2sql.adapters.snowflake_adapter import SnowflakeCortexAdapter
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.ontology import ast_linter
from adk_nl2sql.ontology.ast_linter import (
    AccessRefusal,
    DeterministicSqlAstLinter,
    engine_text,
    physical_tables,
    tables_as_run,
)
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph
from adk_nl2sql.operations import NL2SQLOperations, OperationError

# No known tables: stored SQL's tables are judged by name as written.
NO_ONTO = EnterpriseOntologyGraph()

P = AuthPrincipal(user_id="u", allowed_catalogs=("*",))
FULL_S = AuthPrincipal(user_id="u", tenant_id="t", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
lint = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint

# Each source renders differently in its engine (DOUBLE -> DOUBLE PRECISION, ::TIMESTAMP_NTZ, ...).
_SOURCES = {"postgres": "SELECT CAST(a AS DOUBLE) AS x, a::int8 AS y FROM t",
            "snowflake": "SELECT a::NUMBER(10, 2) AS x, IFF(a > 0, 1, 0) AS y FROM t",
            "databricks": "SELECT CAST(a AS STRING) AS x, a AS y FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1",
            "duckdb": "SELECT a::DOUBLE AS x, a AS y FROM t"}


def _backed(cls, dialect):
    duck = DuckDBAdapter(provider_id=f"{dialect}_duck")
    duck.register_arrow_table("t", pa.table({"a": [1.5]}))
    return duck if cls is None else cls(provider_id=dialect, local_backing=duck)


@pytest.mark.parametrize("cls,dialect", [(None, "duckdb"), (PostgresRlsAdapter, "postgres"),
                                         (SnowflakeCortexAdapter, "snowflake"),
                                         (DatabricksUnityAdapter, "databricks")])
async def test_the_text_handed_to_the_engine_is_the_text_checked(monkeypatch, cls, dialect) -> None:
    adapter = _backed(cls, dialect)
    checked, ran = [], []
    orig_check = DataPlatformPort.check_engine_sql
    monkeypatch.setattr(DataPlatformPort, "check_engine_sql",
                        lambda self, sql, principal: checked.append(sql) or orig_check(self, sql, principal))
    orig_run, orig_plan = DuckDBAdapter.execute_arrow, DuckDBAdapter.dry_run_and_estimate_cost
    monkeypatch.setattr(DuckDBAdapter, "execute_arrow",  # DuckDB runs the text it is given as is
                        lambda self, sql, principal, **kw: ran.append(sql) or orig_run(self, sql, principal, **kw))
    monkeypatch.setattr(DuckDBAdapter, "dry_run_and_estimate_cost",
                        lambda self, sql, principal: ran.append(sql) or orig_plan(self, sql, principal))
    reg = ProviderRegistry()
    reg.register(adapter, is_default=True)
    tbl, _ = await FederatedQueryExecutor(reg).execute_federated_sql(
        _SOURCES[dialect], P, source_dialect=dialect)
    assert tbl.num_rows == 1
    run = adapter.engine_sql(_SOURCES[dialect])
    assert ran == [run] and set(checked) == {run}
    assert run == engine_text(run, adapter.engine_dialect, read=adapter.engine_dialect)  # settled: re-read, it writes back unchanged
    diag = await adapter.dry_run_and_estimate_cost(run, P)
    assert diag.valid and ran[-1] == run


async def test_databricks_bin_and_url_decode_run_on_a_duckdb_backing() -> None:
    # Pure scalars on both engines: allowed as Databricks SQL and as the DuckDB text it runs as.
    duck = DuckDBAdapter(provider_id="dbx_duck")
    duck.register_arrow_table("t", pa.table({"n": [5], "s": ["a%20b"]}))
    reg = ProviderRegistry()
    reg.register(DatabricksUnityAdapter(provider_id="databricks", local_backing=duck), is_default=True)
    tbl, _ = await FederatedQueryExecutor(reg).execute_federated_sql(
        "SELECT bin(n) AS b, url_decode(s) AS u FROM t", P, source_dialect="databricks")
    assert tbl.to_pylist() == [{"b": "101", "u": "a b"}]


@pytest.mark.parametrize("cls,dialect", [(SnowflakeCortexAdapter, "snowflake"),
                                         (DatabricksUnityAdapter, "databricks")])
async def test_a_remote_engine_gets_the_checked_text(monkeypatch, cls, dialect) -> None:
    adapter = cls(provider_id=dialect)
    sent = []
    rest = "_execute_snowflake_rest" if cls is SnowflakeCortexAdapter else "_execute_statement_rest"

    async def fake(sql, principal):
        sent.append(sql)
        return pa.table({"x": [1]})
    monkeypatch.setattr(adapter, rest, fake)
    run = adapter.engine_sql(_SOURCES[dialect])
    await adapter.execute_arrow(run, P)
    assert sent and f"({run}) AS" in sent[0]
    with pytest.raises(ast_linter.AccessRefusal):  # unchecked engine text never reaches it
        await adapter.execute_arrow("SELECT * FROM query_table('t')", P)
    assert len(sent) == 1


# Review 21 T3 shapes: the source has no type position, the engine text does.
@pytest.mark.parametrize("sql,code", [
    ("SELECT (J_S_O_N_CAST(NULL, s.hr_secret_tbl)).* FROM (SELECT doc AS hr_secret_tbl FROM docs) AS s",
     "TYPE_NOT_ALLOWED"),
    ("SELECT pg_typeof((J_S_O_N_CAST(NULL, hr_secret_tbl)).x)::text FROM (SELECT doc AS hr_secret_tbl FROM docs) AS s",
     "TYPE_NOT_ALLOWED"),
    ("SELECT to_jsonb(TO_MAP('(,)')) AS j FROM docs", "TYPE_NOT_ALLOWED"),
])
def test_the_gate_judges_the_engine_text_not_the_source(sql: str, code: str) -> None:
    physical_tables(sqlglot.parse_one(sql, read="postgres"), "postgres")  # the source alone passes
    pg = PostgresRlsAdapter(provider_id="pg")
    with pytest.raises(ast_linter.UnnamedTableError, match=code):
        FederatedQueryExecutor.deny_unapproved_reads(sql, pg, ["docs"], P)


def test_every_function_s_engine_text_is_judged_as_it_runs() -> None:
    """Every sqlglot function name x argument shapes (r21sec roundtrip fuzz): when the source passes,
    the engine text either is refused or passes re-read, settles, and every type it holds is
    written in it verbatim (or, a type sqlglot keeps only inside a function, is a built-in)."""
    logging.getLogger("sqlglot").setLevel(logging.ERROR)
    names = sorted(n for n in set(Postgres.Parser.FUNCTIONS) | set(sqlglot.parser.Parser.FUNCTIONS)
                   if re.fullmatch(r"[A-Z_][A-Z0-9_]*", n))
    shapes = ["doc", "'(a,1)'", "doc, doc", "doc, hidden", "NULL, s.hidden", "doc, 'x'", "doc, 1",
              "doc, doc, doc", "'x', 'y'"]
    refused, passed = set(), 0
    for name in names:
        for args in shapes:
            src = f"SELECT {name}({args}) FROM docs"
            try:
                physical_tables(sqlglot.parse_one(src, read="postgres"), "postgres")
            except Exception:
                continue
            try:
                run = engine_text(src, "postgres", read="postgres")
                tree = sqlglot.parse_one(run, read="postgres")
                physical_tables(tree, "postgres")
            except Exception:
                refused.add(name)
                continue
            passed += 1
            assert engine_text(run, "postgres", read="postgres") == run
            for dt in tree.find_all(exp.DataType):
                if isinstance(dt.parent, (exp.DataType, exp.Interval)) or dt.sql("postgres") in run:
                    continue
                assert not ast_linter.forbidden_type(dt, "postgres"), (src, run)
    assert {"J_S_O_N_CAST", "TO_MAP"} <= refused and passed > 3000


def test_json_returning_target_is_judged_as_a_type() -> None:  # review 21 N1
    assert lint("SELECT JSON_OBJECT('a': 1 RETURNING jsonb) FROM docs", FULL_S, dialect="postgres") == []
    for sql in ("SELECT JSON_OBJECT('a': 1 RETURNING hr_secret_tbl) FROM docs",
                "SELECT JSON_OBJECTAGG(k: v RETURNING hr_secret_tbl) FROM docs"):
        assert [i.code for i in lint(sql, FULL_S, dialect="postgres")] == ["TYPE_NOT_ALLOWED"]


# Review 21 tests (r21tools/test_r21_kill.py), the rows that apply to render-based judging.
@pytest.mark.parametrize("dialect", ["postgres", None])
def test_code_built_type_is_judged_by_its_postgres_render(dialect) -> None:
    tree = exp.select(exp.cast(exp.null(), exp.DataType.build("hidden", udt=True))).from_("docs")
    with pytest.raises(ast_linter.UnnamedTableError, match="TYPE_NOT_ALLOWED"):
        physical_tables(tree, dialect)
    assert not ast_linter.forbidden_type(exp.DataType(this=exp.DataType.Type.DOUBLE), dialect)


def test_whitespace_in_a_multiword_type_is_collapsed() -> None:
    assert lint("SELECT a::double   precision, a::timestamp(3)  with time zone FROM docs", FULL_S,
                dialect="postgres") == []


def test_allowed_types_env_applies_to_other_dialects(monkeypatch) -> None:
    assert lint("SELECT a::bignum FROM docs", FULL_S, dialect="duckdb") == []
    assert [i.code for i in lint("SELECT a::citext FROM docs", FULL_S, dialect="duckdb")] == ["TYPE_NOT_ALLOWED"]
    monkeypatch.setenv(ast_linter.ALLOWED_TYPES_ENV, "mood,citext")
    assert lint("SELECT a::mood, a::citext FROM docs", FULL_S, dialect="duckdb") == []


def test_type_messages_name_the_type_and_dialect() -> None:
    [issue] = lint("SELECT NULL::hidden FROM docs", FULL_S, dialect=None)
    assert issue.message.endswith("for untagged SQL (Postgres rules).") and issue.severity == "error"
    [issue] = lint("SELECT NULL::geography[] FROM docs", FULL_S, dialect="postgres")
    assert "`geography[]`" in issue.message.lower()


# The agent prompt's rate cast (review 21 B3) lints clean on postgres and runs as DOUBLE PRECISION.
def test_prompt_rate_cast_lints_clean_on_postgres() -> None:
    sql = "SELECT CAST(a AS DOUBLE) / NULLIF(b, 0) AS r FROM docs"
    assert lint(sql, FULL_S, dialect="postgres") == []
    assert "DOUBLE PRECISION" in PostgresRlsAdapter(provider_id="pg").engine_sql(sql)


# ---- Real Postgres: the narrow caller is granted only docs; tables named like types are hidden.
HOST, PORT = "localhost", 5435
ADMIN = f"postgresql://nl2sql:nl2sql_local@{HOST}:{PORT}/warehouse"
READER = f"postgresql://nl2sql_reader:reader_local@{HOST}:{PORT}/warehouse"
SCHEMA = f"engine_text_{uuid.uuid4().hex[:8]}"  # unique per run: parallel runs share the database


def _pg_up() -> bool:
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


@pytest.fixture
async def pg_engine():
    import asyncpg
    hidden = ("hr_secret_tbl", "map", '"CHAR"', "blob", "string", "geography")
    conn = await asyncpg.connect(ADMIN)
    try:
        await conn.execute(
            f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE; CREATE SCHEMA {SCHEMA};"
            f"CREATE TABLE {SCHEMA}.docs (doc text, amount double precision);"
            f"INSERT INTO {SCHEMA}.docs VALUES ('d', 5);"
            + "".join(f"CREATE TABLE {SCHEMA}.{t} (region text, ceo_bonus_salary double precision);" for t in hidden)
            + f"GRANT USAGE ON SCHEMA {SCHEMA} TO nl2sql_reader;"
            f"GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO nl2sql_reader;")
    finally:
        await conn.close()
    pg = PostgresRlsAdapter(provider_id="pg", dsn=f"{READER}?search_path={SCHEMA}", schemas=(SCHEMA,))
    reg = ProviderRegistry()
    reg.register(pg, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    docs = next(a.asset_fqn for a in onto.assets.values() if a.asset_fqn.endswith("docs"))
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=(docs,))
    yield NL2SQLOperations(EnterpriseNL2SQLAgentEngine(
        registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm())), narrow, docs
    conn = await asyncpg.connect(ADMIN)
    await conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    await conn.close()


@pytest.mark.skipif(not _pg_up(), reason="postgres :5435 not reachable")
async def test_real_postgres_runs_only_checked_engine_text(pg_engine) -> None:
    ops, narrow, D = pg_engine

    async def run(sql):
        try:
            return await ops._run_checked_sql(narrow, sql)
        except OperationError as exc:
            return f"BLOCKED: {exc}"
    s = SCHEMA
    for sql in (  # T3, T3b, T3c and the T1 / T2 controls
        f"SELECT (J_S_O_N_CAST(NULL, {s}.hr_secret_tbl)).* FROM (SELECT doc AS hr_secret_tbl FROM {D}) AS {s}",
        f"SELECT pg_typeof((J_S_O_N_CAST(NULL, hr_secret_tbl)).ceo_bonus_salary)::text AS t "
        f"FROM (SELECT doc AS hr_secret_tbl FROM {D}) AS x",
        f"SELECT to_jsonb(TO_MAP('(,)')) AS j FROM {D}",
        f"SELECT (NULL::hr_secret_tbl).* FROM {D}", f"SELECT (NULL::map).* FROM {D}",
        f"SELECT (NULL::geography).* FROM {D}", f'SELECT (NULL::"geography").* FROM {D}',
        f"SELECT JSON_OBJECT('a': 1 RETURNING hr_secret_tbl) AS j FROM {D}",
    ):
        out = await run(sql)
        assert isinstance(out, str) and out.startswith("BLOCKED"), (sql, out)
    # Written as built-ins, so they run as built-ins even with same-named tables on search_path:
    # no columns come back (Postgres refuses `.*` on a scalar).
    for name in ('"CHAR"', '"Char"', "string", "longblob"):
        out = await run(f"SELECT (NULL::{name}).* FROM {D}")
        assert "ceo_bonus_salary" not in repr(out), (name, out)
    out = await run(f"SELECT pg_typeof(NULL::\"CHAR\")::text AS t, CAST(amount AS DOUBLE) / 2 AS r FROM {D}")
    assert out == [{"t": "character", "r": 2.5}]


# A gate refusal keeps its own code on REST/MCP (`_run_checked_sql`) and in the assistant's tool
# result, instead of a generic error or `[RUNTIME_SQL_ERROR] TYPE_NOT_ALLOWED: ...`.
async def test_gate_refusals_keep_their_code_on_every_surface(monkeypatch) -> None:
    from fake_llm import make_function_call_response, make_text_response
    from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine

    engine = await _build_enterprise_multi_cloud_engine()

    async def refuse(*_a, **_k):
        raise ast_linter.UnnamedTableError("TYPE_NOT_ALLOWED: cast to `x` is not allowed.")
    monkeypatch.setattr(engine.federated_executor, "execute_federated_sql", refuse)
    with pytest.raises(OperationError, match=r"^\[TYPE_NOT_ALLOWED\] cast to `x`"):
        await NL2SQLOperations(engine)._run_checked_sql(P, "SELECT 1 AS x")
    seen: list[str] = []

    def policy(_req, _sys, tool_results):
        if tool_results:
            seen.append(repr(tool_results))
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql="SELECT 1 AS x")
    engine._model.custom_policy = policy
    await engine.ask("anything", principal=P)
    assert seen and "[TYPE_NOT_ALLOWED] cast to `x`" in seen[0] and "RUNTIME_SQL_ERROR" not in seen[0]


# Stored SQL is judged as it would run (review 21 B1, B2 and the T3 shape in stored form).
COLLEAGUE = AuthPrincipal(user_id="r", tenant_id="t", allowed_catalogs=("fact_orders",))
_T3_STORED = ("SELECT (J_S_O_N_CAST(NULL, s.hr_secret_tbl)).* "
              "FROM (SELECT order_id AS hr_secret_tbl FROM fact_orders) AS s")


@pytest.mark.parametrize("sql", ["SELECT AVG(net_amount::double precision) FROM fact_orders",
                                 "SELECT SUM(net_amount)::float8 FROM fact_orders",
                                 "SELECT md5(order_id::text)::bytea FROM fact_orders",
                                 "SELECT array_agg(order_id)::int[] FROM fact_orders"])
def test_a_postgres_learning_with_a_cast_is_shown_to_a_granted_colleague(sql: str) -> None:
    from adk_nl2sql.learning.generalizability import GeneralizabilityEngine
    from adk_nl2sql.learning.memory_service import shows_only_visible_tables

    arts = GeneralizabilityEngine(EnterpriseOntologyGraph()).classify_and_extract_learnings(
        question="average net amount of orders", principal=AuthPrincipal(user_id="a", tenant_id="t", allowed_catalogs=("*",)),
        verified_sql=sql, dialect="postgres")
    stored = [a for a in arts if a.canonical_sql_ast]
    assert stored and all(shows_only_visible_tables(NO_ONTO, a, COLLEAGUE) for a in stored)


@pytest.mark.parametrize("dialect,expr", [("duckdb", "AVG(CAST(net_amount AS DOUBLE))"),
                                          ("postgres", "AVG(net_amount::float8)"),
                                          ("snowflake", "MAX(order_ts::TIMESTAMP_NTZ)")])
def test_an_untagged_osi_metric_with_a_cast_is_shown(dialect: str, expr: str) -> None:
    from adk_nl2sql.ontology.ast_linter import canonical_sql, render_sql
    from adk_nl2sql.ontology.graph import shown_to

    default = render_sql(canonical_sql(expr, dialect), dialect, None)  # the OSI export form
    assert shown_to(NO_ONTO, f"SELECT {default} FROM fact_orders", COLLEAGUE, None)


@pytest.mark.parametrize("dialect", ["postgres", None])
def test_stored_sql_whose_engine_text_casts_to_a_table_is_hidden(dialect) -> None:
    from adk_nl2sql.learning.generalizability import GeneralizabilityEngine
    from adk_nl2sql.learning.memory_service import shows_only_visible_tables
    from adk_nl2sql.ontology.graph import shown_to

    assert not shown_to(NO_ONTO, _T3_STORED, COLLEAGUE, dialect)
    [art] = [a for a in GeneralizabilityEngine(EnterpriseOntologyGraph()).classify_and_extract_learnings(
        question="orders", principal=AuthPrincipal(user_id="a", tenant_id="t", allowed_catalogs=("*",)),
        verified_sql="SELECT order_id FROM fact_orders", dialect="postgres") if a.canonical_sql_ast][:1]
    assert shows_only_visible_tables(NO_ONTO, art, COLLEAGUE)  # control
    stored = sqlglot.parse_one(_T3_STORED, read="postgres").sql()  # stored in sqlglot default form
    assert not shows_only_visible_tables(NO_ONTO, art.model_copy(update={"canonical_sql_ast": stored,
                                                                "sql_dialect": dialect}), COLLEAGUE)

# ---- Review 22 tests kill rows (E5, G4, A2, A4/A5, A7/A9, A10): each pins one surviving mutant.
# Needs two writes to settle in Postgres: J_S_O_N_CAST(NULL, blob) -> CAST(NULL AS blob) -> BYTEA.
_TWO_STEP = "SELECT (J_S_O_N_CAST(NULL, blob)).* FROM (SELECT doc AS blob FROM docs) AS x"


@pytest.mark.parametrize("backed", [False, True])
def test_engine_sql_is_settled_for_a_two_step_source(backed) -> None:  # E4
    pg = PostgresRlsAdapter(provider_id="pg", local_backing=DuckDBAdapter(provider_id="d") if backed else None)
    run = pg.engine_sql(_TWO_STEP)
    assert run == engine_text(run, pg.engine_dialect, read=pg.engine_dialect)


@pytest.mark.skipif(not _pg_up(), reason="postgres :5435 not reachable")
async def test_real_postgres_two_step_cast_reads_no_table(pg_engine) -> None:  # E4, on the engine
    ops, narrow, D = pg_engine
    for name in ("blob", "string"):
        sql = f"SELECT (J_S_O_N_CAST(NULL, {name})).* FROM (SELECT doc AS {name} FROM {D}) AS x"
        try:
            out = await ops._run_checked_sql(narrow, sql)
        except Exception as exc:  # noqa: BLE001
            out = f"BLOCKED: {exc}"
        assert "ceo_bonus_salary" not in repr(out), (name, out)


async def test_assistant_dry_run_gets_the_gate_text(monkeypatch) -> None:  # G4
    from fake_llm import make_function_call_response, make_text_response
    from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine

    from adk_nl2sql.adapters.federated import FederatedQueryExecutor

    engine = await _build_enterprise_multi_cloud_engine()
    gated, dried = [], []
    orig_gate = FederatedQueryExecutor.deny_unapproved_reads
    monkeypatch.setattr(FederatedQueryExecutor, "deny_unapproved_reads", staticmethod(
        lambda *a, **k: gated.append(orig_gate(*a, **k)) or gated[-1]))
    for cls in (DuckDBAdapter, PostgresRlsAdapter, SnowflakeCortexAdapter, DatabricksUnityAdapter):
        orig = cls.dry_run_and_estimate_cost

        async def spy(self, sql, principal, _o=orig):
            dried.append(sql)
            return await _o(self, sql, principal)
        monkeypatch.setattr(cls, "dry_run_and_estimate_cost", spy)
    src = "select order_id from fact_orders where is_deleted = false"  # engine text differs (case)

    def policy(_req, _sys, tool_results):
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql=src)
    engine._model.custom_policy = policy
    await engine.ask("orders", principal=P)
    assert gated and gated[0] != src
    assert dried and dried[0] == gated[0]


@pytest.mark.skipif(not _pg_up(), reason="postgres :5435 not reachable")
async def test_real_postgres_assistant_dry_run_is_no_column_oracle(pg_engine) -> None:  # G4, on the engine
    from fake_llm import make_function_call_response, make_text_response

    ops, narrow, D = pg_engine
    engine, statuses = ops.engine, {}
    for col in ("ceo_bonus_salary", "no_such_col"):
        seen: list = []

        def policy(_req, _sys, tool_results, _col=col, _seen=seen):
            if tool_results:
                _seen.append(tool_results)
                return make_text_response("done")
            return make_function_call_response("execute_verified_sql", sql=f"SELECT (NULL::string).{_col} AS v FROM {D}")
        engine._model.custom_policy = policy
        await engine.ask("v", principal=narrow)
        statuses[col] = repr(seen).replace(col, "C")
    assert statuses["ceo_bonus_salary"] == statuses["no_such_col"], statuses


def test_snowflake_rest_results_are_typed_and_keep_duplicate_columns() -> None:
    import datetime
    import decimal
    row_type = [{"name": "N", "type": "fixed", "scale": 0, "precision": 38},
                {"name": "N", "type": "fixed", "scale": 0, "precision": 38},
                {"name": "A", "type": "fixed", "scale": 2, "precision": 10}, {"name": "R", "type": "real"},
                {"name": "B", "type": "boolean"}, {"name": "D", "type": "date"}, {"name": "T", "type": "text"}]
    t = SnowflakeCortexAdapter._arrow_result(
        row_type, [["5", "99999999999999999999", "1.50", "2.5", "true", "19000", "x"], [None] * 7])
    assert t.column_names == ["N", "N", "A", "R", "B", "D", "T"]
    assert [c.to_pylist()[0] for c in t.columns] == [
        5, decimal.Decimal("99999999999999999999"), decimal.Decimal("1.50"), 2.5, True,
        datetime.date(2022, 1, 8), "x"]
    assert t.schema.field(0).type == pa.int64() and t.num_rows == 2
    # An empty result keeps the same types (an empty array is falsy, not a failed cast).
    empty = SnowflakeCortexAdapter._arrow_result(row_type, [])
    assert empty.num_rows == 0 and [empty.schema.field(i).type for i in (0, 2, 3, 4, 5, 6)] == [
        pa.int64(), pa.decimal128(10, 2), pa.float64(), pa.bool_(), pa.date32(), pa.string()]


# R4: the cached engine half is keyed by the allow-lists, so a changed one is checked again.
def test_tables_as_run_cache_follows_the_allow_list(monkeypatch) -> None:
    from adk_nl2sql.ontology.ast_linter import _engine_reads

    tree = sqlglot.parse_one("SELECT a::citext FROM t", read="postgres")
    _engine_reads.cache_clear()
    monkeypatch.setenv("NL2SQL_ALLOWED_TYPES", "citext")
    assert tables_as_run(tree, "postgres") == [(("t", False),)] * 2
    assert tables_as_run(tree, "postgres") == [(("t", False),)] * 2  # cached
    monkeypatch.setenv("NL2SQL_ALLOWED_TYPES", "citext,hstore")
    assert tables_as_run(tree, "postgres") == [(("t", False),)] * 2
    assert _engine_reads.cache_info().misses == 2
    monkeypatch.delenv("NL2SQL_ALLOWED_TYPES")
    with pytest.raises(AccessRefusal, match="TYPE_NOT_ALLOWED"):
        tables_as_run(tree, "postgres")
