"""The adapter boundary enforces access (review 22 S1, M-B1, C-N1, S-N1): `execute_arrow` and
`dry_run_and_estimate_cost` take engine text only and refuse any table the caller is not granted,
so no hand-built SQL can skip RBAC; tool errors never carry engine text to the agent."""

from __future__ import annotations

import socket
import uuid

import duckdb
import pyarrow as pa
import pytest
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, ProviderRegistry
from adk_nl2sql.adapters.databricks_adapter import DatabricksUnityAdapter
from adk_nl2sql.adapters.duckdb_adapter import DuckDBAdapter
from adk_nl2sql.adapters.federated import FederatedQueryExecutor
from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
from adk_nl2sql.adapters.snowflake_adapter import SnowflakeCortexAdapter
from adk_nl2sql.agents import assistant
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine, boundary_refusal_message
from adk_nl2sql.models import STEWARD_ROLE
from adk_nl2sql.ontology.ast_linter import AccessRefusal
from adk_nl2sql.operations import NL2SQLOperations, OperationError

BS = chr(92)
ADAPTERS = [None, PostgresRlsAdapter, SnowflakeCortexAdapter, DatabricksUnityAdapter]
NARROW = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("docs",))


def _backed(cls):
    duck = DuckDBAdapter(provider_id="back")
    duck.execute_ddl("CREATE TABLE docs (doc VARCHAR); INSERT INTO docs VALUES ('d'), ('it''s ' || chr(92) || ' ok');"
                     "CREATE TABLE hidden_tbl (secret VARCHAR); INSERT INTO hidden_tbl VALUES ('TopSecret');")
    return duck if cls is None else cls(provider_id="wh", local_backing=duck)


# M-B1: text that is not engine text is refused by the adapter itself, before any engine sees it.
@pytest.mark.parametrize("sql", ["SELECT (NULL::string).*", "SELECT CAST(NULL AS string)", "select 1"])
async def test_adapter_refuses_text_that_is_not_engine_text(sql: str) -> None:
    pg = PostgresRlsAdapter(provider_id="pg", dsn="postgresql://nobody@127.0.0.1:1/x")  # never connected
    with pytest.raises(AccessRefusal, match="not engine text"):
        pg.check_engine_sql(sql, NARROW)
    with pytest.raises(AccessRefusal, match="not engine text"):
        await pg.execute_arrow(sql, NARROW)
    diag = await pg.dry_run_and_estimate_cost(sql, NARROW)
    assert not diag.valid and "not engine text" in diag.error_message
    pg.check_engine_sql(pg.engine_sql(sql), NARROW)  # control: the same SQL as engine text passes


# The adapter refuses an ungranted table on every engine, however the text was built.
@pytest.mark.parametrize("cls", ADAPTERS)
async def test_adapter_refuses_a_table_the_caller_is_not_granted(cls) -> None:
    a = _backed(cls)
    run = a.engine_sql("SELECT d.doc FROM docs d UNION ALL SELECT secret FROM hidden_tbl")
    with pytest.raises(AccessRefusal, match=r"RBAC_ACCESS_DENIED: .*\['hidden_tbl'\]"):
        await a.execute_arrow(run, NARROW)
    diag = await a.dry_run_and_estimate_cost(run, NARROW)
    assert not diag.valid and "RBAC_ACCESS_DENIED" in diag.error_message
    assert (await a.execute_arrow(a.engine_sql("SELECT doc FROM docs"), NARROW)).num_rows == 2  # control


async def _ops(cls):
    reg = ProviderRegistry()
    reg.register(_backed(cls), is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    fqn = {a.asset_fqn.split(".")[-1]: a.asset_fqn for a in onto.assets.values()}
    steward = AuthPrincipal(user_id="s", tenant_id="t", roles=(STEWARD_ROLE,), allowed_catalogs=(fqn["docs"],))
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm())
    return NL2SQLOperations(engine), steward, fqn


# S1 / S1b: the value probe writes the value as one literal in the engine's escaping and runs it
# through the gate as the caller, so a backslash cannot close the string (Databricks, Snowflake).
@pytest.mark.parametrize("cls", ADAPTERS)
async def test_value_synonym_probe_cannot_read_another_table(cls) -> None:
    ops, steward, fqn = await _ops(cls)
    outcomes = []
    for code in (84, 85):  # 'T' (true for TopSecret), 'U'
        value = f"{BS}' UNION SELECT 1 FROM {fqn['hidden_tbl']} WHERE ASCII(SUBSTRING(secret, 1, 1)) = {code} --"
        with pytest.raises(OperationError) as exc:
            await ops.add_value_synonym(steward, "x", "docs", "doc", value)
        outcomes.append(str(exc.value))
    assert all("does not occur" in o for o in outcomes)  # no yes/no oracle: the value is just a value
    value = f"{BS}' UNION SELECT CAST(secret AS INT) FROM {fqn['hidden_tbl']} --"
    with pytest.raises(OperationError) as exc:
        await ops.add_value_synonym(steward, "x", "docs", "doc", value)
    assert "TopSecret" not in str(exc.value)
    for v in ("d", f"it's {BS} ok"):  # control: real values, quote and backslash included, are found
        assert (await ops.add_value_synonym(steward, "x", "docs", "doc", v))["alias"] == "x"


# S1b, the agent side: no tool error other than OperationError reaches the model with its text.
async def test_assistant_tools_never_return_raw_error_text() -> None:
    async def fails():
        raise RuntimeError("Conversion Error: Could not convert string 'TopSecret' to INT32")

    def fails_sync():
        raise RuntimeError("Could not convert string 'TopSecret'")
    assert await assistant._arun(fails()) == {"error": assistant.TOOL_FAILED}
    assert assistant._run(fails_sync) == {"error": assistant.TOOL_FAILED}

    async def engine_error():  # engine errors that are not RuntimeErrors (review 23 tests S1)
        duckdb.connect().execute("SELECT CAST('TopSecret' AS INT)")
    assert await assistant._arun(engine_error()) == {"error": assistant.TOOL_FAILED}
    assert assistant._run(lambda: duckdb.connect().execute("SELECT CAST('TopSecret' AS INT)")) == {
        "error": assistant.TOOL_FAILED}

    async def refused():
        raise OperationError("[RBAC_ACCESS_DENIED] x")
    assert await assistant._arun(refused()) == {"error": "[RBAC_ACCESS_DENIED] x"}  # control


# C-N1: a sqlglot writer failure is a clear refusal naming the engine, not an AttributeError.
@pytest.mark.parametrize("cls", [None, PostgresRlsAdapter])
def test_sql_sqlglot_cannot_write_is_refused_clearly(cls) -> None:
    a = _backed(cls)
    with pytest.raises(ValueError, match="could not be rendered for duckdb"):
        a.engine_sql("SELECT DATETIME(doc) FROM docs")
    assert a.engine_sql("SELECT doc FROM docs")  # control


# S-N1: a pushdown is the table as written (quoted, mixed case, a space), built as an AST and
# checked by the gate as the caller.
async def test_federated_pushdown_reads_the_table_as_written(monkeypatch) -> None:
    back = DuckDBAdapter(provider_id="b")
    back.execute_ddl('CREATE TABLE "My Tx" (k INT, s VARCHAR); INSERT INTO "My Tx" VALUES (1, \'a\');'
                     "CREATE TABLE my (k INT, s VARCHAR); INSERT INTO my VALUES (1, 'wrong');")
    duck = DuckDBAdapter(provider_id="duck")
    duck.register_arrow_table("ty", pa.table({"k": [1], "v": [10]}))
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    reg.register(PostgresRlsAdapter(provider_id="p", local_backing=back))
    reg.bind_asset('"My Tx"', "p")  # a quoted mixed-case name is named quoted (`table_name`)
    reg.bind_asset("ty", "duck")
    gated = []
    orig = FederatedQueryExecutor.deny_unapproved_reads
    monkeypatch.setattr(FederatedQueryExecutor, "deny_unapproved_reads", staticmethod(
        lambda sql, adapter, approved, principal: gated.append(sql) or orig(sql, adapter, approved, principal)))
    who = AuthPrincipal(user_id="u", allowed_catalogs=('"My Tx"', "ty"))
    tbl, used = await FederatedQueryExecutor(reg).execute_federated_sql(
        'SELECT x.s, y.v FROM "My Tx" x JOIN ty y ON x.k = y.k', principal=who, source_dialect="postgres")
    assert sorted(used) == ["duck", "p"] and tbl.to_pylist() == [{"s": "a", "v": 10}]
    assert sorted(gated) == ['SELECT * FROM "My Tx"', "SELECT * FROM ty"]


# S1b at REST: an engine error during the value probe (it can quote row values) stays in the log.
async def test_value_probe_engine_error_is_not_shown(monkeypatch) -> None:
    ops, steward, _ = await _ops(None)

    async def boom(*_a, **_k):
        raise RuntimeError("Could not convert string 'TopSecret' to INT32")
    monkeypatch.setattr(ops.engine.registry.get(None), "execute_arrow", boom)
    with pytest.raises(OperationError) as exc:
        await ops.add_value_synonym(steward, "x", "docs", "doc", "d")
    assert "TopSecret" not in str(exc.value) and "server log" in str(exc.value)


# M-N4: only the gate's own refusals pass their text through; another PermissionError (an OSError
# naming a path, a missing token) gets the generic message.
async def test_only_gate_refusals_keep_their_text(monkeypatch) -> None:
    ops, steward, _ = await _ops(None)

    async def denied(*_a, **_k):
        raise PermissionError(13, "Permission denied", "/srv/secret/warehouse.duckdb")
    monkeypatch.setattr(ops.engine.federated_executor, "execute_federated_sql", denied)
    with pytest.raises(OperationError) as exc:
        await ops._run_checked_sql(steward, "SELECT doc FROM docs")
    assert "/srv/secret" not in str(exc.value) and "server log" in str(exc.value)


# Review 23 kill rows: the federated pushdown keeps a quoted mixed-case name (P6), and the remote
# adapters refuse an ungranted table themselves (AD_*).
def _gated(monkeypatch):
    gated = []
    orig = FederatedQueryExecutor.deny_unapproved_reads
    monkeypatch.setattr(FederatedQueryExecutor, "deny_unapproved_reads", staticmethod(
        lambda sql, adapter, approved, principal: gated.append(sql) or orig(sql, adapter, approved, principal)))
    return gated


# P6 offline: a quoted mixed-case name is pushed down quoted (case kept), not folded.
async def test_federated_pushdown_keeps_a_quoted_mixed_case_name(monkeypatch) -> None:
    back = DuckDBAdapter(provider_id="b")
    back.execute_ddl('CREATE TABLE "MyTx" (k INT, s VARCHAR); INSERT INTO "MyTx" VALUES (1, \'a\');')
    duck = DuckDBAdapter(provider_id="duck")
    duck.register_arrow_table("ty", pa.table({"k": [1], "v": [10]}))
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    reg.register(PostgresRlsAdapter(provider_id="p", local_backing=back))
    reg.bind_asset('"MyTx"', "p")
    reg.bind_asset("ty", "duck")
    gated = _gated(monkeypatch)
    who = AuthPrincipal(user_id="u", allowed_catalogs=('"MyTx"', "ty"))
    await FederatedQueryExecutor(reg).execute_federated_sql(
        'SELECT x.s, y.v FROM "MyTx" x JOIN ty y ON x.k = y.k', principal=who, source_dialect="postgres")
    assert 'SELECT * FROM "MyTx"' in gated


HOST, PORT = "localhost", 5435
ADMIN = f"postgresql://nl2sql:nl2sql_local@{HOST}:{PORT}/warehouse"
READER = f"postgresql://nl2sql_reader:reader_local@{HOST}:{PORT}/warehouse"
K_SCHEMA = f"r23k_{uuid.uuid4().hex[:8]}"  # unique per run: parallel runs share the database


def _pg_up() -> bool:
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


# P6 on real Postgres: "MyTx" next to mytx; the federated join must read "MyTx" (right), not mytx.
@pytest.mark.skipif(not _pg_up(), reason="postgres :5435 not reachable")
async def test_real_postgres_federated_pushdown_reads_the_quoted_table() -> None:
    import asyncpg
    conn = await asyncpg.connect(ADMIN)
    await conn.execute(
        f'DROP SCHEMA IF EXISTS {K_SCHEMA} CASCADE; CREATE SCHEMA {K_SCHEMA};'
        f'CREATE TABLE {K_SCHEMA}."MyTx" (k int, s text); INSERT INTO {K_SCHEMA}."MyTx" VALUES (1, \'right\');'
        f"CREATE TABLE {K_SCHEMA}.mytx (k int, s text); INSERT INTO {K_SCHEMA}.mytx VALUES (1, 'wrong');"
        f"GRANT USAGE ON SCHEMA {K_SCHEMA} TO nl2sql_reader; GRANT SELECT ON ALL TABLES IN SCHEMA {K_SCHEMA} TO nl2sql_reader;")
    await conn.close()
    try:
        pg = PostgresRlsAdapter(provider_id="p", dsn=READER, schemas=(K_SCHEMA,))
        duck = DuckDBAdapter(provider_id="duck")
        duck.register_arrow_table("ty", pa.table({"k": [1], "v": [10]}))
        reg = ProviderRegistry()
        reg.register(duck, is_default=True)
        reg.register(pg)
        reg.bind_asset(f'{K_SCHEMA}."MyTx"', "p")
        reg.bind_asset("ty", "duck")
        who = AuthPrincipal(user_id="u", allowed_catalogs=(K_SCHEMA, "ty"))
        tbl, used = await FederatedQueryExecutor(reg).execute_federated_sql(
            f'SELECT x.s, y.v FROM {K_SCHEMA}."MyTx" x JOIN ty y ON x.k = y.k', principal=who, source_dialect="postgres")
        assert sorted(used) == ["duck", "p"] and tbl.to_pylist() == [{"s": "right", "v": 10}]
    finally:
        conn = await asyncpg.connect(ADMIN)
        await conn.execute(f"DROP SCHEMA IF EXISTS {K_SCHEMA} CASCADE")
        await conn.close()


# AD_*: a remote adapter (no backing) refuses an ungranted table itself, before any connection.
@pytest.mark.parametrize("make", [
    lambda: PostgresRlsAdapter(provider_id="wh", dsn="postgresql://nobody@127.0.0.1:1/x"),
    lambda: SnowflakeCortexAdapter(provider_id="wh"),
    lambda: DatabricksUnityAdapter(provider_id="wh"),
])
async def test_remote_adapter_refuses_an_ungranted_table_itself(make) -> None:
    a = make()
    run = a.engine_sql("SELECT d.doc FROM docs d UNION ALL SELECT secret FROM hidden_tbl")
    with pytest.raises(AccessRefusal, match=r"RBAC_ACCESS_DENIED: .*\['hidden_tbl'\]"):
        await a.execute_arrow(run, NARROW)
    diag = await a.dry_run_and_estimate_cost(run, NARROW)
    assert not diag.valid and "RBAC_ACCESS_DENIED" in diag.error_message and "hidden_tbl" in diag.error_message


# Adapter kill rows (moved from test_engine_text.py, review 23 N5).
_P = AuthPrincipal(user_id="u", allowed_catalogs=("*",))


def _duck_t() -> DuckDBAdapter:
    d = DuckDBAdapter(provider_id="d")
    d.register_arrow_table("t", pa.table({"a": [1]}))
    return d


async def test_duckdb_dry_run_checks_the_engine_text() -> None:  # A2
    diag = await _duck_t().dry_run_and_estimate_cost("SELECT * FROM query_table('t')", _P)
    assert not diag.valid


_BOGUS = "postgresql://x:y@127.0.0.1:1/x"


async def test_postgres_checks_before_connecting() -> None:  # A4, A5
    pg = PostgresRlsAdapter(provider_id="pg", dsn=_BOGUS)
    bad = "SELECT (NULL::hidden).* FROM t"
    with pytest.raises(AccessRefusal):  # not engine text: refused before connecting
        await pg.execute_arrow(bad, _P)
    diag = await pg.dry_run_and_estimate_cost(bad, _P)
    assert not diag.valid and "NOT_ENGINE_TEXT" in (diag.error_message or "")
    with pytest.raises(AccessRefusal, match="TYPE_NOT_ALLOWED"):  # as engine text: the cast rule
        await pg.execute_arrow(pg.engine_sql(bad), _P)


@pytest.mark.parametrize("cls,rest", [(SnowflakeCortexAdapter, "_execute_snowflake_rest"),
                                      (DatabricksUnityAdapter, "_execute_statement_rest")])
async def test_remote_dry_run_never_sends_unchecked_text(monkeypatch, cls, rest) -> None:  # A7, A9
    adapter = cls(provider_id="r")
    sent = []

    async def fake(sql, principal):
        sent.append(sql)
        return pa.table({"x": [1]})
    monkeypatch.setattr(adapter, rest, fake)
    diag = await adapter.dry_run_and_estimate_cost("SELECT * FROM query_table('t')", _P)
    assert not diag.valid and sent == []


async def test_postgres_backing_runs_the_checked_text_unchanged() -> None:  # A10
    duck = _duck_t()
    pg = PostgresRlsAdapter(provider_id="pg", local_backing=duck)
    run = pg.engine_sql("SELECT ARRAY_COMPACT(ARRAY[a, NULL]) AS x FROM t")
    tbl = await pg.execute_arrow(run, _P)
    assert tbl.to_pylist() == [{"x": [1]}]


# N3: text that is not engine text has its own code, kept on every surface.
def test_not_engine_text_has_its_own_code() -> None:
    pg = PostgresRlsAdapter(provider_id="pg", dsn="postgresql://x:y@127.0.0.1:1/x")
    with pytest.raises(AccessRefusal) as exc:
        pg.check_engine_sql("SELECT  a FROM t", _P)
    assert boundary_refusal_message(exc.value).startswith("[NOT_ENGINE_TEXT] ")
