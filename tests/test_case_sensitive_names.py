"""Review 23 B1: a quoted identifier is case-sensitive on Postgres, Redshift and Snowflake, so a
grant or asset for the folded name (`docs`) must never cover a quoted twin (`"Docs"`). Such a name
is refused unless the grant or the ontology names it exactly (harvesters record it quoted)."""

from __future__ import annotations

import socket
import uuid

import pytest
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, ProviderRegistry
from adk_nl2sql.adapters.duckdb_adapter import DuckDBAdapter
from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
from adk_nl2sql.adapters.snowflake_adapter import SnowflakeCortexAdapter
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.ontology.ast_linter import AccessRefusal
from adk_nl2sql.operations import NL2SQLOperations, OperationError

HOST, PORT = "localhost", 5435
ADMIN = f"postgresql://nl2sql:nl2sql_local@{HOST}:{PORT}/warehouse"
READER = f"postgresql://nl2sql_reader:reader_local@{HOST}:{PORT}/warehouse"
SCHEMA = f"r23case_{uuid.uuid4().hex[:8]}"  # unique per run: parallel runs share the database


def _pg_up() -> bool:
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


def test_a_quoted_grant_part_matches_exactly() -> None:
    p = AuthPrincipal(user_id="u", allowed_catalogs=('s."Docs"', "plain"))
    assert p.can_access_asset('s."Docs"', dialect=None) and p.can_access_asset('S."Docs"', dialect=None)
    assert not p.can_access_asset('s."DOCS"', dialect=None) and not p.can_access_asset("s.docs", dialect=None)
    assert p.can_access_asset("PLAIN", dialect=None) and not p.can_access_asset('"Plain"', dialect=None)
    assert p.can_access_asset("s.docs", dialect="duckdb")  # DuckDB: one table per name


@pytest.mark.skipif(not _pg_up(), reason="postgres :5435 not reachable")
async def test_real_postgres_quoted_case_twin_needs_its_own_grant() -> None:
    import asyncpg
    c = await asyncpg.connect(ADMIN)
    await c.execute(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE; CREATE SCHEMA {SCHEMA};'
                    f"CREATE TABLE {SCHEMA}.docs (doc text); INSERT INTO {SCHEMA}.docs VALUES ('d');"
                    f'CREATE TABLE {SCHEMA}."Docs" (doc text); INSERT INTO {SCHEMA}."Docs" VALUES (\'TopSecret\');'
                    f"GRANT USAGE ON SCHEMA {SCHEMA} TO nl2sql_reader;"
                    f"GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO nl2sql_reader;")
    await c.close()
    try:
        pg = PostgresRlsAdapter(provider_id="pg", dsn=f"{READER}?search_path={SCHEMA}", schemas=(SCHEMA,))
        reg = ProviderRegistry()
        reg.register(pg, is_default=True)
        onto = await AutoOntologyInducer(reg).induce()
        assert sorted(onto.assets) == [f'{SCHEMA}."Docs"', f"{SCHEMA}.docs"]  # harvested apart
        ops = NL2SQLOperations(EnterpriseNL2SQLAgentEngine(
            registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm()))

        async def run(grant: str, sql: str):
            p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=(grant,))
            try:
                return await ops._run_checked_sql(p, sql)
            except OperationError as exc:
                return f"BLOCKED: {exc}"

        lower, twin = f"{SCHEMA}.docs", f'{SCHEMA}."Docs"'
        assert await run(lower, f"SELECT doc FROM {SCHEMA}.docs") == [{"doc": "d"}]
        assert await run(lower, f"SELECT doc FROM {SCHEMA}.Docs") == [{"doc": "d"}]  # unquoted folds
        for sql in (f'SELECT doc FROM {SCHEMA}."Docs"', 'SELECT doc FROM "Docs"'):
            assert "RBAC_ACCESS_DENIED" in str(await run(lower, sql))
        assert await run(twin, f'SELECT doc FROM {SCHEMA}."Docs"') == [{"doc": "TopSecret"}]
        assert "RBAC_ACCESS_DENIED" in str(await run(twin, f"SELECT doc FROM {SCHEMA}.docs"))
        # the adapter itself, with no linter in front
        bare = AuthPrincipal(user_id="n", allowed_catalogs=(lower,))
        with pytest.raises(AccessRefusal, match="RBAC_ACCESS_DENIED"):
            await pg.execute_arrow(pg.engine_sql(f'SELECT doc FROM {SCHEMA}."Docs"'), bare)
    finally:
        c = await asyncpg.connect(ADMIN)
        await c.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        await c.close()


# Snowflake folds to upper case: `"docs"` is not DOCS there, even on a DuckDB backing.
async def test_snowflake_quoted_lower_case_is_another_table() -> None:
    duck = DuckDBAdapter(provider_id="back")
    duck.execute_ddl("CREATE TABLE docs (doc VARCHAR); INSERT INTO docs VALUES ('d');")
    sf = SnowflakeCortexAdapter(provider_id="sf", local_backing=duck)
    p = AuthPrincipal(user_id="n", allowed_catalogs=("docs",))
    for ok in ("SELECT doc FROM docs", 'SELECT doc FROM "DOCS"'):
        assert (await sf.execute_arrow(sf.engine_sql(ok), p)).num_rows == 1
    with pytest.raises(AccessRefusal, match=r"RBAC_ACCESS_DENIED: .*\"docs\""):
        await sf.execute_arrow(sf.engine_sql('SELECT doc FROM "docs"'), p)
    exact = AuthPrincipal(user_id="n", allowed_catalogs=('"docs"',))
    assert (await sf.execute_arrow(sf.engine_sql('SELECT doc FROM "docs"'), exact)).num_rows == 1
