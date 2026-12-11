"""Integration tests: steward governance (terms, metrics, status, instructions, benchmarks) survives
building a new engine against the same Postgres, stays tenant-scoped, and survives a refresh.

Needs the Docker container `nl2sql-postgres` (localhost:5435). Override with `NL2SQL_MEMORY_DSN`.
Skips cleanly when the database is unreachable.
"""

from __future__ import annotations

import os
import uuid

import pytest
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    HistoricalQueryEvent,
    ProviderRegistry,
)
from adk_nl2sql.governance_store import GovernanceStore
from adk_nl2sql.operations import STEWARD_ROLE, NL2SQLOperations, OperationError

pytestmark = pytest.mark.integration

DSN = os.environ.get(
    "NL2SQL_MEMORY_DSN", "postgresql://nl2sql:nl2sql_local@localhost:5435/nl2sql_memory"
)
RUN = uuid.uuid4().hex[:8]
METRIC = f"rev_{RUN}"
A = AuthPrincipal(user_id="sam", tenant_id=f"it_{RUN}_a", roles=["analyst", STEWARD_ROLE], allowed_catalogs=("*",))
B = AuthPrincipal(user_id="bo", tenant_id=f"it_{RUN}_b", roles=["analyst", STEWARD_ROLE], allowed_catalogs=("*",))


@pytest.fixture
async def pg():
    asyncpg = pytest.importorskip("asyncpg")
    try:
        conn = await asyncpg.connect(DSN, timeout=3)
    except Exception as exc:  # noqa: BLE001 - any connection failure means "no DB here"
        pytest.skip(f"Postgres not reachable at {DSN}: {exc}")
    yield conn
    if await conn.fetchval("SELECT to_regclass('nl2sql_governance')"):
        await conn.execute(
            "DELETE FROM nl2sql_governance WHERE item_id LIKE $1 OR tenant_id LIKE $2",
            f"%{RUN}%", f"it_{RUN}_%",
        )
    await conn.close()


async def _engine() -> tuple[NL2SQLOperations, GovernanceStore]:
    duck = DuckDBAdapter(provider_id="db1")
    duck.execute_ddl(
        "CREATE TABLE sales (id INT PRIMARY KEY, region VARCHAR, amount DOUBLE);"
        "INSERT INTO sales VALUES (1, 'north', 10.0), (2, 'south', 5.0);"
    )
    # A certified BI query whose alias collides with the steward metric id: the miner would reset it.
    duck.add_query_history([HistoricalQueryEvent(
        query_id="h1", provider_id="db1", sql=f"SELECT SUM(amount) AS {METRIC} FROM sales",
        is_certified_bi=True, execution_count=5,
    )])
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto,
                                         model=OntologyAwareDeterministicLlm())
    store = await GovernanceStore.attach(engine, DSN)
    return NL2SQLOperations(engine), store


@pytest.mark.asyncio
async def test_governance_survives_restart(pg) -> None:
    ops, store = await _engine()
    term = f"region_{RUN}"
    syn_alias = f"n_{RUN}"
    await ops.upsert_term(A, term, "Region", description="Sales territory",
                          columns=["sales.region"], status="draft")
    await ops.upsert_metric(A, METRIC, "Revenue", "SUM(amount) * 1", ["sales"])
    await ops.certify_term(A, term, "certified")
    await ops.add_value_synonym(A, syn_alias, "sales", "region", "north")
    await ops.set_instructions(A, ["Amounts are in EUR."])
    keep = await ops.add_benchmark(A, "Total sales?", "SELECT SUM(amount) FROM sales")
    drop = await ops.add_benchmark(A, "Count?", "SELECT COUNT(*) FROM sales")
    await ops.delete_benchmark(A, drop["benchmark_id"])
    await store.close()

    ops2, store2 = await _engine()
    try:
        onto = ops2.ontology
        assert onto.get_concept(term).cert_status.value == "certified"
        assert onto.get_concept(term).description == "Sales territory"
        assert onto.get_metric(METRIC).canonical_sql_expr == "SUM(amount) * 1"
        assert [vm.canonical_value for vm in onto.retrieve_subgraph(f"sales in {syn_alias}", A).value_matches] == ["north"]
        assert ops2.get_instructions(A) == ["Amounts are in EUR."]
        assert [b["benchmark_id"] for b in ops2.list_benchmarks(A)] == [keep["benchmark_id"]]

        await ops2.refresh_ontology(A)  # AC4: induction must not reset steward items
        assert onto.get_metric(METRIC).canonical_sql_expr == "SUM(amount) * 1"
        assert onto.get_concept(term).description == "Sales territory"
        assert [vm.canonical_value for vm in onto.retrieve_subgraph(f"sales in {syn_alias}", A).value_matches] == ["north"]
    finally:
        await store2.close()


@pytest.mark.asyncio
async def test_tenant_data_is_isolated(pg) -> None:
    ops, store = await _engine()
    await ops.set_instructions(A, ["Tenant A rule."])
    a_bench = await ops.add_benchmark(A, "Total?", "SELECT SUM(amount) FROM sales")
    assert ops.get_instructions(B) == [] and ops.list_benchmarks(B) == []
    with pytest.raises(OperationError) as nf:
        await ops.delete_benchmark(B, a_bench["benchmark_id"])
    assert nf.value.status == 404
    await ops.set_instructions(B, ["Tenant B rule."])
    await store.close()

    ops2, store2 = await _engine()
    try:
        assert ops2.get_instructions(A) == ["Tenant A rule."]
        assert ops2.get_instructions(B) == ["Tenant B rule."]
        assert ops2.list_benchmarks(B) == []
        rows = await pg.fetch(
            "SELECT tenant_id FROM nl2sql_governance WHERE kind = 'instructions' AND tenant_id LIKE $1",
            f"it_{RUN}_%",
        )
        assert {r["tenant_id"] for r in rows} == {A.tenant_id, B.tenant_id}
    finally:
        await store2.close()
