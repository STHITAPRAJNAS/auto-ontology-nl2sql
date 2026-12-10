"""Integration tests: learned artifacts persisted in real Postgres + pgvector via adk-memory-platform.

Needs the Docker container `nl2sql-postgres` (localhost:5435). Override with `NL2SQL_MEMORY_DSN`.
Skips cleanly when the database is unreachable.
"""

from __future__ import annotations

import os
import uuid

import pytest

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    GeneralizabilityEngine,
    ProviderRegistry,
    SharedLearningMemoryService,
    ShareScope,
)

pytestmark = pytest.mark.integration

DSN = os.environ.get(
    "NL2SQL_MEMORY_DSN", "postgresql://nl2sql:nl2sql_local@localhost:5435/nl2sql_memory"
)
RUN = uuid.uuid4().hex[:8]


@pytest.fixture
async def pg():
    asyncpg = pytest.importorskip("asyncpg")
    try:
        conn = await asyncpg.connect(DSN, timeout=3)
    except Exception as exc:  # noqa: BLE001 - any connection failure means "no DB here"
        pytest.skip(f"Postgres not reachable at {DSN}: {exc}")
    yield conn
    if await conn.fetchval("SELECT to_regclass('platform_playbooks')"):
        await conn.execute(
            "DELETE FROM platform_playbooks WHERE tenant_id LIKE $1", f"it_{RUN}_%"
        )
    await conn.close()


@pytest.fixture
async def gen():
    duck = DuckDBAdapter(provider_id="db1")
    duck.execute_ddl(
        "CREATE TABLE sales (id INT, region VARCHAR, amount DOUBLE, yr INT);"
        "INSERT INTO sales VALUES (1, 'north', 10.0, 2024);"
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    return GeneralizabilityEngine(await AutoOntologyInducer(reg).induce())


async def _open(gen):
    return await SharedLearningMemoryService.create(gen, dsn=DSN)


def _tenant(name: str) -> str:
    return f"it_{RUN}_{name}_{uuid.uuid4().hex[:6]}"


async def test_artifacts_survive_a_fresh_instance(pg, gen) -> None:
    alice = AuthPrincipal(user_id="alice", tenant_id=_tenant("persist"), allowed_catalogs=("*",))
    svc = await _open(gen)
    arts = gen.classify_and_extract_learnings(
        question="Revenue in 2024",
        principal=alice,
        verified_sql="SELECT SUM(amount) FROM sales WHERE yr = 2024",
        dialect="duckdb",
    )
    await svc.ingest_artifacts(arts)
    for a in arts:  # the author confirms the answer, which shares the template
        await svc.record_feedback(a.artifact_id, alice, correct=True)
    await svc.close()

    rows = await pg.fetch(
        "SELECT playbook_id FROM platform_playbooks WHERE tenant_id = $1", alice.tenant_id
    )
    assert {r["playbook_id"] for r in rows} == {a.artifact_id for a in arts}

    fresh = await _open(gen)
    try:
        hit = fresh.lookup_tier0_template(
            "Revenue in 2025", alice, gen._ontology.schema_version_hash()
        )
        assert hit is not None and "2025" in hit[1]
    finally:
        await fresh.close()


async def test_private_artifacts_are_tenant_isolated(pg, gen) -> None:
    alice = AuthPrincipal(user_id="alice", tenant_id=_tenant("a"), allowed_catalogs=("*",))
    alice_b = AuthPrincipal(user_id="alice", tenant_id=_tenant("b"), allowed_catalogs=("*",))
    svc = await _open(gen)
    priv = gen.classify_and_extract_learnings(
        question="Show my revenue",
        principal=alice,
        verified_sql="SELECT SUM(amount) FROM sales WHERE region = 'alice@x.com'",
        dialect="duckdb",
        user_correction_note="my rows are region = 'alice@x.com'",
    )
    assert priv and priv[0].scope == ShareScope.PRIVATE_USER
    await svc.ingest_artifacts(priv)
    await svc.close()

    fresh = await _open(gen)
    try:
        assert fresh.retrieve_applicable_learnings("Show my revenue", alice)
        # Same user id in another tenant sees nothing
        assert fresh.retrieve_applicable_learnings("Show my revenue", alice_b) == []
    finally:
        await fresh.close()


async def test_demotion_after_misses_persists(pg, gen) -> None:
    alice = AuthPrincipal(user_id="alice", tenant_id=_tenant("demote"), allowed_catalogs=("*",))
    svc = await _open(gen)
    arts = gen.classify_and_extract_learnings(
        question="Revenue in 2024",
        principal=alice,
        verified_sql="SELECT SUM(amount) FROM sales WHERE yr = 2024",
        dialect="duckdb",
    )
    await svc.ingest_artifacts(arts)
    tid = arts[0].artifact_id
    await svc.record_feedback(tid, alice, correct=True)  # author confirms -> shared
    await svc.record_feedback(tid, alice.model_copy(update={"user_id": "bob"}), correct=False)
    await svc.record_feedback(tid, alice.model_copy(update={"user_id": "carol"}), correct=False)
    await svc.close()

    fresh = await _open(gen)
    try:
        art = next(a for a in fresh.all_artifacts(include_invalidated=True) if a.artifact_id == tid)
        assert art.beta_misses == 2 and art.invalidated_at is not None
        assert (
            fresh.lookup_tier0_template("Revenue in 2024", alice, gen._ontology.schema_version_hash())
            is None
        )
    finally:
        await fresh.close()


async def test_delete_by_non_owner_is_refused(pg, gen) -> None:
    tenant = _tenant("del")
    alice = AuthPrincipal(user_id="alice", tenant_id=tenant, allowed_catalogs=("*",))
    bob = AuthPrincipal(user_id="bob", tenant_id=tenant, allowed_catalogs=("*",))
    svc = await _open(gen)
    arts = gen.classify_and_extract_learnings(
        question="Revenue in 2024",
        principal=alice,
        verified_sql="SELECT SUM(amount) FROM sales WHERE yr = 2024",
        dialect="duckdb",
    )
    await svc.ingest_artifacts(arts)
    aid = arts[0].artifact_id
    assert not await svc.delete_artifact(aid, bob)  # not visible to bob: reads as missing
    await svc.close()

    count = "SELECT count(*) FROM platform_playbooks WHERE tenant_id = $1 AND playbook_id = $2"
    assert await pg.fetchval(count, tenant, aid) == 1

    fresh = await _open(gen)
    try:
        assert await fresh.delete_artifact(aid, alice)
    finally:
        await fresh.close()
    assert await pg.fetchval(count, tenant, aid) == 0
