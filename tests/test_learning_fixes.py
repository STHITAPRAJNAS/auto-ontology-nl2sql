"""Regression tests for the learning-layer fixes (template slots, feedback, scoping, drift, codes)."""

from __future__ import annotations

import pytest

from adk_nl2sql import (
    ArtifactKind,
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    GeneralizabilityEngine,
    ProviderRegistry,
    SharedLearningMemoryService,
    ShareScope,
    SleepTimeFlywheel,
)

T = "tenant_a"
ALICE = AuthPrincipal(user_id="alice", tenant_id=T)
BOB = AuthPrincipal(user_id="bob", tenant_id=T)


async def _setup():
    duck = DuckDBAdapter(provider_id="db1")
    duck.execute_ddl(
        """
        CREATE TABLE sales (id INT, region VARCHAR, amount DOUBLE, yr INT);
        INSERT INTO sales VALUES (1, 'north', 10.0, 2024), (2, 'south', 20.0, 2025);
        CREATE TABLE refunds (id INT, sale_id INT, amount DOUBLE);
        INSERT INTO refunds VALUES (1, 1, 2.0);
        """
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    gen = GeneralizabilityEngine(onto)
    return reg, onto, gen, SharedLearningMemoryService(gen)


def _learn(gen, question, sql, principal=ALICE, **kw):
    return gen.classify_and_extract_learnings(
        question=question, principal=principal, verified_sql=sql, dialect="duckdb", **kw
    )


async def test_masked_slot_without_sql_literal_is_never_served() -> None:
    _, onto, gen, mem = await _setup()
    arts = _learn(
        gen,
        "Revenue in 2024 Q1",
        "SELECT SUM(amount) FROM sales WHERE yr = 2024 AND id < 100",
    )
    assert not any(a.kind == ArtifactKind.VERIFIED_TEMPLATE for a in arts)
    await mem.ingest_artifacts(arts)
    assert mem.lookup_tier0_template("Revenue in 2024 Q2", ALICE, onto.schema_version_hash()) is None

    # A slot that does map to a literal is parameterized and re-bound.
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024"))
    hit = mem.lookup_tier0_template("Revenue in 2025", BOB, onto.schema_version_hash())
    assert hit is not None and "2025" in hit[1] and "2024" not in hit[1]


async def test_misses_demote_then_invalidate_and_newer_sql_supersedes() -> None:
    _, onto, gen, mem = await _setup()
    h = onto.schema_version_hash()
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024"))
    art, _ = mem.lookup_tier0_template("Revenue in 2024", ALICE, h)

    await mem.record_feedback(art.artifact_id, BOB, correct=False)
    assert mem.lookup_tier0_template("Revenue in 2024", ALICE, h) is None  # demoted
    assert art.invalidated_at is None
    await mem.record_feedback(art.artifact_id, BOB, correct=False)
    assert art.invalidated_at is None  # the same user's repeat vote doesn't count
    await mem.record_feedback(art.artifact_id, AuthPrincipal(user_id="carol", tenant_id=T), correct=False)
    assert art.invalidated_at is not None  # a second distinct user retires it

    newer = "SELECT SUM(amount) - 0 FROM sales WHERE yr = 2024"
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", newer, principal=BOB))
    hit = mem.lookup_tier0_template("Revenue in 2024", ALICE, h)
    assert hit is not None and "- 0" in hit[1]
    # Feedback is refused for principals of another tenant
    assert await mem.record_feedback(art.artifact_id, AuthPrincipal(user_id="eve", tenant_id="b"), correct=False) is None


async def test_tier0_lookup_does_not_scan_all_artifacts() -> None:
    _, onto, gen, mem = await _setup()
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024"))

    class NoScan(dict):
        def values(self):  # type: ignore[override]
            raise AssertionError("full scan")

    mem._artifacts = NoScan(mem._artifacts)
    assert mem.lookup_tier0_template("Revenue in 2025", ALICE, onto.schema_version_hash()) is not None


async def test_only_owner_or_tenant_admin_may_delete() -> None:
    _, _, gen, mem = await _setup()
    priv = _learn(
        gen,
        "Show my revenue",
        "SELECT SUM(amount) FROM sales WHERE region = 'alice@x.com'",
        user_correction_note="my rows are region = 'alice@x.com'",
    )
    await mem.ingest_artifacts(priv)
    pid = priv[0].artifact_id
    assert priv[0].scope == ShareScope.PRIVATE_USER
    with pytest.raises(PermissionError):
        await mem.delete_artifact(pid, BOB)
    with pytest.raises(PermissionError):
        await mem.delete_memory(app_name="x", user_id="bob", memory_id=pid)
    admin = AuthPrincipal(user_id="root", tenant_id=T, roles=("tenant_admin",))
    assert await mem.delete_artifact(pid, admin)
    assert all(a.artifact_id != pid for a in mem.all_artifacts(include_invalidated=True))


async def test_empty_eval_suite_promotes_nothing() -> None:
    reg, onto, gen, mem = await _setup()
    await mem.ingest_artifacts(
        _learn(gen, "Total revenue", "SELECT SUM(amount) FROM sales", user_correction_note="exclude refunds")
    )

    async def _runner(_q, _p):
        return []

    report = await SleepTimeFlywheel(onto, mem, reg).run_shadow_gated_consolidation([], _runner)
    assert report.promoted_ids == []
    assert all(a.scope == ShareScope.TENANT_CANDIDATE for a in mem.all_artifacts())


async def test_drift_renames_column_only_in_drifted_table() -> None:
    reg, onto, gen, mem = await _setup()
    sql = "SELECT s.amount, r.amount FROM sales s JOIN refunds r ON s.id = r.sale_id WHERE s.yr = 2024"
    await mem.ingest_artifacts(_learn(gen, "sales vs refunds in 2024", sql))
    reg.get("db1").execute_ddl("ALTER TABLE sales RENAME COLUMN amount TO gross;")  # type: ignore[attr-defined]
    report = await SleepTimeFlywheel(onto, mem, reg).handle_schema_drift(
        asset_fqn="sales", old_column="amount", new_column="gross"
    )
    assert report.healed_ids
    healed = next(a for a in mem.all_artifacts() if a.artifact_id == report.healed_ids[0])
    assert "s.gross" in healed.canonical_sql_ast and "r.amount" in healed.canonical_sql_ast


async def test_failure_text_is_not_learned_only_structured_codes() -> None:
    _, _, gen, _ = await _setup()
    good = "SELECT SUM(amount) FROM sales WHERE region = 'north'"
    bad = "SELECT SUM(amount) FROM sales WHERE region = 'North'"
    for reason in ("[RUNTIME_SQL_ERROR] DUPLICATE key; result EMPTY", "nothing matched, EMPTY set"):
        kinds = {a.kind for a in _learn(gen, "north revenue", good, failed_attempts=[(bad, reason)])}
        assert ArtifactKind.GRAIN_JOIN_RULE not in kinds and ArtifactKind.VALUE_MAPPING not in kinds
    kinds = {a.kind for a in _learn(gen, "north revenue", good, failed_attempts=[(bad, "ZERO_ROWS: try 'north'")])}
    assert ArtifactKind.VALUE_MAPPING in kinds


async def test_portable_playbook_masks_numbers_ctes_and_aliases() -> None:
    _, _, gen, _ = await _setup()
    sql = (
        "WITH region_totals AS (SELECT region, SUM(amount) AS total_amt FROM sales GROUP BY region) "
        "SELECT rt.region, rt.total_amt FROM region_totals rt WHERE rt.total_amt > 1234 AND rt.region <> 'x'"
    )
    _, anon = gen.deidentify_to_portable_playbook(sql, dialect="duckdb")
    for leak in ("region_totals", "rt.", "total_amt", "1234", "sales", "amount"):
        assert leak not in anon, leak
    assert "__CTE_1__" in anon and "__NUM_LIT__" in anon


async def test_taught_sql_is_unverified_and_one_author_cannot_reach_consensus() -> None:
    _, _, gen, mem = await _setup()
    taught = _learn(gen, "Total revenue", "SELECT SUM(amount) FROM sales", user_correction_note="exclude refunds")
    assert taught and all(not a.verified_by_execution for a in taught)
    forged = [a.model_copy(update={"corroborating_users": ["alice", "x", "y"]}) for a in taught]
    promoted = await mem.ingest_artifacts(forged)
    promoted += await mem.ingest_artifacts(taught)
    assert promoted == []
    assert all(a.scope == ShareScope.TENANT_CANDIDATE for a in mem.all_artifacts())
    await mem.ingest_artifacts(_learn(gen, "Total revenue", "SELECT SUM(amount) FROM sales", principal=BOB, user_correction_note="exclude refunds"))
    assert all(a.scope == ShareScope.TENANT_SHARED for a in mem.all_artifacts() if a.kind == ArtifactKind.METRIC_FILTER_RULE)



async def test_portable_playbook_demotion_needs_platform_admin() -> None:
    _, _, _, mem = await _setup()
    from adk_nl2sql.models import LearnedArtifact

    art = LearnedArtifact(
        artifact_id="pb1", kind=ArtifactKind.PORTABLE_AST_PLAYBOOK, scope=ShareScope.PORTABLE_PLAYBOOK,
        tenant_id="*", author_user_id="sys", title="t", trigger_skeleton="t", rule_instruction="r",
    )
    mem._artifacts["pb1"] = art
    outsider = AuthPrincipal(user_id="x", tenant_id="other")
    with pytest.raises(PermissionError):
        await mem.record_feedback("pb1", outsider, correct=False)
    assert art.beta_misses == 0
    assert "pb1" in [a.artifact_id for a in mem.list_visible(outsider)]


async def test_only_steward_may_replace_shared_template_sql() -> None:
    _, onto, gen, mem = await _setup()
    h = onto.schema_version_hash()
    sql = "SELECT SUM(amount) FROM sales WHERE yr = 2024"
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", sql))
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", sql, principal=BOB))  # consensus -> shared
    art, _ = mem.lookup_tier0_template("Revenue in 2024", ALICE, h)
    assert art.scope == ShareScope.TENANT_SHARED

    evil = "SELECT SUM(amount) * 0 FROM sales WHERE yr = 2024"
    mallory = AuthPrincipal(user_id="mallory", tenant_id=T)
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", evil, principal=mallory, verified_by_execution=True))
    assert "* 0" not in mem.lookup_tier0_template("Revenue in 2024", ALICE, h)[1]

    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", evil, principal=mallory, verified_by_execution=True),
                               may_replace_shared=True)
    assert "* 0" in mem.lookup_tier0_template("Revenue in 2024", ALICE, h)[1]
