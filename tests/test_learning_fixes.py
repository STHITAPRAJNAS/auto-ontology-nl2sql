"""Regression tests for the learning-layer fixes (template slots, feedback, scoping, drift, codes)."""

from __future__ import annotations

import pytest
import sqlglot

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
from adk_nl2sql.learning.generalizability import QuestionSkeleton
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph

T = "tenant_a"
ALICE = AuthPrincipal(user_id="alice", tenant_id=T, allowed_catalogs=("*",))
BOB = AuthPrincipal(user_id="bob", tenant_id=T, allowed_catalogs=("*",))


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


async def _learn_confirmed(mem, gen, question, sql, principal=ALICE):
    """Ingest, then the author confirms the answer: only then is the template shared."""
    arts = _learn(gen, question, sql, principal=principal)
    await mem.ingest_artifacts(arts)
    for a in arts:
        if a.kind == ArtifactKind.VERIFIED_TEMPLATE:
            await mem.record_feedback(a.artifact_id, principal, correct=True)
    return arts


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
    await _learn_confirmed(mem, gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024")
    hit = mem.lookup_tier0_template("Revenue in 2025", BOB, onto.schema_version_hash())
    assert hit is not None and "2025" in hit[1] and "2024" not in hit[1]


async def test_misses_demote_then_invalidate_and_newer_sql_supersedes() -> None:
    _, onto, gen, mem = await _setup()
    h = onto.schema_version_hash()
    await _learn_confirmed(mem, gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024")
    art, _ = mem.lookup_tier0_template("Revenue in 2024", ALICE, h)

    await mem.record_feedback(art.artifact_id, BOB, correct=False)
    assert mem.lookup_tier0_template("Revenue in 2024", ALICE, h) is None  # demoted
    assert art.invalidated_at is None
    await mem.record_feedback(art.artifact_id, BOB, correct=False)
    assert art.invalidated_at is None  # the same user's repeat vote doesn't count
    await mem.record_feedback(art.artifact_id, AuthPrincipal(user_id="carol", tenant_id=T, allowed_catalogs=("*",)), correct=False)
    assert art.invalidated_at is not None  # a second distinct user retires it

    newer = "SELECT SUM(amount) - 0 FROM sales WHERE yr = 2024"
    await _learn_confirmed(mem, gen, "Revenue in 2024", newer, principal=BOB)
    hit = mem.lookup_tier0_template("Revenue in 2024", ALICE, h)
    assert hit is not None and "- 0" in hit[1]
    # Feedback is refused for principals of another tenant
    assert await mem.record_feedback(art.artifact_id, AuthPrincipal(user_id="eve", tenant_id="b", allowed_catalogs=("*",)), correct=False) is None


async def test_executed_template_waits_for_confirmation_or_consensus() -> None:
    _, onto, gen, mem = await _setup()
    h = onto.schema_version_hash()
    arts = _learn(gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024")
    tmpl = next(a for a in arts if a.kind == ArtifactKind.VERIFIED_TEMPLATE)
    assert not any(a.kind == ArtifactKind.PORTABLE_AST_PLAYBOOK for a in arts)  # ran != proven
    await mem.ingest_artifacts(arts)
    assert mem.lookup_tier0_template("Revenue in 2025", ALICE, h) is None  # quarantined
    assert tmpl.artifact_id not in {a.artifact_id for a in mem.list_visible(BOB)}
    # A second user independently reaching the same template is consensus.
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024", principal=BOB))
    assert mem.lookup_tier0_template("Revenue in 2025", ALICE, h) is not None


async def test_tier0_lookup_does_not_scan_all_artifacts() -> None:
    _, onto, gen, mem = await _setup()
    await _learn_confirmed(mem, gen, "Revenue in 2024", "SELECT SUM(amount) FROM sales WHERE yr = 2024")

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
    # Bob cannot see Alice's private learning, so it reads as missing (no existence oracle).
    assert not await mem.delete_artifact(pid, BOB)
    await mem.delete_memory(app_name="x", user_id="bob", memory_id=pid)
    assert any(a.artifact_id == pid for a in mem.all_artifacts())
    admin = AuthPrincipal(user_id="root", tenant_id=T, roles=("tenant_admin",), allowed_catalogs=("*",))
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


async def test_portable_playbook_keeps_no_tenant_text() -> None:
    # Comments, USING columns, STRUCT keys and dollar/hex strings are placeholders or dropped.
    _, _, gen, _ = await _setup()
    sql = ("WITH t AS (SELECT cust, COUNT(*) AS n FROM sales GROUP BY cust) /* vip: jane */ "
           "SELECT {'acme_key': s.amount} AS v, NULLIF(s.amount, 0) FROM sales s JOIN t USING (cust) "
           "WHERE s.note <> $$acme_lit$$")
    _, anon = gen.deidentify_to_portable_playbook(sql, dialect="duckdb")
    for leak in ("jane", "cust", "acme_key", "acme_lit", "amount", "note"):
        assert leak not in anon, (leak, anon)
    assert "GROUP BY" in anon and "USING (__COL_" in anon
    _, anon = gen.deidentify_to_portable_playbook(
        "SELECT NULLIF(a, 0) FROM t WHERE b = x'6a616e65'", dialect="sqlite")
    assert "6a616e65" not in anon and "1784770149" not in anon and "__STR_LIT__" in anon


async def test_portable_playbook_keeps_within_group_percentiles() -> None:
    _, _, gen, _ = await _setup()
    out = gen.deidentify_to_portable_playbook(
        "WITH t AS (SELECT region, SUM(amount) AS s FROM sales GROUP BY region) "
        "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.s) FROM t", dialect="postgres")
    assert out is not None and "WITHIN GROUP" in out[1] and "region" not in out[1], out
    _, anon = gen.deidentify_to_portable_playbook(
        "SELECT NULLIF(a, 0) FROM t WHERE b = U&'acme_lit'", dialect="postgres")
    assert "acme_lit" not in anon and "__STR_LIT__" in anon


async def test_portable_playbook_fails_closed_on_unknown_text() -> None:
    # A tenant UDF name (Anonymous function) is text the allow-list cannot vouch for.
    _, _, gen, _ = await _setup()
    assert gen.deidentify_to_portable_playbook(
        "SELECT acme_secret_udf(NULLIF(a, 0)) FROM t", dialect="duckdb") is None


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
    outsider = AuthPrincipal(user_id="x", tenant_id="other", allowed_catalogs=("*",))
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
    mallory = AuthPrincipal(user_id="mallory", tenant_id=T, allowed_catalogs=("*",))
    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", evil, principal=mallory, verified_by_execution=True))
    assert "* 0" not in mem.lookup_tier0_template("Revenue in 2024", ALICE, h)[1]

    await mem.ingest_artifacts(_learn(gen, "Revenue in 2024", evil, principal=mallory, verified_by_execution=True),
                               may_replace_shared=True)
    assert "* 0" in mem.lookup_tier0_template("Revenue in 2024", ALICE, h)[1]


# Security N2: a slot value is written as one literal, re-escaped for the engine.
def test_bound_slot_value_stays_one_literal_on_backslash_engines() -> None:
    gen = GeneralizabilityEngine(EnterpriseOntologyGraph())
    bound = gen.bind_template_slots("SELECT a FROM t WHERE s = '__SLOT_STR_1__'",
                                    QuestionSkeleton("q", {"__SLOT_STR_1__": "x\\' OR 1=1 --"}))
    for dialect in ("databricks", "snowflake"):
        run = sqlglot.transpile(bound, write=dialect)[0]
        where = sqlglot.parse_one(run, read=dialect).find(sqlglot.exp.EQ)
        assert where.expression.this == "x\\' OR 1=1 --", run


async def test_steward_taught_string_value_template_hits_tier0_and_rebinds() -> None:
    from google.adk.models.base_llm import BaseLlm

    from adk_nl2sql.agents import EnterpriseNL2SQLAgentEngine
    from adk_nl2sql.models import STEWARD_ROLE
    from adk_nl2sql.operations import NL2SQLOperations

    class FailIfCalledLlm(BaseLlm):
        model: str = "fail-if-called"

        async def generate_content_async(self, llm_request, stream: bool = False):  # pragma: no cover
            raise AssertionError("LLM must not be invoked on Tier-0 template hit")
            yield  # type: ignore[misc]

    reg, onto, _, _ = await _setup()
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=FailIfCalledLlm())
    ops = NL2SQLOperations(engine)
    steward = AuthPrincipal(
        user_id="sam", tenant_id=T, roles=("analyst", STEWARD_ROLE), allowed_catalogs=("*",)
    )

    # 1. Profiled string value ('north') in both question and SQL -> parameterized slot template
    await ops.teach(
        steward,
        "What was total sales in north?",
        "SELECT SUM(amount) AS total FROM sales WHERE region = 'north'",
    )
    r_north = await ops.ask(ALICE, "What was total sales in north?")
    assert r_north.execution_path == "tier0_template_cache" and r_north.trusted
    assert r_north.rows == [{"total": 10.0}]

    r_south = await ops.ask(BOB, "What was total sales in south?")
    assert r_south.execution_path == "tier0_template_cache" and r_south.trusted
    assert r_south.rows == [{"total": 20.0}]

    # 2. Profiled value mentioned in question but NOT as a literal in SQL -> exact 0-slot template only
    await ops.teach(
        steward,
        "Special id-1 lookup for north?",
        "SELECT SUM(amount) AS total FROM sales WHERE id = 1",
    )
    r_exact = await ops.ask(ALICE, "Special id-1 lookup for north?")
    assert r_exact.execution_path == "tier0_template_cache" and r_exact.rows == [{"total": 10.0}]
    sub_south = onto.retrieve_subgraph("Special id-1 lookup for south?", ALICE)
    assert (
        engine.memory.lookup_tier0_template(
            "Special id-1 lookup for south?",
            ALICE,
            onto.schema_version_hash(),
            value_matches=sub_south.value_matches,
        )
        is None
    )


def test_cli_resolves_postgres_schemas_from_flag_or_dsn_search_path() -> None:
    from adk_nl2sql.cli import _resolve_postgres_schemas

    assert _resolve_postgres_schemas("postgresql://u:p@localhost:5435/warehouse", []) == ("public",)
    assert _resolve_postgres_schemas(
        "postgresql://u:p@localhost:5435/warehouse?search_path=pg_catalog,sales,crm", []
    ) == ("sales", "crm")
    assert _resolve_postgres_schemas(
        "postgresql://u:p@localhost:5435/warehouse?search_path=sales", ["finance", "hr"]
    ) == ("finance", "hr")
