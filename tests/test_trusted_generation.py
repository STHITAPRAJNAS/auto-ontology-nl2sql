"""G2: an LLM-path answer is `trusted` only when its SQL is a steward's shared, gated template."""

from __future__ import annotations

import pytest
from fake_llm import make_function_call_response, make_text_response
from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine

from adk_nl2sql import AuthPrincipal
from adk_nl2sql.learning.memory_service import parse_sql, shows_only_visible_tables
from adk_nl2sql.models import ArtifactKind, ShareScope, utc_now_iso
from adk_nl2sql.ontology.ast_linter import physical_tables
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph
from adk_nl2sql.operations import STEWARD_ROLE, NL2SQLOperations, OperationError

# No known tables: stored SQL's tables are judged by name as written.
NO_ONTO = EnterpriseOntologyGraph()

STEWARD = AuthPrincipal(user_id="sam", tenant_id="acme", roles=["analyst", STEWARD_ROLE], allowed_catalogs=("*",))
ANALYST = AuthPrincipal(user_id="ana", tenant_id="acme", roles=["analyst"], allowed_catalogs=("*",))
OTHER_ANALYST = AuthPrincipal(user_id="bo", tenant_id="acme", roles=["analyst"], allowed_catalogs=("*",))
OTHER_TENANT = AuthPrincipal(user_id="zed", tenant_id="globex", roles=["analyst"], allowed_catalogs=("*",))

Q = "What was net revenue in 2026?"
SQL = ("SELECT SUM(o.net_amount) FROM fact_orders o "
       "WHERE YEAR(o.order_date) = 2026 AND o.is_deleted = FALSE")
# Same query, different text: keyword case and spacing must not matter (normalized AST).
SQL_RESTYLED = ("select sum(o.net_amount)   from fact_orders o "
                "where year(o.order_date) = 2026 and o.is_deleted = false")
SQL_UNFILTERED = "SELECT SUM(o.net_amount) FROM fact_orders o WHERE YEAR(o.order_date) = 2026"


def _script(engine, sql: str) -> None:
    """Fake LLM: call execute_verified_sql(sql) once, then summarize."""
    def policy(_req, _sys, tool_results):
        if tool_results:
            return make_text_response("Done.")
        return make_function_call_response("execute_verified_sql", sql=sql)
    engine._model.custom_policy = policy


async def _ask(ops, engine, principal, question, sql):
    _script(engine, sql)
    return await ops.ask(principal, question, disable_tier0_cache=True)


@pytest.mark.asyncio
async def test_llm_answer_matching_trusted_template_is_trusted() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    tmpl = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert len(tmpl) == 1
    assert tmpl[0].scope == ShareScope.TENANT_SHARED and tmpl[0].passed_regression_gate  # G2.1

    resp = await _ask(ops, engine, ANALYST, Q, SQL_RESTYLED)
    assert resp.execution_path == "tier1_single_pass"
    assert resp.trusted and resp.trusted_source == f"verified_template:{tmpl[0].artifact_id}"

    other = await _ask(ops, engine, ANALYST, "Show me the total net revenue for 2026", SQL)
    assert other.trusted and other.trusted_source == resp.trusted_source


@pytest.mark.asyncio
async def test_non_matching_or_candidate_is_untrusted() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)

    differs = await _ask(ops, engine, ANALYST, Q, SQL_UNFILTERED)
    assert differs.sql and not differs.trusted and differs.trusted_source == ""

    # Another tenant cannot see acme's template, so the same SQL earns no badge there.
    foreign = await _ask(ops, engine, OTHER_TENANT, Q, SQL)
    assert not foreign.trusted

    # A trusted turn must not leak its badge into the next, non-matching turn of the session.
    assert (await _ask(ops, engine, ANALYST, Q, SQL)).trusted
    assert not (await _ask(ops, engine, ANALYST, Q, SQL_UNFILTERED)).trusted


@pytest.mark.asyncio
async def test_analyst_taught_candidate_is_untrusted() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    first = await _ask(ops, engine, ANALYST, Q, SQL)  # stores an analyst's candidate template
    tmpl = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert not first.trusted
    assert tmpl and all(a.scope == ShareScope.TENANT_CANDIDATE for a in tmpl)

    # Corroboration promotes the candidate, but only after matching: this answer stays untrusted.
    resp = await _ask(ops, engine, OTHER_ANALYST, Q, SQL)
    assert resp.sql and not resp.trusted


async def _confirmed_candidate(voter: AuthPrincipal):
    """Engine where `voter`'s answer stored a candidate template and `voter` marked it correct
    (a candidate is visible only to its authors, so self-confirmation is the case to guard)."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await _ask(ops, engine, voter, Q, SQL)
    tmpl = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert len(tmpl) == 1 and tmpl[0].scope == ShareScope.TENANT_CANDIDATE
    await ops.answer_feedback(voter, tmpl[0].artifact_id, True)
    return engine, ops, engine.memory._artifacts[tmpl[0].artifact_id]


@pytest.mark.asyncio
async def test_self_confirmed_candidate_is_shared_but_untrusted() -> None:
    engine, ops, art = await _confirmed_candidate(ANALYST)
    assert art.scope == ShareScope.TENANT_SHARED and not art.passed_regression_gate
    _script(engine, SQL)
    cached = await ops.ask(ANALYST, Q)
    assert cached.execution_path == "tier0_template_cache" and not cached.trusted
    assert not (await _ask(ops, engine, ANALYST, Q, SQL)).trusted


@pytest.mark.asyncio
async def test_steward_confirmed_candidate_is_trusted() -> None:
    engine, ops, art = await _confirmed_candidate(STEWARD)
    assert art.scope == ShareScope.TENANT_SHARED and art.passed_regression_gate
    _script(engine, SQL)
    cached = await ops.ask(ANALYST, Q)
    assert cached.execution_path == "tier0_template_cache" and cached.trusted
    assert (await _ask(ops, engine, ANALYST, Q, SQL)).trusted


@pytest.mark.asyncio
async def test_failing_turn_does_not_repeat_prior_pending_learnings() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    _script(engine, SQL)
    good = await ops.ask(ANALYST, Q, session_id="s1", disable_tier0_cache=True)
    assert good.pending_learnings
    _script(engine, "SELECT no_such_column FROM fact_orders")
    bad = await ops.ask(ANALYST, "What is the bogus total?", session_id="s1", disable_tier0_cache=True)
    assert bad.pending_learnings == [] and bad.applied_shared_learnings == []


@pytest.mark.asyncio
async def test_different_sql_restarts_consensus() -> None:
    """R2-B2: two users, same question, different SQL -> no consensus, so not shared or trusted."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    doubled = SQL.replace("SUM(o.net_amount)", "SUM(o.net_amount) * 2")
    await _ask(ops, engine, ANALYST, Q, SQL)
    await _ask(ops, engine, OTHER_ANALYST, Q, doubled)
    tmpl = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert len(tmpl) == 1 and tmpl[0].scope == ShareScope.TENANT_CANDIDATE
    assert not tmpl[0].passed_regression_gate and tmpl[0].corroborating_users == ["bo"]
    third = AuthPrincipal(user_id="cy", tenant_id="acme", roles=["analyst"], allowed_catalogs=("*",))
    assert not (await _ask(ops, engine, third, Q, doubled)).trusted


@pytest.mark.asyncio
async def test_trusted_match_skips_other_tables_and_tracks_sql_changes(monkeypatch) -> None:
    """R2-B1: a template over other tables costs no parse; a changed template SQL is re-cached."""
    import sqlglot

    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    mem, h = engine.memory, engine.ontology.schema_version_hash()
    assert mem.find_trusted_template(SQL, "databricks", ANALYST, Q, current_schema_hash=h)

    calls = []
    real = sqlglot.parse_one
    monkeypatch.setattr(sqlglot, "parse_one", lambda *a, **k: calls.append(a) or real(*a, **k))
    other = "SELECT COUNT(*) FROM dim_customers"
    assert mem.find_trusted_template(other, "databricks", ANALYST, Q, current_schema_hash=h) is None
    assert len(calls) == 1  # only the incoming SQL; the fact_orders template is filtered out

    newer = SQL + " AND o.net_amount > 0"
    await ops.teach(STEWARD, Q, newer)  # steward replaces the template's SQL
    h = engine.ontology.schema_version_hash()
    assert mem.find_trusted_template(newer, "databricks", ANALYST, Q, current_schema_hash=h)
    assert mem.find_trusted_template(SQL, "databricks", ANALYST, Q, current_schema_hash=h) is None


def _template(engine):
    [t] = [a for a in engine.memory.all_artifacts(include_invalidated=True)
           if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    return t


@pytest.mark.asyncio
async def test_retired_template_revived_by_analyst_sql_is_not_trusted() -> None:
    """R3-B1: after a steward retires a trusted template, one analyst's different SQL replaces it
    as an ungated candidate; it must not be served or badged as trusted to the next user."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    art = _template(engine)
    await ops.answer_feedback(STEWARD, art.artifact_id, False)
    cy = AuthPrincipal(user_id="cy", tenant_id="acme", roles=["analyst"], allowed_catalogs=("*",))
    await ops.answer_feedback(cy, art.artifact_id, False)
    assert art.invalidated_at is not None

    doubled = SQL.replace("SUM(o.net_amount)", "SUM(o.net_amount) * 2")
    assert not (await _ask(ops, engine, ANALYST, Q, doubled)).trusted
    assert "* 2" in art.canonical_sql_ast and art.invalidated_at is None
    assert art.scope == ShareScope.TENANT_CANDIDATE and not art.passed_regression_gate
    assert art.corroborating_users == ["ana"] and art.feedback_by == []

    _script(engine, doubled)
    nxt = await ops.ask(OTHER_ANALYST, Q)  # Tier-0 must not serve it; the LLM answer is untrusted
    assert nxt.execution_path != "tier0_template_cache" and not nxt.trusted


@pytest.mark.asyncio
async def test_steward_teach_gates_a_self_confirmed_template() -> None:
    """R3-B1: a steward's teach of the same SQL, or of newer SQL, trusts a template an analyst
    had already shared by self-confirmation."""
    engine, ops, art = await _confirmed_candidate(ANALYST)
    assert art.scope == ShareScope.TENANT_SHARED and not art.passed_regression_gate
    await ops.teach(STEWARD, Q, SQL)
    assert art.passed_regression_gate
    assert (await _ask(ops, engine, OTHER_ANALYST, Q, SQL)).trusted

    newer = SQL + " AND o.net_amount > 0"
    await ops.teach(STEWARD, Q, newer)
    assert art.canonical_sql_ast.endswith("> 0") and art.passed_regression_gate
    assert (await _ask(ops, engine, OTHER_ANALYST, Q, newer)).trusted


@pytest.mark.asyncio
async def test_steward_correct_vote_gates_a_shared_template() -> None:
    """R3-B1: a steward's 'correct' vote trusts a shared, ungated template."""
    engine, ops, art = await _confirmed_candidate(ANALYST)
    await ops.answer_feedback(OTHER_ANALYST, art.artifact_id, True)
    assert not art.passed_regression_gate  # an analyst's vote does not
    await ops.answer_feedback(STEWARD, art.artifact_id, True)
    assert art.passed_regression_gate
    assert (await _ask(ops, engine, OTHER_ANALYST, Q, SQL)).trusted


@pytest.mark.asyncio
async def test_stale_schema_template_not_trusted() -> None:
    """R3-T1: a template taught against another schema version earns no badge."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    t = _template(engine)
    assert (await _ask(ops, engine, ANALYST, Q, SQL)).trusted
    engine.memory._artifacts[t.artifact_id].schema_version_hash = "stale"
    assert not (await _ask(ops, engine, ANALYST, Q, SQL)).trusted


@pytest.mark.asyncio
async def test_tier0_access_denied_is_not_a_wrong_vote() -> None:
    """G2: a caller who cannot see the template's tables does not count against it."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    art = _template(engine)
    narrow = AuthPrincipal(user_id="n", tenant_id="acme", roles=["analyst"],
                           allowed_catalogs=["dim_customers"])
    _script(engine, "SELECT COUNT(*) FROM dim_customers")
    await ops.ask(narrow, Q)
    assert art.beta_misses == 0 and art.feedback_by == [] and art.invalidated_at is None


@pytest.mark.asyncio
async def test_skeleton_takeover_drops_the_old_template_cache_entry() -> None:
    """G8: when another template takes over a skeleton, the old one's match cache is dropped."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    mem, old = engine.memory, _template(engine)
    assert old.artifact_id in mem._template_sql_cache
    new = old.model_copy(update={"artifact_id": "tmpl_takeover"})
    mem._artifacts[new.artifact_id] = new
    mem._reindex(new)
    assert old.artifact_id not in mem._template_sql_cache
    assert new.artifact_id in mem._template_sql_cache


@pytest.mark.asyncio
async def test_learning_sql_over_hidden_tables_is_not_shown() -> None:
    """G1: verified-SQL exemplars (prompt) and list_learnings hide SQL over tables the caller
    cannot see; a caller who sees every table still gets them."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    q = "net revenue by customer segment in 2026"
    sql = ("SELECT c.segment, SUM(o.net_amount) FROM fact_orders o JOIN dim_customers c "
           "ON o.customer_id = c.customer_id WHERE YEAR(o.order_date) = 2026 "
           "AND o.is_deleted = FALSE GROUP BY c.segment")
    await ops.teach(STEWARD, q, sql)
    narrow = AuthPrincipal(user_id="n", tenant_id="acme", roles=["analyst"],
                           allowed_catalogs=["dim_customers"])

    def shown(p):
        assets = [a.asset_fqn for a in engine.ontology.retrieve_subgraph(q, p).assets]
        prompt = " ".join(a.rule_instruction
                          for a in engine.memory.retrieve_applicable_learnings(q, p, assets))
        listed = " ".join(str(a["canonical_sql_ast"]) for a in ops.list_learnings(p))
        return "fact_orders" in prompt, "fact_orders" in listed

    assert shown(STEWARD) == (True, True)
    assert shown(narrow) == (False, False)

    # R4-M1: a CTE named like a table must not hide a qualified read of the real table.
    shadow = ("WITH fact_orders AS (SELECT 1 AS x FROM dim_customers) "
              "SELECT * FROM fact_orders JOIN main.fact_orders f ON 1 = 1")
    art = _template(engine).model_copy(update={"canonical_sql_ast": shadow, "referenced_columns": []})
    assert not shows_only_visible_tables(NO_ONTO, art, narrow)
    assert shows_only_visible_tables(NO_ONTO, art.model_copy(update={"canonical_sql_ast": shadow.replace(
        "JOIN main.fact_orders f ON 1 = 1", "")}), narrow)  # the CTE alone reads dim_customers
    refs = engine.generalizability._extract_referenced_columns(
        shadow.replace("SELECT *", "SELECT f.net_amount"), "duckdb")
    assert "fact_orders.net_amount" in refs  # generalizability uses the same rule


NARROW = AuthPrincipal(user_id="n", tenant_id="acme", roles=["analyst"], allowed_catalogs=["dim_customers"])
NARROW_2 = AuthPrincipal(user_id="n2", tenant_id="acme", roles=["analyst"],
                         allowed_catalogs=["dim_customers"])
NARROW_STEWARD = AuthPrincipal(user_id="ns", tenant_id="acme", roles=["analyst", STEWARD_ROLE],
                               allowed_catalogs=["dim_customers"])


@pytest.mark.asyncio
@pytest.mark.parametrize("catalogs", [("*",), ("globex",)])
async def test_portable_playbook_reaches_scoped_users(catalogs) -> None:
    """R4-B1: a de-identified playbook (tables `__TBL_n__`) reaches users with scoped access too."""
    engine = await _build_enterprise_multi_cloud_engine()
    gen, mem = engine.generalizability, engine.memory
    alice = AuthPrincipal(user_id="alice", tenant_id="acme", allowed_catalogs=("*",))
    sql = ("WITH promo_agg AS (SELECT order_id, SUM(discount_amt) AS disc FROM order_promotions "
           "GROUP BY order_id) SELECT SUM(f.net_amount) FROM fact_orders f "
           "LEFT JOIN promo_agg p ON f.order_id = p.order_id")
    arts = gen.classify_and_extract_learnings(
        question="Total revenue with promotions", principal=alice, verified_sql=sql,
        dialect="duckdb", failed_attempts=[(
            "SELECT SUM(f.net_amount) FROM fact_orders f JOIN order_promotions p "
            "ON f.order_id = p.order_id", "JOIN_FANOUT_TRAP")])
    await mem.ingest_artifacts(arts)
    pb = next(a for a in arts if a.kind == ArtifactKind.PORTABLE_AST_PLAYBOOK)
    eve = AuthPrincipal(user_id="eve", tenant_id="globex", allowed_catalogs=catalogs)
    got = mem.retrieve_applicable_learnings("revenue with promotions", eve,
                                            subgraph_assets=["globex.sales", "globex.promos"])
    assert pb.artifact_id in [a.artifact_id for a in got]
    assert pb.artifact_id in [a.artifact_id for a in mem.list_visible(eve)]


async def _learn_value_mapping(engine):
    """A zero-row repair over fact_orders whose filter column is unqualified in a two-table join."""
    bad = ("SELECT SUM(net_amount) FROM fact_orders JOIN order_promotions USING (order_id) "
           "WHERE enterprise_id = 'E100'")
    arts = engine.generalizability.classify_and_extract_learnings(
        question="net revenue for enterprise E100", principal=ANALYST,
        verified_sql=bad.replace("'E100'", "'E-100'"), dialect="duckdb",
        failed_attempts=[(bad, "ZERO_ROWS: try 'E-100'")])
    await engine.memory.ingest_artifacts(arts)
    [vm] = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VALUE_MAPPING]
    return vm


@pytest.mark.asyncio
async def test_value_mapping_from_hidden_table_is_not_shown() -> None:
    """R4-S1: a value rule learned over fact_orders (unqualified columns, two tables) is hidden
    from a dim_customers-only user, and a learning with no table evidence fails closed."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    vm = await _learn_value_mapping(engine)

    def shown(p):
        listed = " ".join(a["rule_instruction"] for a in ops.list_learnings(p))
        prompt = " ".join(a.rule_instruction for a in engine.memory.retrieve_applicable_learnings(
            "net revenue for enterprise E100", p, []))
        return "E-100" in listed, "E-100" in prompt

    both = AuthPrincipal(user_id="b", tenant_id="acme", roles=["analyst"],
                         allowed_catalogs=["fact_orders", "order_promotions"])
    assert shown(ANALYST) == (True, True)
    assert shown(both) == (True, True)  # the verified SQL names its tables
    assert shown(NARROW) == (False, False)
    bare = vm.model_copy(update={"canonical_sql_ast": None, "referenced_columns": []})
    assert not shows_only_visible_tables(NO_ONTO, bare, NARROW)


@pytest.mark.asyncio
async def test_feedback_on_template_over_hidden_tables_reads_as_missing() -> None:
    """R4-S2: users who cannot see a template's tables can neither probe for it nor vote on it."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    tid = _template(engine).artifact_id
    for who in (NARROW, NARROW_2, NARROW_STEWARD):
        for correct in (False, True):
            with pytest.raises(OperationError) as e:
                await ops.answer_feedback(who, tid, correct)
            assert e.value.status == 404
    t = _template(engine)
    assert t.invalidated_at is None and t.feedback_by == []
    assert (await ops.answer_feedback(ANALYST, tid, True))["recorded"] == "correct"


@pytest.mark.asyncio
async def test_steward_reteach_revives_retired_template() -> None:
    """R4 correctness N1: a steward re-teaching a retired template's exact SQL serves it again."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    t = _template(engine)
    t.invalidated_at = utc_now_iso()  # retired (e.g. by wrong votes)
    await engine.memory.save_artifact(t)
    h = engine.ontology.schema_version_hash()
    assert engine.memory.find_trusted_template(SQL, "databricks", ANALYST, Q, current_schema_hash=h) is None
    await ops.teach(STEWARD, Q, SQL)
    t = _template(engine)
    assert t.invalidated_at is None and t.feedback_by == [] and t.beta_misses == 0
    assert engine.memory.find_trusted_template(SQL, "databricks", ANALYST, Q, current_schema_hash=h)
    # An analyst's identical SQL does not revive a retired template.
    t.invalidated_at = utc_now_iso()
    await engine.memory.save_artifact(t)
    await _ask(ops, engine, ANALYST, Q, SQL)
    assert _template(engine).invalidated_at is not None


@pytest.mark.asyncio
async def test_search_memory_hides_learnings_over_tables() -> None:
    """R4 security N4: search_memory has no table grants for the caller, so it fails closed."""
    engine = await _build_enterprise_multi_cloud_engine()
    q = "net revenue for enterprise E100"
    await _learn_value_mapping(engine)
    assert engine.memory.retrieve_applicable_learnings(q, ANALYST, [])
    res = await engine.memory.search_memory(app_name="x", user_id="acme:ana", query=q)
    assert res.memories == []


@pytest.mark.asyncio
async def test_benchmarks_use_the_linter_table_rule() -> None:
    """R4 security N2 + delete visibility: a benchmark is visible only when the name as written is
    granted (linter rule), and one the caller cannot see cannot be deleted."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    bench = await ops.add_benchmark(STEWARD, "net revenue?", SQL)
    with pytest.raises(OperationError) as e:
        await ops.delete_benchmark(NARROW_STEWARD, bench["benchmark_id"])
    assert e.value.status == 404
    assert [b["benchmark_id"] for b in ops.list_benchmarks(STEWARD)] == [bench["benchmark_id"]]

    # `fact_orders` written unqualified, the asset lives at sales.fact_orders, grant is "sales":
    # the linter denies the written name, so the benchmark is hidden too.
    assets = engine.ontology.assets
    assets["sales.fact_orders"] = assets.pop("fact_orders").model_copy(
        update={"asset_fqn": "sales.fact_orders"})
    sales = AuthPrincipal(user_id="s", tenant_id="acme", roles=[STEWARD_ROLE], allowed_catalogs=["sales"])
    assert ops.list_benchmarks(sales) == []


@pytest.mark.asyncio
async def test_engine_close_closes_governance_when_memory_close_fails() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    closed = []

    class Gov:
        async def close(self) -> None:
            closed.append("gov")

    async def boom() -> None:
        raise ConnectionError("memory pool")

    engine.governance = Gov()
    engine.memory.close = boom
    with pytest.raises(ConnectionError):
        await engine.close()
    assert closed == ["gov"]


# --- round-5 mutation kills (M2, M5, M6, M13)
async def _taught():
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, Q, SQL)
    return engine, ops, _template(engine)


async def test_catalog_part_of_a_table_name_is_checked() -> None:
    """M2: `secret.sales.fact_orders` is checked as written, not as `sales.fact_orders`."""
    engine, ops, t = await _taught()
    sales = AuthPrincipal(user_id="s", tenant_id="acme", roles=["analyst"], allowed_catalogs=["sales"])
    other_catalog = "SELECT SUM(net_amount) FROM secret.sales.fact_orders"
    assert [n for n, _ in physical_tables(parse_sql(other_catalog, None))] == ["secret.sales.fact_orders"]
    assert not shows_only_visible_tables(NO_ONTO, 
        t.model_copy(update={"canonical_sql_ast": other_catalog, "referenced_columns": []}), sales)
    assert shows_only_visible_tables(NO_ONTO, t.model_copy(update={
        "canonical_sql_ast": "SELECT SUM(net_amount) FROM sales.fact_orders", "referenced_columns": []}), sales)
    codes = [i.code for i in engine.linter.lint(other_catalog, principal=sales, dialect="duckdb")]
    assert "RBAC_ACCESS_DENIED" in codes


async def test_unparseable_learning_sql_fails_closed() -> None:
    """M5: SQL that does not parse hides the learning even when its column refs are visible."""
    _, _, t = await _taught()
    bad = "SELECT FROM WHERE (("
    assert parse_sql(bad, None) is None
    assert not shows_only_visible_tables(NO_ONTO, t.model_copy(update={
        "canonical_sql_ast": bad, "referenced_columns": ["dim_customers.customer_id"]}), NARROW)


async def test_referenced_column_tables_are_checked_too() -> None:
    """M6: visible SQL does not unlock a learning whose referenced columns are on hidden tables."""
    _, _, t = await _taught()
    art = t.model_copy(update={"canonical_sql_ast": "SELECT COUNT(*) FROM dim_customers",
                               "referenced_columns": ["main.fact_orders.net_amount"]})
    assert not shows_only_visible_tables(NO_ONTO, art, NARROW)
    assert shows_only_visible_tables(NO_ONTO, 
        art.model_copy(update={"referenced_columns": ["dim_customers.customer_id"]}), NARROW)


async def test_one_analyst_wrong_vote_does_not_retire_a_template() -> None:
    """M13: one non-authority 'wrong' vote demotes but does not invalidate; a second user's does."""
    engine, ops, t = await _taught()
    t.alpha_hits = 1  # pinned: one miss then reaches the 0.5 floor (teach may record more hits)
    await ops.answer_feedback(ANALYST, t.artifact_id, False)
    after_one = _template(engine)
    # The reliability floor is already reached, so only the two-voter rule keeps it alive.
    assert (after_one.beta_misses, after_one.reliability <= 0.5) == (1, True)
    assert after_one.invalidated_at is None
    await ops.answer_feedback(OTHER_ANALYST, t.artifact_id, False)
    assert _template(engine).invalidated_at is not None
