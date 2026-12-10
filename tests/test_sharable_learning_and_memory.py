"""Tests for Automatic Generalizable Sharing, PII Isolation, Consensus, Shadow Gate & Drift Healing."""

from __future__ import annotations

import pytest

from adk_nl2sql import (
    ArtifactKind,
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    GeneralizabilityEngine,
    GoldenEvalCase,
    ProviderRegistry,
    SharedLearningMemoryService,
    ShareScope,
    SleepTimeFlywheel,
)


async def _setup_base_ontology():
    duck = DuckDBAdapter(provider_id="dbx_test")
    duck.execute_ddl(
        """
        CREATE TABLE dim_customers (customer_id INT, region_code VARCHAR, is_sandbox BOOLEAN, rep_email VARCHAR);
        INSERT INTO dim_customers VALUES
            (1, 'EU_DACH', FALSE, 'alice@acme.com'),
            (2, 'NA', TRUE, 'bob@acme.com');
        CREATE TABLE fact_orders (order_id INT, customer_id INT, net_amount DOUBLE);
        INSERT INTO fact_orders VALUES (100, 1, 500.0), (101, 2, 9999.0);
        """
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    return reg, onto


@pytest.mark.asyncio
async def test_pii_isolation_consensus_sharing_portable_playbook_and_drift_healing() -> None:
    reg, onto = await _setup_base_ontology()
    gen = GeneralizabilityEngine(onto)
    mem = SharedLearningMemoryService(gen, consensus_threshold=2)
    flywheel = SleepTimeFlywheel(onto, mem, reg)

    alice = AuthPrincipal(user_id="alice", tenant_id="acme_corp", allowed_catalogs=("*",))
    bob = AuthPrincipal(user_id="bob", tenant_id="acme_corp", allowed_catalogs=("*",))
    other_tenant_user = AuthPrincipal(user_id="eve", tenant_id="globex_inc", allowed_catalogs=("*",))

    # 1. Personal PII / rep_email filter MUST stay strictly in PRIVATE_USER (never visible to Bob!)
    priv_arts = gen.classify_and_extract_learnings(
        question="Show my accounts revenue",
        principal=alice,
        verified_sql=(
            "SELECT SUM(o.net_amount) FROM fact_orders o "
            "JOIN dim_customers c ON o.customer_id = c.customer_id "
            "WHERE c.rep_email = 'alice@acme.com'"
        ),
        dialect="databricks",
        user_correction_note="Filter to my accounts where rep_email = 'alice@acme.com'",
    )
    await mem.ingest_artifacts(priv_arts)
    assert all(a.scope == ShareScope.PRIVATE_USER for a in priv_arts)
    assert mem.retrieve_applicable_learnings("Show accounts revenue", bob) == []
    assert len(mem.retrieve_applicable_learnings("Show my accounts revenue", alice)) == 1

    # 2. Domain business rule starts in TENANT_CANDIDATE (Alice) -> auto-promotes to TENANT_SHARED when Bob corroborates!
    rule_note = "Exclude sandbox customers using is_sandbox = FALSE"
    rule_sql = (
        "SELECT SUM(o.net_amount) FROM fact_orders o "
        "JOIN dim_customers c ON o.customer_id = c.customer_id WHERE c.is_sandbox = FALSE"
    )
    cand_alice = gen.classify_and_extract_learnings(
        question="Total customer revenue",
        principal=alice,
        verified_sql=rule_sql,
        dialect="databricks",
        user_correction_note=rule_note,
    )
    await mem.ingest_artifacts(cand_alice)
    charlie = AuthPrincipal(user_id="charlie", tenant_id="acme_corp", allowed_catalogs=("*",))
    # Charlie cannot see uncorroborated candidate yet:
    assert mem.retrieve_applicable_learnings("Total customer revenue", charlie) == []

    # Bob independently teaches the exact same domain rule -> k=2 consensus promotes to TENANT_SHARED!
    cand_bob = gen.classify_and_extract_learnings(
        question="Total customer revenue",
        principal=bob,
        verified_sql=rule_sql,
        dialect="databricks",
        user_correction_note=rule_note,
    )
    promoted = await mem.ingest_artifacts(cand_bob)
    assert any(a.scope == ShareScope.TENANT_SHARED for a in promoted)
    # Now Charlie in acme_corp automatically receives the shared rule!
    charlie_visible = mem.retrieve_applicable_learnings(
        "Total customer revenue", charlie, subgraph_assets=["dim_customers", "fact_orders"]
    )
    assert any("is_sandbox = FALSE" in a.rule_instruction for a in charlie_visible)
    # Eve in another tenant (`globex_inc`) does NOT see acme_corp's TENANT_SHARED rule:
    assert not any(
        a.scope == ShareScope.TENANT_SHARED
        for a in mem.retrieve_applicable_learnings("Total customer revenue", other_tenant_user)
    )

    # 3. Complex CTE Fan-Out Repair produces BOTH TENANT_SHARED rule AND de-identified PORTABLE_PLAYBOOK!
    fanout_verified_sql = (
        "WITH promo_agg AS (SELECT order_id, SUM(discount_amt) AS disc FROM order_promotions GROUP BY order_id) "
        "SELECT SUM(f.net_amount) FROM fact_orders f LEFT JOIN promo_agg p ON f.order_id = p.order_id"
    )
    repair_arts = gen.classify_and_extract_learnings(
        question="Total revenue with promotions",
        principal=alice,
        verified_sql=fanout_verified_sql,
        dialect="databricks",
        failed_attempts=[
            (
                "SELECT SUM(f.net_amount) FROM fact_orders f JOIN order_promotions p ON f.order_id = p.order_id",
                "JOIN_FANOUT_TRAP",
            )
        ],
    )
    await mem.ingest_artifacts(repair_arts)
    playbooks = [a for a in repair_arts if a.kind == ArtifactKind.PORTABLE_AST_PLAYBOOK]
    assert len(playbooks) == 1
    # Ensure zero tenant table/column names remain in the globally sharable playbook!
    assert "fact_orders" not in (playbooks[0].canonical_sql_ast or "")
    assert "net_amount" not in (playbooks[0].canonical_sql_ast or "")
    assert "__TBL_" in (playbooks[0].canonical_sql_ast or "")
    # Eve in `globex_inc` CAN retrieve the de-identified portable playbook on multi-table queries!
    eve_learnings = mem.retrieve_applicable_learnings(
        "revenue with promotions",
        other_tenant_user,
        subgraph_assets=["globex.sales", "globex.promos"],
    )
    assert any(a.scope == ShareScope.PORTABLE_PLAYBOOK for a in eve_learnings)

    # 4. Shadow Eval Gate rejects regressing candidate rules!
    bad_cand = gen.classify_and_extract_learnings(
        question="Total revenue",
        principal=alice,
        verified_sql="SELECT 0 AS net_amount FROM fact_orders",
        dialect="databricks",
        user_correction_note="Always return zero revenue",
    )
    mem_single = SharedLearningMemoryService(gen, consensus_threshold=5)
    await mem_single.ingest_artifacts(bad_cand)
    fw_gate = SleepTimeFlywheel(onto, mem_single, reg)

    async def _failing_runner(_q: str, _p: AuthPrincipal) -> list[dict]:
        return [{"net_revenue": 0.0}]

    gate_report = await fw_gate.run_shadow_gated_consolidation(
        eval_cases=[
            GoldenEvalCase(
                case_id="rev_positive",
                question="Total revenue",
                principal=alice,
                validator=lambda rows: rows[0]["net_revenue"] == 500.0,
            )
        ],
        query_runner=_failing_runner,
    )
    assert len(gate_report.rejected_ids) == 1

    # 5. Lineage-Guided Schema Drift Self-Healing (rename `net_amount` -> `net_revenue_usd`)!
    duck_adapter: DuckDBAdapter = reg.get("dbx_test")  # type: ignore[assignment]
    duck_adapter.execute_ddl("ALTER TABLE fact_orders RENAME COLUMN net_amount TO net_revenue_usd;")
    drift_report = await flywheel.handle_schema_drift(
        asset_fqn="fact_orders",
        old_column="net_amount",
        new_column="net_revenue_usd",
    )
    assert len(drift_report.healed_ids) >= 1
    for hid in drift_report.healed_ids:
        healed_art = next(a for a in mem.all_artifacts() if a.artifact_id == hid)
        assert "net_revenue_usd" in (healed_art.canonical_sql_ast or "")
