"""End-to-End Google ADK 2.15+ NL2SQL Pipeline, Self-Learning Sharing, Tier-0 Cache & FastAPI Tests."""

from __future__ import annotations

import httpx
import pytest
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DatabricksUnityAdapter,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    HistoricalQueryEvent,
    ProviderRegistry,
    SnowflakeCortexAdapter,
    create_app,
)


async def _build_enterprise_multi_cloud_engine() -> EnterpriseNL2SQLAgentEngine:
    # 1. Databricks Unity Catalog Lakehouse (Orders, Customers, 1:N Promotions)
    dbx_back = DuckDBAdapter(provider_id="dbx_back")
    dbx_back.execute_ddl(
        """
        CREATE TABLE dim_customers (
            customer_id INT PRIMARY KEY,
            customer_name VARCHAR,
            region_code VARCHAR,
            segment VARCHAR
        );
        INSERT INTO dim_customers VALUES
            (1, 'Siemens Energy', 'EU_DACH', 'ENT'),
            (2, 'Vodafone Group', 'EU_MEA', 'ENT'),
            (3, 'Stripe Inc', 'NA', 'ENT');

        CREATE TABLE fact_orders (
            order_id INT PRIMARY KEY,
            customer_id INT,
            enterprise_id VARCHAR,
            order_date DATE,
            net_amount DOUBLE,
            is_deleted BOOLEAN
        );
        INSERT INTO fact_orders VALUES
            (101, 1, 'E-100', '2026-03-10', 1000.0, FALSE),
            (102, 2, 'E-200', '2026-04-15', 2000.0, FALSE),
            (103, 3, 'E-300', '2026-05-20', 3000.0, FALSE),
            (104, 1, 'E-100', '2025-06-01', 800.0, FALSE),
            (105, 1, 'E-100', '2026-07-01', 99999.0, TRUE);

        CREATE TABLE order_promotions (
            promo_id INT,
            order_id INT,
            discount_amt DOUBLE
        );
        INSERT INTO order_promotions VALUES
            (1, 101, 50.0),
            (2, 101, 30.0),
            (3, 102, 100.0);
        """
    )
    dbx_back.add_query_history(
        [
            HistoricalQueryEvent(
                query_id="h1",
                provider_id="databricks_lakehouse",
                sql=(
                    "SELECT SUM(net_amount) AS net_revenue "
                    "FROM fact_orders WHERE is_deleted = FALSE"
                ),
                is_certified_bi=True,
                execution_count=12,
            )
        ]
    )
    dbx = DatabricksUnityAdapter(provider_id="databricks_lakehouse", local_backing=dbx_back)

    # 2. Snowflake Cloud Data Warehouse (Telemetry / Compute Consumption)
    sf_back = DuckDBAdapter(provider_id="sf_back")
    sf_back.execute_ddl(
        """
        CREATE TABLE cloud_usage_telemetry (
            enterprise_id VARCHAR,
            usage_units DOUBLE
        );
        INSERT INTO cloud_usage_telemetry VALUES
            ('E-100', 520.0),
            ('E-200', 890.0),
            ('E-300', 1340.0);
        """
    )
    sf = SnowflakeCortexAdapter(provider_id="snowflake_warehouse", local_backing=sf_back)

    registry = ProviderRegistry()
    registry.register(dbx, is_default=True)
    registry.register(sf)

    ontology = await AutoOntologyInducer(registry).induce()
    return EnterpriseNL2SQLAgentEngine(registry=registry, ontology=ontology, model=OntologyAwareDeterministicLlm())


@pytest.mark.asyncio
async def test_adk_e2e_fanout_self_repair_cross_user_sharing_and_tier0_fast_path() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    alice = AuthPrincipal(user_id="alice", tenant_id="enterprise_alpha", allowed_catalogs=("*",))
    bob = AuthPrincipal(user_id="bob", tenant_id="enterprise_alpha", allowed_catalogs=("*",))

    # --- Turn 1 (Alice): Asks 1:N Fan-Out Query (Orders + Promotions) ---
    # Iteration 1 hits `JOIN_FANOUT_TRAP` in `before_tool_callback` (preventing 2x inflation of order 101's 1000.0!).
    # Iteration 2 self-repairs with `WITH promo_agg AS (... GROUP BY order_id)` -> exact net_revenue = 6000.0!
    r1 = await engine.ask(
        "What was net revenue and discount by region with promotions in 2026?",
        principal=alice,
    )
    assert r1.execution_path == "tier2_self_repaired"
    assert r1.iterations_used == 2
    # Exact un-inflated 2026 revenue: 1000 (EU_DACH) + 2000 (EU_MEA) + 3000 (NA) = 6000.0 (soft-deleted 99999 excluded!)
    total_rev = sum(row["net_revenue"] for row in r1.rows)
    total_disc = sum(row["total_discount"] for row in r1.rows)
    assert total_rev == 6000.0
    assert total_disc == 180.0  # 50 + 30 + 100
    assert len(r1.newly_shared_learnings) >= 2  # TENANT_SHARED grain rule + template + PORTABLE_PLAYBOOK!
    assert len(engine.flywheel.dpo_dataset) == 1
    assert not r1.trusted  # freshly generated SQL is never badged trusted

    # --- Turn 2 (Bob - Different User!): Asks a DIFFERENT grouping ("by segment") with promotions ---
    # Because Alice's `GRAIN_JOIN_RULE` & `PORTABLE_PLAYBOOK` were automatically shared across `enterprise_alpha`,
    # Bob succeeds on ITERATION 1 (`tier1_single_pass`) without hitting the fan-out trap!
    r2 = await engine.ask(
        "What was net revenue and discount by segment with promotions in 2026?",
        principal=bob,
    )
    assert r2.execution_path == "tier1_single_pass"
    assert r2.iterations_used == 1
    assert r2.rows[0]["net_revenue"] == 6000.0
    assert len(r2.applied_shared_learnings) >= 1

    # --- Turn 3 (Alice): 0-Row Literal Value Mismatch ("DACH" -> 'EU_DACH') Self-Repair & Auto-Share ---
    r3 = await engine.ask("What was net revenue in DACH in 2026?", principal=alice)
    assert r3.execution_path == "tier2_self_repaired"
    assert r3.iterations_used == 2
    assert r3.rows == [{"net_revenue": 1000.0}]
    # The template learned from r3 waits in quarantine until Alice confirms the answer.
    assert r3.pending_learnings
    for lid in r3.pending_learnings:
        await engine.memory.record_feedback(lid, alice, correct=True)

    # --- Turn 4 (Bob): Parameterized Skeleton Cache Fast-Path (<20ms, 0 LLM calls!) ---
    # Alice's verified template `"what was net revenue in __SLOT_VAL_REGION_CODE__ in __SLOT_YEAR_0__"`
    # + newly shared `'DACH' -> 'EU_DACH'` synonym serves Bob's 2025 DACH query in 0 LLM iterations!
    r4 = await engine.ask("What was net revenue in DACH in 2025?", principal=bob)
    assert r4.execution_path == "tier0_template_cache"
    assert r4.iterations_used == 0
    assert r4.rows == [{"net_revenue": 800.0}]
    assert r4.latency_ms < 50.0
    # Alice confirmed her own answer: shared for Tier-0, but not trusted without a steward.
    assert not r4.trusted and r4.trusted_source == ""


@pytest.mark.asyncio
async def test_adk_federated_cross_cloud_and_fastapi_surface() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    cfo = AuthPrincipal(user_id="cfo_user", tenant_id="enterprise_alpha", allowed_catalogs=("*",))
    app = create_app(engine, api_keys={"cfo-key": cfo})

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver",
        headers={"Authorization": "Bearer cfo-key"},
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["tables"] == 4

        # Cross-cloud federated query joining Databricks `fact_orders` + Snowflake `cloud_usage_telemetry`!
        resp = await client.post(
            "/v1/ask",
            json={"question": "Compare enterprise invoiced net revenue and cloud usage telemetry units"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["execution_path"] == "federated_multi_db"
        assert set(body["provider_ids"]) == {"databricks_lakehouse", "snowflake_warehouse"}
        assert len(body["rows"]) == 3


# A verified template that hits a function the deployment does not allow is not the template's
# fault (an admin may allow it later): no down-vote, as for the caller's missing table access.
@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["FUNCTION_NOT_ALLOWED", "TYPE_NOT_ALLOWED"])
async def test_tier0_template_refused_by_the_function_rule_is_not_down_voted(code: str) -> None:
    from adk_nl2sql.models import LinterIssue

    engine = await _build_enterprise_multi_cloud_engine()
    alice = AuthPrincipal(user_id="alice", tenant_id="enterprise_alpha", allowed_catalogs=("*",))
    bob = AuthPrincipal(user_id="bob", tenant_id="enterprise_alpha", allowed_catalogs=("*",))
    r3 = await engine.ask("What was net revenue in DACH in 2026?", principal=alice)
    for lid in r3.pending_learnings:
        await engine.memory.record_feedback(lid, alice, correct=True)

    real_lint, real_feedback, votes = engine.linter.lint, engine.memory.record_feedback, []

    def lint_once(*a, **k):
        engine.linter.lint = real_lint
        return [LinterIssue(code=code, severity="error", message="m", repair_hint="h")]

    async def spy(artifact_id, principal, correct):
        votes.append(correct)
        return await real_feedback(artifact_id, principal, correct=correct)

    engine.linter.lint, engine.memory.record_feedback = lint_once, spy
    r4 = await engine.ask("What was net revenue in DACH in 2025?", principal=bob)
    assert engine.linter.lint is real_lint  # the Tier-0 lint ran and was refused
    assert r4.execution_path != "tier0_template_cache" and False not in votes
