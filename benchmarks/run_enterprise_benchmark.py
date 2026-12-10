"""Quantitative Benchmark: 85-Table Auto-Ontology, Multi-DB Federation, Accuracy & Latency Speedup."""

from __future__ import annotations

import asyncio
import json
import time

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DatabricksUnityAdapter,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    HistoricalQueryEvent,
    ProviderRegistry,
    SnowflakeCortexAdapter,
)


async def run_benchmark() -> dict[str, object]:
    dbx_back = DuckDBAdapter(provider_id="dbx_back")
    dbx_back.execute_ddl(
        """
        CREATE TABLE dim_customers (customer_id INT, customer_name VARCHAR, region_code VARCHAR, segment VARCHAR);
        INSERT INTO dim_customers VALUES
            (1, 'Siemens', 'EU_DACH', 'ENT'),
            (2, 'Vodafone', 'EU_MEA', 'ENT'),
            (3, 'Stripe', 'NA', 'ENT'),
            (4, 'NordicBank', 'EU_MEA', 'MM');

        CREATE TABLE fact_orders (
            order_id INT, customer_id INT, enterprise_id VARCHAR,
            order_date DATE, net_amount DOUBLE, is_deleted BOOLEAN
        );
        INSERT INTO fact_orders VALUES
            (1, 1, 'ENT-1', '2026-01-15', 1200.0, FALSE),
            (2, 2, 'ENT-2', '2026-02-20', 2400.0, FALSE),
            (3, 3, 'ENT-3', '2026-03-10', 3600.0, FALSE),
            (4, 4, 'ENT-4', '2026-04-05', 800.0, FALSE),
            (5, 1, 'ENT-1', '2025-05-11', 950.0, FALSE),
            (6, 2, 'ENT-2', '2025-09-18', 1450.0, FALSE),
            (7, 2, 'ENT-2', '2026-06-01', 50000.0, TRUE);

        CREATE TABLE order_promotions (promo_id INT, order_id INT, discount_amt DOUBLE);
        INSERT INTO order_promotions VALUES
            (10, 1, 100.0), (11, 1, 50.0), (12, 2, 200.0);
        """
    )
    # Add 80 distractor tables across catalog to exceed Genie's 50-table Space ceiling
    for i in range(80):
        dbx_back.execute_ddl(f"CREATE TABLE silver_event_log_{i} (event_id INT, metric_val DOUBLE);")

    dbx_back.add_query_history(
        [
            HistoricalQueryEvent(
                query_id="bi_cert_1",
                provider_id="databricks_lakehouse",
                sql="SELECT SUM(net_amount) AS net_revenue FROM fact_orders WHERE is_deleted = FALSE",
                is_certified_bi=True,
                execution_count=20,
            )
        ]
    )

    sf_back = DuckDBAdapter(provider_id="sf_back")
    sf_back.execute_ddl(
        """
        CREATE TABLE snowflake_cloud_usage (enterprise_id VARCHAR, compute_units DOUBLE);
        INSERT INTO snowflake_cloud_usage VALUES
            ('ENT-1', 310.0), ('ENT-2', 640.0), ('ENT-3', 920.0), ('ENT-4', 150.0);
        """
    )

    registry = ProviderRegistry()
    registry.register(
        DatabricksUnityAdapter(provider_id="databricks_lakehouse", local_backing=dbx_back),
        is_default=True,
    )
    registry.register(
        SnowflakeCortexAdapter(provider_id="snowflake_finance", local_backing=sf_back)
    )

    t_induce0 = time.perf_counter()
    ontology = await AutoOntologyInducer(registry).induce()
    induce_ms = round((time.perf_counter() - t_induce0) * 1000.0, 2)
    # Stage 4 asks for "EMEA": a steward-taught value alias (there are no built-in value synonyms).
    customers = next(a.asset_fqn for a in ontology.assets.values() if a.asset_fqn.endswith("dim_customers"))
    ontology.add_value_synonym("emea", customers, "region_code", "EU_MEA")

    engine = EnterpriseNL2SQLAgentEngine(registry=registry, ontology=ontology)
    alice = AuthPrincipal(user_id="alice", tenant_id="fortune100", allowed_catalogs=("*",))
    bob = AuthPrincipal(user_id="bob", tenant_id="fortune100", allowed_catalogs=("*",))

    # Measure PPR subgraph pruning latency across 84 tables
    t_ppr0 = time.perf_counter()
    for _ in range(20):
        sub = ontology.retrieve_subgraph(
            "What was net revenue and discount by region with promotions in 2026?", alice
        )
    avg_ppr_ms = round(((time.perf_counter() - t_ppr0) * 1000.0) / 20.0, 3)

    # Benchmark Progression: Cold Self-Repair -> Auto-Shared Single-Pass -> Tier-0 Cache -> Cross-Cloud
    cold_fanout = await engine.ask(
        "What was net revenue and discount by region with promotions in 2026?", principal=alice
    )
    warm_shared_bob = await engine.ask(
        "What was net revenue and discount by segment with promotions in 2026?", principal=bob
    )
    cold_val_mismatch = await engine.ask(
        "What was net revenue in DACH in 2026?", principal=alice
    )
    tier0_cached_bob = await engine.ask(
        "What was net revenue in EMEA in 2025?", principal=bob
    )
    federated_cross_cloud = await engine.ask(
        "Compare enterprise net revenue and cloud compute usage units", principal=alice
    )

    summary = {
        "total_catalog_tables": len(ontology.assets),
        "pruned_subgraph_tables": len(sub.assets),
        "ontology_induction_ms": induce_ms,
        "avg_ppr_subgraph_prune_ms": avg_ppr_ms,
        "runs": {
            "1_cold_1toN_fanout_self_repair_alice": {
                "path": cold_fanout.execution_path,
                "iterations": cold_fanout.iterations_used,
                "latency_ms": cold_fanout.latency_ms,
                "verified_2026_revenue": sum(r["net_revenue"] for r in cold_fanout.rows),
                "newly_shared_count": len(cold_fanout.newly_shared_learnings),
            },
            "2_warm_auto_shared_grain_rule_bob": {
                "path": warm_shared_bob.execution_path,
                "iterations": warm_shared_bob.iterations_used,
                "latency_ms": warm_shared_bob.latency_ms,
                "applied_shared_learnings": len(warm_shared_bob.applied_shared_learnings),
            },
            "3_cold_zero_row_value_repair_alice": {
                "path": cold_val_mismatch.execution_path,
                "iterations": cold_val_mismatch.iterations_used,
                "latency_ms": cold_val_mismatch.latency_ms,
                "rows": cold_val_mismatch.rows,
            },
            "4_tier0_skeleton_template_fast_path_bob": {
                "path": tier0_cached_bob.execution_path,
                "iterations": tier0_cached_bob.iterations_used,
                "latency_ms": tier0_cached_bob.latency_ms,
                "rows": tier0_cached_bob.rows,
            },
            "5_cross_cloud_databricks_snowflake_federation": {
                "path": federated_cross_cloud.execution_path,
                "providers": federated_cross_cloud.provider_ids,
                "latency_ms": federated_cross_cloud.latency_ms,
                "row_count": len(federated_cross_cloud.rows),
            },
        },
        "flywheel_dpo_pairs_harvested": len(engine.flywheel.dpo_dataset),
        "shared_artifacts_active": len(engine.memory.all_artifacts()),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    asyncio.run(run_benchmark())
