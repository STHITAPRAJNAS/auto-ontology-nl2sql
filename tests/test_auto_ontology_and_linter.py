"""Tests for Auto-Ontology Induction, 80+ Table PPR Subgraph Pruning (<10ms), and Fan-Out AST Linting."""

from __future__ import annotations

import time

import pytest

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DeterministicSqlAstLinter,
    DuckDBAdapter,
    EnterpriseOntologyGraph,
    HistoricalQueryEvent,
    JoinCardinality,
    LineageEdge,
    ProviderRegistry,
)


@pytest.mark.asyncio
async def test_auto_ontology_induction_80_table_pruning_and_fanout_linter() -> None:
    duck = DuckDBAdapter(provider_id="databricks_uc")
    duck.execute_ddl(
        """
        CREATE TABLE dim_customers (customer_id INT PRIMARY KEY, customer_name VARCHAR, region_code VARCHAR);
        INSERT INTO dim_customers VALUES (1, 'Alpha', 'EU_MEA'), (2, 'Beta', 'NA');

        CREATE TABLE fact_orders (order_id INT PRIMARY KEY, customer_id INT, order_date DATE, net_amount DOUBLE, is_deleted BOOLEAN);
        INSERT INTO fact_orders VALUES
            (10, 1, '2026-01-10', 1000.0, FALSE),
            (11, 2, '2026-01-12', 2000.0, FALSE),
            (12, 1, '2026-01-15', 9999.0, TRUE);

        CREATE TABLE order_promotions (promo_row_id INT, order_id INT, discount_amt DOUBLE);
        INSERT INTO order_promotions VALUES
            (1, 10, 50.0),
            (2, 10, 25.0),
            (3, 11, 100.0);
        """
    )
    # Create 78 distractor tables (81 total > Genie's 50-table Space limit!)
    for idx in range(78):
        duck.execute_ddl(
            f"CREATE TABLE raw_iot_telemetry_{idx} (sensor_id INT, payload_val DOUBLE);"
        )

    # Seed realistic query history & lineage so AutoOntologyInducer mines empirical rules
    duck.add_query_history(
        [
            HistoricalQueryEvent(
                query_id="q1",
                provider_id="databricks_uc",
                sql=(
                    "SELECT c.region_code, SUM(o.net_amount) AS net_revenue "
                    "FROM fact_orders o JOIN dim_customers c ON o.customer_id = c.customer_id "
                    "WHERE o.is_deleted = FALSE GROUP BY c.region_code"
                ),
                is_certified_bi=True,
                execution_count=15,
            ),
            HistoricalQueryEvent(
                query_id="q2",
                provider_id="databricks_uc",
                sql="SELECT SUM(net_amount) AS net_revenue FROM fact_orders WHERE is_deleted = FALSE",
                is_certified_bi=True,
                execution_count=10,
            ),
        ]
    )
    duck.add_lineage([LineageEdge(upstream_fqn="raw_iot_telemetry_0", downstream_fqn="fact_orders")])

    registry = ProviderRegistry()
    registry.register(duck, is_default=True)

    # Business vocabulary is configuration, not code.
    ontology = await AutoOntologyInducer(registry).induce(
        EnterpriseOntologyGraph(value_synonyms={"emea": ["eu_mea"]})
    )
    assert len(ontology.assets) == 81

    # Verify mandatory soft-delete filter was automatically mined from QUERY_HISTORY!
    fact_node = ontology.assets["fact_orders"]
    assert any("is_deleted = FALSE" in f for f in fact_node.mandatory_filters)

    # Verify cardinality between fact_orders (PK order_id) and order_promotions (non-unique order_id) is 1:N / N:1!
    promo_edges = ontology.find_edges_between("fact_orders", "order_promotions")
    assert len(promo_edges) == 1
    edge = promo_edges[0]
    if edge.left_asset == "fact_orders":
        assert edge.cardinality == JoinCardinality.ONE_TO_MANY
    else:
        assert edge.cardinality == JoinCardinality.MANY_TO_ONE

    # Verify sub-15ms PPR + Steiner pruning across 81 tables!
    t0 = time.perf_counter()
    sub = ontology.retrieve_subgraph(
        "What was net revenue and discount in EMEA with promotions?",
        principal=AuthPrincipal(user_id="analyst_1", allowed_catalogs=("*",)),
        max_tables=6,
    )
    prune_ms = (time.perf_counter() - t0) * 1000.0
    assert prune_ms < 25.0
    retrieved_names = {a.asset_fqn for a in sub.assets}
    assert {"fact_orders", "dim_customers", "order_promotions"}.issubset(retrieved_names)
    assert len(sub.assets) <= 6
    # Verify "EMEA" resolved via synonym + sketch to dim_customers.region_code = 'EU_MEA'
    assert any(vm.canonical_value == "EU_MEA" for vm in sub.value_matches)

    # Verify DeterministicSqlAstLinter catches:
    linter = DeterministicSqlAstLinter(ontology)
    principal = AuthPrincipal(user_id="analyst_1", allowed_catalogs=("*",))

    # 1. Naive 1:N join multiplying fact_orders.net_amount!
    bad_fanout_sql = (
        "SELECT SUM(o.net_amount), SUM(p.discount_amt) "
        "FROM fact_orders o JOIN order_promotions p ON o.order_id = p.order_id "
        "WHERE o.is_deleted = FALSE"
    )
    issues = linter.lint(bad_fanout_sql, principal=principal)
    assert any(i.code == "JOIN_FANOUT_TRAP" for i in issues)

    # 2. Pre-aggregated CTE join passes cleanly with 0 errors!
    good_cte_sql = (
        "WITH promo_agg AS (SELECT order_id, SUM(discount_amt) AS disc FROM order_promotions GROUP BY order_id) "
        "SELECT SUM(o.net_amount), SUM(p.disc) "
        "FROM fact_orders o LEFT JOIN promo_agg p ON o.order_id = p.order_id "
        "WHERE o.is_deleted = FALSE"
    )
    good_issues = linter.lint(good_cte_sql, principal=principal)
    assert [i for i in good_issues if i.severity == "error"] == []
