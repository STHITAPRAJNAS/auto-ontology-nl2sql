"""Tests for Hexagonal Multi-Provider Adapters, Semantic YAML Bi-Sync, and Cross-DB Federation."""

from __future__ import annotations

import pytest

from adk_nl2sql import (
    AuthPrincipal,
    CanonicalMetric,
    DatabricksUnityAdapter,
    DuckDBAdapter,
    FederatedQueryExecutor,
    PostgresRlsAdapter,
    ProviderRegistry,
    SnowflakeCortexAdapter,
)


@pytest.mark.asyncio
async def test_multi_provider_semantic_yaml_bisync_and_dialect_transpilation() -> None:
    metric = CanonicalMetric(
        metric_id="net_realized_revenue",
        display_name="Net Realized Revenue",
        synonyms=["realized sales", "net rev"],
        description="Completed order net revenue excluding voided transactions",
        canonical_sql_expr="SUM(CASE WHEN status = 'COMPLETED' THEN net_amount ELSE 0 END)",
        source_assets=["main.finance.fact_orders"],
        required_filters=["is_deleted = FALSE"],
        default_grain=["order_date", "region_code"],
    )

    # 1. Databricks Unity Catalog Metric Views YAML export + roundtrip import
    dbx_backing = DuckDBAdapter(provider_id="dbx_back")
    dbx = DatabricksUnityAdapter(provider_id="databricks_prod", local_backing=dbx_backing)
    dbx_report, _ = await dbx.sync_semantic_layer([metric])
    yaml_text = next(iter(dbx_report.exported_definitions.values()))
    assert "version: 0.1" in yaml_text
    assert "measures:" in yaml_text
    _, dbx_imported = await dbx.sync_semantic_layer([], import_payload=yaml_text)
    assert len(dbx_imported) == 1
    assert dbx_imported[0].metric_id == "net_realized_revenue"

    # 2. Snowflake Cortex Analyst semantic_model.yaml export + roundtrip import
    sf_backing = DuckDBAdapter(provider_id="sf_back")
    sf = SnowflakeCortexAdapter(provider_id="snowflake_fin", local_backing=sf_backing)
    sf_report, _ = await sf.sync_semantic_layer([metric])
    cortex_yaml = sf_report.exported_definitions["cortex_semantic_model.yaml"]
    assert "base_table:" in cortex_yaml
    _, sf_imported = await sf.sync_semantic_layer([], import_payload=cortex_yaml)
    assert len(sf_imported) == 1
    assert sf_imported[0].metric_id == "net_realized_revenue"

    # 3. PostgreSQL QUALIFY automatic lowering into window subquery
    pg_backing = DuckDBAdapter(provider_id="pg_back")
    pg_backing.execute_ddl(
        "CREATE TABLE accounts (id INT, region VARCHAR, arr DOUBLE);"
        "INSERT INTO accounts VALUES (1, 'NA', 500), (2, 'NA', 300), (3, 'EU', 400);"
    )
    pg = PostgresRlsAdapter(provider_id="postgres_crm", local_backing=pg_backing)
    qualify_sql = (
        "SELECT region, id, arr FROM accounts "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY region ORDER BY arr DESC) = 1"
    )
    transpiled_pg = pg.transpile_sql(qualify_sql, source_dialect="databricks")
    assert "QUALIFY" not in transpiled_pg.upper()
    tbl = await pg.execute_arrow(qualify_sql, AuthPrincipal(user_id="u1"))
    rows = sorted(tbl.to_pylist(), key=lambda r: r["region"])
    assert len(rows) == 2
    assert rows[0]["arr"] == 400.0
    assert rows[1]["arr"] == 500.0


@pytest.mark.asyncio
async def test_cross_provider_federated_arrow_join_databricks_and_snowflake() -> None:
    # Snowflake holds enterprise billing invoices
    sf_back = DuckDBAdapter(provider_id="sf_back")
    sf_back.execute_ddl(
        """
        CREATE TABLE fact_invoices (enterprise_id VARCHAR, billed_usd DOUBLE);
        INSERT INTO fact_invoices VALUES ('ENT-1', 150000.0), ('ENT-2', 90000.0);
        """
    )
    sf = SnowflakeCortexAdapter(provider_id="snowflake_fin", local_backing=sf_back)

    # Databricks holds Lakehouse DBU consumption telemetry
    dbx_back = DuckDBAdapter(provider_id="dbx_back")
    dbx_back.execute_ddl(
        """
        CREATE TABLE workspace_usage (enterprise_id VARCHAR, dbu_consumed DOUBLE);
        INSERT INTO workspace_usage VALUES ('ENT-1', 4200.0), ('ENT-2', 1800.0);
        """
    )
    dbx = DatabricksUnityAdapter(provider_id="databricks_prod", local_backing=dbx_back)

    registry = ProviderRegistry()
    registry.register(dbx, is_default=True)
    registry.register(sf)
    registry.bind_asset("fact_invoices", "snowflake_fin")
    registry.bind_asset("workspace_usage", "databricks_prod")

    fed = FederatedQueryExecutor(registry)
    sql = """
        SELECT i.enterprise_id, i.billed_usd, u.dbu_consumed
        FROM fact_invoices i
        JOIN workspace_usage u ON i.enterprise_id = u.enterprise_id
        ORDER BY i.billed_usd DESC
    """
    arrow_tbl, used_providers = await fed.execute_federated_sql(
        sql, principal=AuthPrincipal(user_id="exec_vp")
    )
    assert used_providers == ["databricks_prod", "snowflake_fin"]
    rows = arrow_tbl.to_pylist()
    assert len(rows) == 2
    assert rows[0] == {"enterprise_id": "ENT-1", "billed_usd": 150000.0, "dbu_consumed": 4200.0}
