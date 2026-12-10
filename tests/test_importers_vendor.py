"""Cortex Analyst YAML, Genie space JSON and LookML importers, called directly on an ontology.
Samples follow the vendors' published field names (see the importer docstrings)."""

from __future__ import annotations

import json

import pytest
from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine

from adk_nl2sql.adapters.semantic_importers import (
    import_cortex_yaml,
    import_genie_space,
    import_lookml,
)

CORTEX_YAML = """
name: sales
tables:
  - name: orders
    description: One row per order
    base_table: {database: lake, schema: sales, table: fact_orders}
    dimensions:
      - {name: customer_key, expr: customer_id, data_type: NUMBER}
    time_dimensions:
      - {name: ordered_on, expr: order_date, data_type: DATE}
    facts:
      - {name: order_value, expr: net_amount, description: Order value after discounts}
      - {name: deleted_flag, expr: is_deleted}
    metrics:
      - {name: total_value, expr: SUM(order_value), description: Gross order value}
  - name: customers
    base_table: {database: lake, schema: sales, table: dim_customers}
    dimensions:
      - {name: customer_key, expr: customer_id}
      - {name: region, expr: region_code, description: Sales region}
  - name: ghosts
    base_table: {database: lake, schema: sales, table: not_a_table}
relationships:
  - name: orders_to_customers
    left_table: orders
    right_table: customers
    relationship_columns:
      - {left_column: customer_key, right_column: customer_key}
  - name: asof_rel
    left_table: orders
    right_table: customers
    relationship_columns:
      - {left_column: ordered_on, right_column: customer_key, type: asof}
metrics:
  - {name: value_per_customer, expr: orders.total_value / 2}
verified_queries:
  - name: revenue_2026
    question: What was net revenue in 2026?
    sql: SELECT SUM(o.order_value) FROM __orders AS o WHERE YEAR(o.ordered_on) = 2026 AND o.deleted_flag = FALSE
    verified_by: steward
  - name: ghost_query
    question: How many ghosts?
    sql: SELECT COUNT(*) FROM __ghosts
"""

GENIE_SPACE = {
    "version": 2,
    "config": {"sample_questions": [{"id": "a" * 32, "question": ["Revenue?"]}]},
    "data_sources": {"tables": [
        {"identifier": "lake.sales.fact_orders", "description": ["Orders ", "fact table"]},
        {"identifier": "lake.sales.not_a_table"},
    ]},
    "instructions": {
        "text_instructions": [{"id": "b" * 32, "content": [
            "Fiscal year starts in April.\n", "Exclude deleted orders.\n"]}],
        "example_question_sqls": [
            {"id": "c" * 32, "question": ["What was net revenue ", "in 2026?"],
             "sql": ["SELECT SUM(net_amount)\n", "FROM fact_orders\n",
                     "WHERE YEAR(order_date) = 2026 AND is_deleted = FALSE"]},
            {"id": "d" * 32, "question": ["Revenue for a region"],
             "sql": ["SELECT SUM(net_amount) FROM fact_orders WHERE region = :region"],
             "parameters": [{"name": "region", "type_hint": "STRING"}]},
        ],
    },
}

LOOKML = """
view: orders {
  sql_table_name: lake.sales.fact_orders ;;
  description: "One row per order"
  dimension: order_id { primary_key: yes sql: ${TABLE}.order_id ;; }
  dimension: customer { sql: ${TABLE}.customer_id ;; }
  dimension: amount { sql: ${TABLE}.net_amount ;; description: "Order value after discounts" }
  measure: revenue { type: sum sql: ${amount} ;; description: "Net revenue" }
  measure: order_count { type: count }
  measure: live_revenue { type: sum sql: ${amount} ;; filters: [is_deleted: "no"] }
  measure: margin { type: number sql: ${revenue} * 0.2 ;; }
}
view: customers {
  sql_table_name: dim_customers ;;
  dimension: id { primary_key: yes sql: ${TABLE}.customer_id ;; }
  dimension: region_code { description: "Sales region" }
}
view: ghost { sql_table_name: lake.sales.not_a_table ;; }
explore: orders {
  join: customers {
    sql_on: ${orders.customer} = ${customers.id} ;;
    relationship: many_to_one
  }
}
"""


def _asset(engine, name):
    return next(a for f, a in engine.ontology.assets.items() if f.endswith(name))


@pytest.mark.asyncio
async def test_import_cortex_yaml() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    res = import_cortex_yaml(engine.ontology, CORTEX_YAML, dialect="duckdb")
    assert (res["tables"], res["joins"], res["metrics"]) == (2, 1, 1)
    assert any("not_a_table': not in catalog" in s for s in res["skipped"])
    assert any("value_per_customer" in s and "derived" in s for s in res["skipped"])
    assert any("asof_rel" in s for s in res["skipped"])
    assert any("ghost_query" in s and "not in catalog" in s for s in res["skipped"])
    orders = _asset(engine, "fact_orders")
    assert orders.description == "One row per order"
    assert orders.columns["net_amount"].comment == "Order value after discounts"
    assert _asset(engine, "dim_customers").columns["region_code"].comment == "Sales region"
    assert res["metric_ids"] == ["total_value"]
    assert engine.ontology.get_metric("total_value").canonical_sql_expr == "SUM(net_amount)"
    assert any(e.left_col == "customer_id" and e.right_asset.endswith("dim_customers")
               for e in engine.ontology.join_edges)
    [(name, question, sql)] = res["curated"]
    assert (name, question) == ("revenue_2026", "What was net revenue in 2026?")
    assert "fact_orders AS o" in sql and "o.net_amount" in sql and "o.is_deleted" in sql
    assert "__orders" not in sql and res["instructions"] == []


@pytest.mark.asyncio
async def test_import_genie_space() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    res = import_genie_space(engine.ontology, json.dumps(GENIE_SPACE), dialect="duckdb")
    assert res["tables"] == 1
    assert any("not_a_table': not in catalog" in s for s in res["skipped"])
    assert _asset(engine, "fact_orders").description == "Orders fact table"
    assert res["instructions"] == ["Fiscal year starts in April.", "Exclude deleted orders."]
    [(name, question, sql)] = res["curated"]
    assert (name, question) == ("c" * 32, "What was net revenue in 2026?")
    assert sql.startswith("SELECT SUM(net_amount) FROM fact_orders WHERE")
    assert any("d" * 32 in s and "parameterized" in s for s in res["skipped"])
    assert res["metric_ids"] == []


@pytest.mark.asyncio
async def test_import_lookml() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    res = import_lookml(engine.ontology, LOOKML)
    assert (res["tables"], res["joins"], res["metrics"]) == (2, 1, 2)
    assert any("not_a_table': not in catalog" in s for s in res["skipped"])
    assert any("live_revenue" in s and "filtered" in s for s in res["skipped"])
    assert any("margin" in s and "'number'" in s for s in res["skipped"])
    orders = _asset(engine, "fact_orders")
    assert orders.description == "One row per order"
    assert orders.columns["net_amount"].comment == "Order value after discounts"
    assert _asset(engine, "dim_customers").columns["region_code"].comment == "Sales region"
    assert sorted(res["metric_ids"]) == ["orders.order_count", "orders.revenue"]
    assert engine.ontology.get_metric("orders.revenue").canonical_sql_expr == "SUM(net_amount)"
    assert engine.ontology.get_metric("orders.order_count").canonical_sql_expr == "COUNT(*)"
    edge = next(e for e in engine.ontology.join_edges
                if e.left_asset.endswith("fact_orders") and e.right_asset.endswith("dim_customers")
                and e.left_col == "customer_id")
    assert edge.right_col == "customer_id" and edge.cardinality.value == "N:1"
    assert res["curated"] == [] and res["instructions"] == []


@pytest.mark.asyncio
async def test_blind_steward_imports_no_tables() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    blind = lambda _fqn: False  # noqa: E731
    for res in (import_cortex_yaml(engine.ontology, CORTEX_YAML, can_access=blind),
                import_genie_space(engine.ontology, json.dumps(GENIE_SPACE), can_access=blind),
                import_lookml(engine.ontology, LOOKML, can_access=blind)):
        assert res["tables"] == 0 and res["joins"] == 0 and res["metrics"] == 0
        assert any("fact_orders': not in catalog" in s for s in res["skipped"])
    # Cortex verified queries over hidden tables are dropped, never handed on to be stored.
    assert import_cortex_yaml(engine.ontology, CORTEX_YAML, can_access=blind)["curated"] == []


def test_lookml_parse_error_is_syntax_error() -> None:
    # The operation maps this to a 400; pin the class lkml raises.
    with pytest.raises(SyntaxError):
        import_lookml(None, "view: broken {")  # type: ignore[arg-type]
