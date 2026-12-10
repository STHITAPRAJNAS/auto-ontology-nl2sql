"""Native glossary, governed metrics, tenant instructions and the trusted flag: steward-only writes,
inputs checked against the catalog, and steward terms surviving an ontology refresh."""

from __future__ import annotations

import pytest
from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine

from adk_nl2sql import AuthPrincipal
from adk_nl2sql.operations import STEWARD_ROLE, NL2SQLOperations, OperationError

STEWARD = AuthPrincipal(user_id="sam", tenant_id="acme", roles=["analyst", STEWARD_ROLE], allowed_catalogs=("*",))
ANALYST = AuthPrincipal(user_id="ana", tenant_id="acme", roles=["analyst"], allowed_catalogs=("*",))


@pytest.mark.asyncio
async def test_glossary_metrics_instructions_are_governed() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)

    with pytest.raises(OperationError) as denied:
        await ops.upsert_term(ANALYST, "customer", "Customer")
    assert denied.value.status == 403
    with pytest.raises(OperationError):
        await ops.upsert_term(STEWARD, "customer", "Customer", columns=["dim_customers.no_such_col"])
    with pytest.raises(OperationError):
        await ops.upsert_metric(STEWARD, "net_rev", "Net revenue", "SUM(net_amount", ["fact_orders"])

    await ops.upsert_term(STEWARD, "customer", "Customer", description="A paying enterprise account",
                    columns=["dim_customers.customer_name"])
    m = await ops.upsert_metric(STEWARD, "net_rev", "Net revenue", "SUM(net_amount)", ["fact_orders"],
                          required_filters=["is_deleted = FALSE"])
    assert m["source_assets"][0].endswith("fact_orders")
    names = {t["concept_id"] for t in ops.list_glossary(ANALYST)["terms"]}
    assert "customer" in names

    # Re-inducing the catalog must not reset a term a steward has reviewed.
    await ops.refresh_ontology(STEWARD)
    kept = engine.ontology.get_concept("customer")
    assert kept.description == "A paying enterprise account"

    sub = engine.ontology.retrieve_subgraph("customer names", principal=ANALYST, max_tables=4)
    assert "A paying enterprise account" in sub.format_prompt_context()

    await ops.certify_term(STEWARD, "customer", "deprecated")
    assert "customer" not in {t["concept_id"] for t in ops.list_glossary(ANALYST)["terms"]}

    with pytest.raises(OperationError):
        await ops.set_instructions(ANALYST, ["x"])
    assert await ops.set_instructions(STEWARD, [" Fiscal year starts in April. ", ""]) == [
        "Fiscal year starts in April."
    ]
    assert ops.get_instructions(ANALYST) == ["Fiscal year starts in April."]
    other = AuthPrincipal(user_id="o", tenant_id="other", roles=["analyst"], allowed_catalogs=("*",))
    assert ops.get_instructions(other) == []


@pytest.mark.asyncio
async def test_tenant_benchmarks_score_execution_accuracy() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    q = "What was net revenue in DACH in 2026?"
    with pytest.raises(OperationError):
        await ops.add_benchmark(ANALYST, q, "SELECT 1")
    with pytest.raises(OperationError):
        await ops.add_benchmark(STEWARD, q, "SELECT nope FROM fact_orders")  # must execute

    good = ("SELECT SUM(o.net_amount) FROM fact_orders o JOIN dim_customers c "
            "ON o.customer_id = c.customer_id WHERE c.region_code = 'EU_DACH' "
            "AND YEAR(o.order_date) = 2026 AND o.is_deleted = FALSE")
    await ops.add_benchmark(STEWARD, q, good)
    bad = await ops.add_benchmark(STEWARD, q + " ", "SELECT 42")
    report = await ops.run_benchmarks(ANALYST)
    assert report["total"] == 2 and report["correct"] == 1
    await ops.delete_benchmark(STEWARD, bad["benchmark_id"])
    assert len(ops.list_benchmarks(ANALYST)) == 1


@pytest.mark.asyncio
async def test_mcp_server_exposes_operations() -> None:
    from adk_nl2sql.mcp_server import build_mcp_server

    engine = await _build_enterprise_multi_cloud_engine()
    server = build_mcp_server(NL2SQLOperations(engine), ANALYST)
    names = {t.name for t in await server.list_tools()}
    assert {"ask_data", "list_tables", "glossary", "teach", "run_benchmarks"} <= names
    res = await server.call_tool("ask_data", {"question": "What was net revenue in DACH in 2026?"})
    assert not res.is_error
    assert "1000.0" in str(res.structured_content or res.content)


WREN_MDL = {
    "catalog": "x", "schema": "y",
    "models": [
        {"name": "Orders", "tableReference": {"table": "fact_orders"},
         "properties": {"description": "One row per order"},
         "columns": [{"name": "net_amount", "type": "DOUBLE",
                      "properties": {"description": "Order value after discounts"}}]},
        {"name": "Customers", "tableReference": {"table": "dim_customers"}, "columns": []},
        {"name": "Ghost", "tableReference": {"table": "not_a_table"}, "columns": []},
    ],
    "relationships": [{"name": "OrdersCustomers", "models": ["Orders", "Customers"],
                       "joinType": "MANY_TO_ONE",
                       "condition": "Orders.customer_id = Customers.customer_id"}],
    "metrics": [{"name": "Revenue", "baseObject": "Orders", "dimension": [{"name": "order_date"}],
                 "measure": [{"name": "total_net", "expression": "sum(net_amount)"}]}],
}

METRICFLOW = """
semantic_models:
  - name: orders
    model: ref('fact_orders')
    description: Orders fact
    entities:
      - {name: order, type: primary, expr: order_id}
      - {name: customer, type: foreign, expr: customer_id}
    dimensions:
      - {name: is_deleted, type: categorical}
    measures:
      - {name: revenue, agg: sum, expr: net_amount}
      - {name: order_count, agg: count, expr: order_id}
  - name: customers
    model: ref('dim_customers')
    entities:
      - {name: customer, type: primary, expr: customer_id}
metrics:
  - name: net_revenue
    type: simple
    type_params:
      measure: {name: revenue, filter: "{{ Dimension('order__is_deleted') }} = FALSE"}
  - name: revenue_per_order
    type: ratio
    type_params: {numerator: revenue, denominator: order_count}
  - name: growth
    type: derived
    type_params: {expr: net_revenue * 2}
"""


@pytest.mark.asyncio
async def test_import_wren_mdl_and_metricflow() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    with pytest.raises(OperationError):
        await ops.import_semantic_layer(ANALYST, "wren_mdl", "{}")
    with pytest.raises(OperationError):
        await ops.import_semantic_layer(STEWARD, "metricflow", "semantic_models: [unclosed")

    import json

    w = await ops.import_semantic_layer(STEWARD, "wren_mdl", json.dumps(WREN_MDL))
    assert (w["tables"], w["joins"], w["metrics"]) == (2, 1, 1)
    assert any("not_a_table" in s for s in w["skipped"])
    orders = next(a for f, a in engine.ontology.assets.items() if f.endswith("fact_orders"))
    assert orders.description == "One row per order"
    assert orders.columns["net_amount"].comment == "Order value after discounts"

    mf = await ops.import_semantic_layer(STEWARD, "metricflow", METRICFLOW)
    assert mf["joins"] == 1 and mf["metrics"] == 2
    assert any("growth" in s for s in mf["skipped"])
    by_id = {m.metric_id: m for m in engine.ontology.metrics}
    assert by_id["net_revenue"].required_filters == ["is_deleted = FALSE"]
    assert by_id["revenue_per_order"].canonical_sql_expr == "(SUM(net_amount)) / NULLIF(COUNT(order_id), 0)"


@pytest.mark.asyncio
async def test_import_skips_tables_the_steward_cannot_see() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    import json

    blind = AuthPrincipal(user_id="b", tenant_id="acme", roles=[STEWARD_ROLE],
                          allowed_catalogs=["no_such_catalog"])
    res = await ops.import_semantic_layer(blind, "wren_mdl", json.dumps(WREN_MDL))
    assert res["tables"] == 0 and res["joins"] == 0
    assert any("fact_orders': not in catalog" in s for s in res["skipped"])


# ---- Round 15 B1 / round 16 B1: stored ontology SQL keeps the deployment's dialect (tagged);
# stewards read and post it unchanged.
@pytest.mark.asyncio
async def test_glossary_metric_round_trip_is_idempotent_on_databricks() -> None:
    import sqlglot

    engine = await _build_enterprise_multi_cloud_engine()  # Databricks default: "x" is a string
    ops = NL2SQLOperations(engine)
    back = engine.registry.get("databricks_lakehouse").local_backing

    def value(stored: str) -> float:
        sql = sqlglot.transpile(f"SELECT {stored} AS v FROM fact_orders", read="databricks", write="duckdb")[0]
        return back._conn.execute(sql).fetchall()[0][0]

    body = await ops.upsert_metric(STEWARD, "live_rev", "Live revenue",
                                   "SUM(CASE WHEN `is_deleted` = FALSE THEN net_amount END)", ["fact_orders"],
                                   required_filters=["`is_deleted` = FALSE"])
    stored = engine.ontology.get_metric("live_rev").canonical_sql_expr
    assert engine.ontology.get_metric("live_rev").sql_dialect == "databricks"
    assert value(stored) == 6800.0
    got = next(m for m in ops.list_glossary(STEWARD)["metrics"] if m["metric_id"] == "live_rev")
    assert got == body and "`is_deleted`" in got["canonical_sql_expr"]
    await ops.upsert_metric(STEWARD, "live_rev", got["display_name"], got["canonical_sql_expr"],
                            got["source_assets"], description="edited", required_filters=got["required_filters"])
    again = engine.ontology.get_metric("live_rev")
    assert again.canonical_sql_expr == stored and again.required_filters == ["`is_deleted` = FALSE"]
    assert value(again.canonical_sql_expr) == 6800.0
    # The agent's prompt and describe_table speak the deployment dialect too.
    sub = engine.ontology.retrieve_subgraph("live revenue", STEWARD)
    assert "`SUM(CASE WHEN `is_deleted` = FALSE" in sub.format_prompt_context("databricks")
    fact = next(a for a in engine.ontology.assets.values() if a.asset_fqn.endswith("fact_orders"))
    fact.mandatory_filters, fact.mandatory_filters_dialect = ['"is_deleted" = FALSE'], None  # legacy
    assert ops.describe_table(STEWARD, "fact_orders")["mandatory_filters"] == ["`is_deleted` = FALSE"]
    lint = engine.linter.lint(f"SELECT COUNT(*) FROM {fact.asset_fqn}", principal=STEWARD, dialect="databricks")
    assert any("`is_deleted` = FALSE" in i.message for i in lint if i.code == "MISSING_MANDATORY_FILTER")
    # Tagged filters are read in their own dialect and rendered for the linted one (round 16 B1).
    fact.mandatory_filters, fact.mandatory_filters_dialect = ["`is_deleted` = FALSE"], "databricks"
    lint = engine.linter.lint(f"SELECT COUNT(*) FROM {fact.asset_fqn}", principal=STEWARD, dialect="duckdb")
    assert any('`"is_deleted" = FALSE`' in i.message for i in lint if i.code == "MISSING_MANDATORY_FILTER")
    from adk_nl2sql.adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter

    osi = OsiSemanticInterchangeAdapter(engine.ontology).export_dict()  # OSI is sqlglot default
    assert next(m for m in osi["metrics"] if m["metric_id"] == "live_rev")["sql_expr"] == (
        'SUM(CASE WHEN "is_deleted" = FALSE THEN net_amount END)')


@pytest.mark.asyncio
async def test_wren_double_quoted_column_stays_a_column_on_databricks() -> None:
    import json

    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    mdl = {"models": [{"name": "fo", "tableReference": {"table": "fact_orders"}}], "metrics": [
        {"name": "w", "baseObject": "fo", "measure": [{"name": "net", "expression": 'sum("net_amount")'}]}]}
    await ops.import_semantic_layer(STEWARD, "wren_mdl", json.dumps(mdl))
    assert engine.ontology.get_metric("w.net").canonical_sql_expr == 'SUM("net_amount")'  # a column


@pytest.mark.asyncio
async def test_ask_prompt_renders_stored_filters_in_the_target_dialect() -> None:
    from fake_llm import make_text_response

    engine = await _build_enterprise_multi_cloud_engine()
    fact = next(a for a in engine.ontology.assets.values() if a.asset_fqn.endswith("fact_orders"))
    fact.mandatory_filters, fact.mandatory_filters_dialect = ['"is_deleted" = FALSE'], None  # legacy
    from adk_nl2sql.models import ArtifactKind, LearnedArtifact, ShareScope

    engine.memory._artifacts["x"] = LearnedArtifact(  # stored learning SQL is default form too (M-2)
        artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE, scope=ShareScope.TENANT_SHARED,
        tenant_id="acme", author_user_id="sam", title="net amount orders",
        trigger_skeleton="net amount orders", rule_instruction="r",
        referenced_columns=[f"{fact.asset_fqn}.net_amount"],
        canonical_sql_ast=f'SELECT SUM("net_amount") FROM {fact.asset_fqn}')
    seen: list[str] = []

    def policy(_req, sys_inst, _tool_results):
        seen.append(sys_inst)
        return make_text_response("done")

    engine._model.custom_policy = policy
    await engine.ask("net amount of orders", principal=STEWARD, disable_tier0_cache=True)
    assert any("MANDATORY WHERE: `is_deleted` = FALSE" in s for s in seen)
    assert any("SUM(`net_amount`)" in s for s in seen)


# ---- Round 16 B1: default-form storage turned Postgres integer `/` into float division on render
# (1 vs 1.75), and a GET -> POST round trip rewrote the stored metric. Storage now keeps the
# deployment's dialect, so every boundary on a Postgres deployment shows the steward's own text.
@pytest.mark.asyncio
async def test_postgres_integer_division_metric_round_trip_is_identity() -> None:
    from adk_nl2sql.adapters import DuckDBAdapter, ProviderRegistry
    from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
    from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
    from adk_nl2sql.ontology import AutoOntologyInducer

    duck = DuckDBAdapter(provider_id="pg_local")
    duck.execute_ddl("CREATE TABLE orders (id INTEGER, units INTEGER, boxes INTEGER);"
                     "INSERT INTO orders VALUES (1, 7, 2), (2, 0, 2);")
    reg = ProviderRegistry()
    reg.register(PostgresRlsAdapter(provider_id="pg", local_backing=duck), is_default=True)
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=await AutoOntologyInducer(reg).induce(), model="x")
    ops = NL2SQLOperations(engine)
    body = await ops.upsert_metric(STEWARD, "units_per_box", "Units per box", "SUM(units) / SUM(boxes)",
                                   ["orders"], required_filters=["id / 2 >= 0"])
    for _ in range(2):
        got = next(m for m in ops.list_glossary(STEWARD)["metrics"] if m["metric_id"] == "units_per_box")
        assert (got["canonical_sql_expr"], got["required_filters"]) == (body["canonical_sql_expr"], ["id / 2 >= 0"])
        assert body["canonical_sql_expr"] == "SUM(units) / SUM(boxes)"
        await ops.upsert_metric(STEWARD, "units_per_box", got["display_name"], got["canonical_sql_expr"],
                                got["source_assets"], required_filters=got["required_filters"])
    m = engine.ontology.get_metric("units_per_box")
    assert (m.canonical_sql_expr, m.required_filters, m.sql_dialect) == (
        "SUM(units) / SUM(boxes)", ["id / 2 >= 0"], "postgres")
    prompt = engine.ontology.retrieve_subgraph("units per box", STEWARD).format_prompt_context("postgres")
    assert "`SUM(units) / SUM(boxes)`" in prompt and "CAST" not in prompt


# ---- Round 16 test review: kill tests (moved from scratch r16tests, adapted to tagged storage).
# M13: the prompt's REQUIRED FILTERS line is rendered from the metric's dialect into the target's
# (the linter does not enforce metric required filters, so the agent's copy must read right).
@pytest.mark.asyncio
async def test_k_m13_prompt_required_filters_in_target_dialect() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.upsert_metric(STEWARD, "live_rev", "Live revenue", "SUM(net_amount)", ["fact_orders"],
                            required_filters=["`is_deleted` = FALSE"])
    sub = engine.ontology.retrieve_subgraph("live revenue", STEWARD)
    assert "REQUIRED FILTERS: `is_deleted` = FALSE" in sub.format_prompt_context("databricks")
    assert 'REQUIRED FILTERS: "is_deleted" = FALSE' in sub.format_prompt_context("duckdb")


# Correctness N3 (round 17): a fragment the agent's dialect cannot express is shown as stored,
# labelled with its own dialect.
@pytest.mark.asyncio
async def test_prompt_labels_a_render_fallback_with_its_dialect() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    await NL2SQLOperations(engine).upsert_metric(STEWARD, "live_rev", "Live revenue", "SUM(net_amount)",
                                                 ["fact_orders"], required_filters=["is_deleted = FALSE"])
    m = next(x for x in engine.ontology.metrics if x.metric_id == "live_rev")
    m.required_filters, m.sql_dialect = ["tags @> ARRAY['x']"], "postgres"
    ctx = engine.ontology.retrieve_subgraph("live revenue", STEWARD).format_prompt_context("databricks")
    assert "REQUIRED FILTERS: tags @> ARRAY['x'] /* postgres SQL */" in ctx
    m.sql_dialect = None  # an untagged fragment is labelled as sqlglot's default form
    ctx = engine.ontology.retrieve_subgraph("live revenue", STEWARD).format_prompt_context("databricks")
    assert "REQUIRED FILTERS: tags @> ARRAY['x'] /* sqlglot default SQL */" in ctx
    m.sql_dialect = "postgres"
    # The metric expression and a table's MANDATORY WHERE are labelled the same way.
    m.canonical_sql_expr, m.required_filters = "SUM(net_amount) FILTER (WHERE tags @> ARRAY['x'])", []
    orders = next(a for a in engine.ontology.assets.values() if a.asset_fqn.endswith("fact_orders"))
    orders.mandatory_filters, orders.mandatory_filters_dialect = ["tags @> ARRAY['y']"], "postgres"
    ctx = engine.ontology.retrieve_subgraph("live revenue orders", STEWARD).format_prompt_context("databricks")
    assert "`SUM(net_amount) FILTER (WHERE tags @> ARRAY['x']) /* postgres SQL */`" in ctx
    assert "MANDATORY WHERE: tags @> ARRAY['y'] /* postgres SQL */" in ctx


# P5 / P11: a Postgres-tagged mandatory filter reaches the prompt and describe_table as stored.
# Read as default it is rendered `CAST(units AS DOUBLE PRECISION) / boxes > 2` (float division):
# the agent is told a different filter (7/2 is 3 under the policy, 3.5 in the prompt).
@pytest.mark.asyncio
async def test_postgres_mandatory_filter_shown_as_stored() -> None:
    from adk_nl2sql.adapters import DuckDBAdapter, ProviderRegistry
    from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
    from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
    from adk_nl2sql.ontology import AutoOntologyInducer

    duck = DuckDBAdapter(provider_id="pg_local")
    duck.execute_ddl("CREATE TABLE orders (id INTEGER, units INTEGER, boxes INTEGER);")
    reg = ProviderRegistry()
    reg.register(PostgresRlsAdapter(provider_id="pg", local_backing=duck), is_default=True)
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=await AutoOntologyInducer(reg).induce(), model="x")
    orders = next(a for a in engine.ontology.assets.values() if a.asset_fqn.endswith("orders"))
    orders.mandatory_filters, orders.mandatory_filters_dialect = ["units / boxes > 2"], "postgres"
    prompt = engine.ontology.retrieve_subgraph("orders units boxes", STEWARD).format_prompt_context("postgres")
    assert "MANDATORY WHERE: units / boxes > 2" in prompt and "CAST" not in prompt
    assert NL2SQLOperations(engine).describe_table(STEWARD, orders.asset_fqn)["mandatory_filters"] == [
        "units / boxes > 2"]


# W3: an OSI table imported with a dialect keeps that tag (else it is read as default, as above).
def test_osi_table_filter_is_tagged_with_its_dialect() -> None:
    from adk_nl2sql.adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter
    from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph

    onto = EnterpriseOntologyGraph()
    OsiSemanticInterchangeAdapter(onto).import_dict(
        {"tables": [{"asset_fqn": "c.s.orders", "mandatory_filters": ["units / boxes > 2"]}]}, dialect="postgres")
    a = onto.assets["c.s.orders"]
    assert (a.mandatory_filters, a.mandatory_filters_dialect) == (["units / boxes > 2"], "postgres")


# M17: the linter's repair hint (fed back to the agent as "Fix: ...") is in the linted dialect.
@pytest.mark.asyncio
async def test_k_m17_lint_repair_hint_in_linted_dialect() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    fact = next(a for a in engine.ontology.assets.values() if a.asset_fqn.endswith("fact_orders"))
    fact.mandatory_filters, fact.mandatory_filters_dialect = ['"is_deleted" = FALSE'], None  # legacy
    lint = engine.linter.lint(f"SELECT COUNT(*) FROM {fact.asset_fqn}", principal=STEWARD, dialect="databricks")
    hints = [i.repair_hint for i in lint if i.code == "MISSING_MANDATORY_FILTER"]
    assert hints and all("`is_deleted` = FALSE" in h for h in hints)


# M19: add_benchmark keeps expected SQL in the deployment dialect (default `"x"` is a Spark string).
@pytest.mark.asyncio
async def test_k_m19_benchmark_sql_stays_in_deployment_dialect() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    item = await NL2SQLOperations(engine).add_benchmark(
        STEWARD, "live orders", "SELECT COUNT(*) FROM fact_orders WHERE `is_deleted` = FALSE")
    assert "`is_deleted`" in item["expected_sql"]


# M28 / M30: an OSI table whose mandatory filter does not parse is skipped AND reported; the rest imports.
def test_k_m28_m30_osi_table_with_bad_filter_is_skipped_and_reported() -> None:
    from adk_nl2sql.adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter
    from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph

    onto = EnterpriseOntologyGraph()
    res = OsiSemanticInterchangeAdapter(onto).import_dict({"tables": [
        {"asset_fqn": "c.s.bad", "mandatory_filters": ["is_deleted = (FALSE"]},
        {"asset_fqn": "c.s.good", "mandatory_filters": ["is_deleted = FALSE"]}]})
    assert res["tables_imported"] == 1 and "c.s.bad" not in onto.assets
    assert len(res["skipped"]) == 1 and res["skipped"][0].startswith("table 'c.s.bad'")


# M7: legacy stored text that does not parse is shown unchanged, not a crash of the prompt.
def test_k_m7_render_sql_leaves_unparseable_legacy_text() -> None:
    from adk_nl2sql.ontology.ast_linter import render_sql

    assert render_sql("is_deleted = (FALSE", None, "databricks") == "is_deleted = (FALSE"
