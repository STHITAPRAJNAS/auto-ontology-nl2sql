"""Governance write-through (with an in-memory fake store), tenant isolation, draft benchmarks from
certified query history, curated imports through the operation, and steward-only REST routes."""

from __future__ import annotations

import json

import httpx
import pytest
from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine

from adk_nl2sql import AuthPrincipal, create_app
from adk_nl2sql.adapters import semantic_importers
from adk_nl2sql.governance_store import apply_rows
from adk_nl2sql.models import ArtifactKind, HistoricalQueryEvent, ShareScope
from adk_nl2sql.operations import STEWARD_ROLE, NL2SQLOperations, OperationError

STEWARD = AuthPrincipal(user_id="sam", tenant_id="acme", roles=["analyst", STEWARD_ROLE], allowed_catalogs=("*",))
ANALYST = AuthPrincipal(user_id="ana", tenant_id="acme", roles=["analyst"], allowed_catalogs=("*",))
STEWARD_B = AuthPrincipal(user_id="bo", tenant_id="globex", roles=["analyst", STEWARD_ROLE], allowed_catalogs=("*",))
BLIND = AuthPrincipal(user_id="b", tenant_id="acme", roles=[STEWARD_ROLE],
                      allowed_catalogs=["no_such_catalog"])
GOOD_SQL = "SELECT SUM(net_amount) FROM fact_orders WHERE is_deleted = FALSE"


class FakeGovernanceStore:
    """Same interface as GovernanceStore, rows kept in a dict keyed like the Postgres table."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], object] = {}
        self.fail = False

    async def put(self, tenant_id, kind, item_id, body) -> None:
        if self.fail:
            raise ConnectionError("db down")
        self.rows[(tenant_id, kind, item_id)] = json.loads(json.dumps(body))

    async def delete(self, tenant_id, kind, item_id) -> None:
        self.rows.pop((tenant_id, kind, item_id), None)

    async def load_into(self, engine) -> None:
        apply_rows(engine, [(*k, v) for k, v in self.rows.items()])


async def _engine_with(store: FakeGovernanceStore):
    engine = await _build_enterprise_multi_cloud_engine()
    await store.load_into(engine)
    engine.governance = store
    return engine, NL2SQLOperations(engine)


@pytest.mark.asyncio
async def test_fake_store_restart_keeps_governance_and_isolates_tenants() -> None:
    store = FakeGovernanceStore()
    _, ops = await _engine_with(store)
    await ops.upsert_term(STEWARD, "customer", "Customer", description="Paying account",
                          tables=["dim_customers"], status="draft")
    # Same id as the metric the certified-BI miner induces from history query h1.
    await ops.upsert_metric(STEWARD, "net_revenue", "Net revenue", "SUM(net_amount) * 1",
                            ["fact_orders"])
    await ops.certify_term(STEWARD, "customer", "certified")
    await ops.set_instructions(STEWARD, ["Fiscal year starts in April."])
    keep = await ops.add_benchmark(STEWARD, "net revenue?", GOOD_SQL)
    drop = await ops.add_benchmark(STEWARD, "again?", GOOD_SQL)
    await ops.delete_benchmark(STEWARD, drop["benchmark_id"])

    # Tenant B sees none of A's tenant data and cannot delete it.
    assert ops.get_instructions(STEWARD_B) == [] and ops.list_benchmarks(STEWARD_B) == []
    with pytest.raises(OperationError) as nf:
        await ops.delete_benchmark(STEWARD_B, keep["benchmark_id"])
    assert nf.value.status == 404
    await ops.set_instructions(STEWARD_B, ["Globex rule."])

    engine2, ops2 = await _engine_with(store)  # "restart"
    term = engine2.ontology.get_concept("customer")
    assert term.description == "Paying account" and term.cert_status.value == "certified"
    assert engine2.ontology.get_metric("net_revenue").canonical_sql_expr == "SUM(net_amount) * 1"
    assert ops2.get_instructions(STEWARD) == ["Fiscal year starts in April."]
    assert ops2.get_instructions(STEWARD_B) == ["Globex rule."]
    assert [b["benchmark_id"] for b in ops2.list_benchmarks(STEWARD)] == [keep["benchmark_id"]]
    assert {k[0] for k in store.rows if k[1] in ("instructions", "benchmark")} == {"acme", "globex"}

    # AC4: re-inducing the catalog would reset the mined metric; persisted steward items win.
    await ops2.refresh_ontology(STEWARD)
    assert engine2.ontology.get_metric("net_revenue").canonical_sql_expr == "SUM(net_amount) * 1"
    assert engine2.ontology.get_concept("customer").description == "Paying account"


@pytest.mark.asyncio
async def test_failed_save_leaves_memory_untouched() -> None:
    store = FakeGovernanceStore()
    engine, ops = await _engine_with(store)
    store.fail = True
    with pytest.raises(OperationError) as err:
        await ops.set_instructions(STEWARD, ["x"])
    assert err.value.status == 503 and ops.get_instructions(STEWARD) == []
    with pytest.raises(OperationError):
        await ops.upsert_metric(STEWARD, "m1", "M", "SUM(net_amount)", ["fact_orders"])
    assert engine.ontology.get_metric("m1") is None


@pytest.mark.asyncio
async def test_benchmark_candidates_from_certified_history() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    with pytest.raises(OperationError) as denied:
        await ops.list_benchmark_candidates(ANALYST)
    assert denied.value.status == 403

    cands = await ops.list_benchmark_candidates(STEWARD)
    assert len(cands) == 1 and cands[0]["provider_id"] == "databricks_lakehouse"
    assert "net_amount" in cands[0]["sql"] and cands[0]["execution_count"] == 12
    assert await ops.list_benchmark_candidates(BLIND) == []

    with pytest.raises(OperationError) as nf:
        await ops.approve_benchmark_candidate(STEWARD, "c_nope", "q")
    assert nf.value.status == 404
    with pytest.raises(OperationError) as hidden:
        await ops.approve_benchmark_candidate(BLIND, cands[0]["candidate_id"], "q")
    assert hidden.value.status == 404

    item = await ops.approve_benchmark_candidate(STEWARD, cands[0]["candidate_id"], "Net revenue?")
    assert ops.list_benchmarks(ANALYST) == [item] and item["expected_sql"] == cands[0]["sql"]


@pytest.mark.asyncio
async def test_new_writes_need_steward_over_rest() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    app = create_app(engine, api_keys={"ana-key": ANALYST, "sam-key": STEWARD})
    ana, sam = {"Authorization": "Bearer ana-key"}, {"Authorization": "Bearer sam-key"}
    imp = {"format": "cortex_yaml", "content": "name: x"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.post("/v1/ontology/import", json=imp, headers=ana)).status_code == 403
        assert (await c.get("/v1/benchmarks/candidates", headers=ana)).status_code == 403
        approve = "/v1/benchmarks/candidates/x/approve"
        assert (await c.post(approve, json={"question": "q"}, headers=ana)).status_code == 403

        cands = (await c.get("/v1/benchmarks/candidates", headers=sam)).json()
        assert len(cands) == 1
        ok = await c.post(f"/v1/benchmarks/candidates/{cands[0]['candidate_id']}/approve",
                          json={"question": "Net revenue?"}, headers=sam)
        assert ok.status_code == 200 and ok.json()["question"] == "Net revenue?"
        assert (await c.post(approve, json={"question": "q"}, headers=sam)).status_code == 404
        wren = {"format": "wren_mdl", "content": json.dumps({"models": []})}
        assert (await c.post("/v1/ontology/import", json=wren, headers=sam)).status_code == 200
        bid = ok.json()["benchmark_id"]
        assert (await c.delete(f"/v1/benchmarks/{bid}", headers=ana)).status_code == 403
        assert (await c.delete(f"/v1/benchmarks/{bid}", headers=sam)).status_code == 200


def _needs(name: str) -> None:
    if not hasattr(semantic_importers, name):
        pytest.skip(f"{name} not implemented yet (lane 3)")


CORTEX = """
name: sales_model
tables:
  - name: orders
    base_table: {database: "", schema: "", table: fact_orders}
    description: One row per order
    facts:
      - {name: amount, expr: net_amount, description: Order value}
    dimensions:
      - {name: deleted, expr: is_deleted}
verified_queries:
  - name: total_revenue
    question: What is total net revenue?
    sql: SELECT SUM(amount) FROM __orders WHERE deleted = FALSE
  - name: broken
    question: What is the bogus total?
    sql: SELECT SUM(no_such_column) FROM __orders
"""


@pytest.mark.asyncio
async def test_cortex_curated_queries_are_checked_then_stored_trusted() -> None:
    _needs("import_cortex_yaml")
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    res = await ops.import_semantic_layer(STEWARD, "cortex_yaml", CORTEX)
    assert not {"metric_ids", "curated"} & res.keys()
    assert res["verified_queries"] == 1
    assert any("broken" in s for s in res["skipped"])
    stored = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert len(stored) == 1
    assert stored[0].scope == ShareScope.TENANT_SHARED and stored[0].passed_regression_gate


GENIE = json.dumps({
    "version": 2,
    "data_sources": {"tables": [{"identifier": "main.default.fact_orders"},
                                {"identifier": "main.default.ghost_table"}]},
    "instructions": {
        "text_instructions": [{"id": "t1", "content": ["Revenue excludes deleted orders.\n"]}],
        "example_question_sqls": [
            {"id": "e1", "question": ["What is total net revenue?"],
             "sql": ["SELECT SUM(net_amount) FROM fact_orders\n", "WHERE is_deleted = FALSE"]},
            {"id": "e2", "question": ["Revenue for a customer"],
             "sql": ["SELECT SUM(net_amount) FROM fact_orders WHERE customer_id = :cid"],
             "parameters": [{"name": "cid"}]},
            {"id": "e3", "question": ["Bad one"], "sql": ["SELECT nope FROM fact_orders"]},
        ],
    },
})


@pytest.mark.asyncio
async def test_genie_import_adds_instructions_and_checked_examples() -> None:
    _needs("import_genie_space")
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    res = await ops.import_semantic_layer(STEWARD, "genie_space", GENIE)
    assert ops.get_instructions(ANALYST) == ["Revenue excludes deleted orders."]
    assert res["instructions"] == 1 and res["verified_queries"] == 1
    assert any("ghost_table" in s and "not in catalog" in s for s in res["skipped"])
    assert sum("e3" in s or "Bad one" in s for s in res["skipped"]) == 1
    stored = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert len(stored) == 1 and stored[0].scope == ShareScope.TENANT_SHARED
    # Importing twice does not duplicate the instruction.
    await ops.import_semantic_layer(STEWARD, "genie_space", GENIE)
    assert ops.get_instructions(ANALYST) == ["Revenue excludes deleted orders."]


@pytest.mark.asyncio
async def test_bad_lookml_is_a_400_and_old_formats_keep_their_keys() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    with pytest.raises(OperationError) as bad:
        await ops.import_semantic_layer(STEWARD, "lookml", "view: orders { dimension: x {")
    assert bad.value.status == 400
    res = await ops.import_semantic_layer(STEWARD, "wren_mdl", json.dumps({"models": []}))
    assert not {"metric_ids", "curated", "instructions", "verified_queries"} & res.keys()


# Sees only the telemetry table, so fact_orders / dim_customers items are hidden from it.
NARROW = AuthPrincipal(user_id="n", tenant_id="acme", roles=[STEWARD_ROLE],
                       allowed_catalogs=["cloud_usage_telemetry"])


@pytest.mark.asyncio
async def test_upserted_term_survives_restart_without_certify() -> None:
    store = FakeGovernanceStore()
    _, ops = await _engine_with(store)
    await ops.upsert_term(STEWARD, "vip", "VIP", description="Top accounts", tables=["dim_customers"])
    engine2, _ = await _engine_with(store)
    assert engine2.ontology.get_concept("vip").description == "Top accounts"


@pytest.mark.asyncio
async def test_governance_writes_need_steward() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    calls = [
        ops.upsert_term(ANALYST, "vip", "VIP", tables=["dim_customers"]),
        ops.upsert_metric(ANALYST, "m1", "M", "SUM(net_amount)", ["fact_orders"]),
        ops.certify_term(ANALYST, "net_revenue", "deprecated"),
    ]
    for call in calls:
        with pytest.raises(OperationError) as denied:
            await call
        assert denied.value.status == 403
    assert engine.ontology.get_concept("vip") is None and engine.ontology.get_metric("m1") is None
    assert engine.ontology.get_metric("net_revenue").cert_status.value != "deprecated"

    app = create_app(engine, api_keys={"ana-key": ANALYST})
    ana = {"Authorization": "Bearer ana-key"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        reqs = [
            c.post("/v1/glossary/terms", json={"term_id": "vip", "name": "VIP"}, headers=ana),
            c.post("/v1/glossary/metrics", json={"metric_id": "m1", "display_name": "M",
                                                 "sql_expr": "SUM(net_amount)",
                                                 "tables": ["fact_orders"]}, headers=ana),
            c.post("/v1/glossary/net_revenue/status", json={"status": "deprecated"}, headers=ana),
            c.put("/v1/instructions", json={"instructions": ["x"]}, headers=ana),
            c.post("/v1/benchmarks", json={"question": "q", "expected_sql": GOOD_SQL}, headers=ana),
        ]
        for req in reqs:
            assert (await req).status_code == 403


@pytest.mark.asyncio
async def test_benchmark_candidates_skip_uncertified_and_partly_hidden_sql() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    engine.registry.get(None)._local_backing.add_query_history([
        HistoricalQueryEvent(query_id="h2", provider_id="dbx_back", is_certified_bi=False,
                             sql="SELECT COUNT(*) FROM fact_orders", execution_count=99),
        HistoricalQueryEvent(query_id="h3", provider_id="dbx_back", is_certified_bi=True,
                             sql="SELECT c.segment, SUM(o.net_amount) FROM fact_orders o "
                                 "JOIN dim_customers c ON o.customer_id = c.customer_id "
                                 "GROUP BY c.segment", execution_count=5),
    ])
    ops = NL2SQLOperations(engine)
    all_sql = [c["sql"] for c in await ops.list_benchmark_candidates(STEWARD)]
    assert len(all_sql) == 2 and not any("COUNT(*)" in s for s in all_sql)
    orders_only = AuthPrincipal(user_id="o", tenant_id="acme", roles=[STEWARD_ROLE],
                                allowed_catalogs=["fact_orders"])
    seen = [c["sql"] for c in await ops.list_benchmark_candidates(orders_only)]
    assert len(seen) == 1 and "dim_customers" not in seen[0]


@pytest.mark.asyncio
async def test_hidden_catalog_items_read_as_not_found() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.upsert_term(STEWARD, "vip", "VIP", description="Top", tables=["dim_customers"])
    before = engine.ontology.get_metric("net_revenue").model_dump()
    calls = [
        ops.upsert_term(NARROW, "vip", "Mine", tables=["cloud_usage_telemetry"]),
        ops.upsert_metric(NARROW, "net_revenue", "Mine", "SUM(usage_units)",
                          ["cloud_usage_telemetry"]),
        ops.certify_term(NARROW, "net_revenue", "deprecated"),
        ops.certify_term(NARROW, "vip", "deprecated"),
    ]
    for call in calls:
        with pytest.raises(OperationError) as nf:
            await call
        assert nf.value.status == 404 and "not found" in str(nf.value)
    assert engine.ontology.get_concept("vip").name == "VIP"
    assert engine.ontology.get_concept("vip").cert_status.value == "verified"
    assert engine.ontology.get_metric("net_revenue").model_dump() == before


CORTEX_METRIC = """
name: usage_model
tables:
  - name: usage
    base_table: {database: "", schema: "", table: cloud_usage_telemetry}
    metrics:
      - {name: net_revenue, expr: SUM(usage_units)}
"""


@pytest.mark.asyncio
async def test_import_skips_metric_over_hidden_tables() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    before = engine.ontology.get_metric("net_revenue").canonical_sql_expr
    res = await ops.import_semantic_layer(NARROW, "cortex_yaml", CORTEX_METRIC)
    assert res["metrics"] == 0 and "net_revenue: not in catalog" in res["skipped"]
    assert engine.ontology.get_metric("net_revenue").canonical_sql_expr == before
    res = await ops.import_semantic_layer(STEWARD, "cortex_yaml", CORTEX_METRIC)
    assert res["metrics"] == 1  # a steward who sees the old tables may replace it


@pytest.mark.asyncio
async def test_bad_import_shapes_are_400_and_certify_normalizes_ids() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    deep = "view: v {" + "a: {" * 2000 + "}" * 2000 + "}"
    for fmt, content in [("cortex_yaml", "- a\n- b\n"), ("genie_space", "[1, 2]"), ("lookml", deep)]:
        with pytest.raises(OperationError) as bad:
            await ops.import_semantic_layer(STEWARD, fmt, content)
        assert bad.value.status == 400
    await ops.certify_term(STEWARD, "Net Revenue", "deprecated")
    assert engine.ontology.get_metric("net_revenue").cert_status.value == "deprecated"


@pytest.mark.asyncio
async def test_wren_non_mapping_is_400() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    with pytest.raises(OperationError) as err:
        await NL2SQLOperations(engine).import_semantic_layer(STEWARD, "wren_mdl", "[1]")
    assert err.value.status == 400


@pytest.mark.asyncio
async def test_prompt_glossary_hides_terms_over_hidden_tables() -> None:
    """R2-B3: a term over fact_orders must not reach the prompt of a dim_customers-only analyst."""
    engine = await _build_enterprise_multi_cloud_engine()
    await NL2SQLOperations(engine).upsert_term(
        STEWARD, "payroll_cost", "payroll cost", description="TOPSECRET_DESC",
        columns=["fact_orders.net_amount"])
    narrow = AuthPrincipal(user_id="a", tenant_id="acme", roles=["analyst"],
                           allowed_catalogs=["dim_customers"])
    q = "payroll cost by customer"
    assert "TOPSECRET_DESC" not in engine.ontology.retrieve_subgraph(q, narrow).format_prompt_context()
    assert "TOPSECRET_DESC" in engine.ontology.retrieve_subgraph(q, STEWARD).format_prompt_context()


CORTEX_SPACED_METRIC = """
name: m
tables:
  - name: orders
    base_table: {database: "", schema: "", table: fact_orders}
    metrics:
      - {name: " Gross Revenue ", expr: SUM(net_amount)}
"""


@pytest.mark.asyncio
async def test_imported_metric_id_is_normalized_and_bad_entries_are_400() -> None:
    """R2-N2: a metric name with spaces gets the operations id rule; N3: non-mapping entry -> 400."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    res = await ops.import_semantic_layer(STEWARD, "cortex_yaml", CORTEX_SPACED_METRIC)
    assert res["metrics"] == 1
    assert engine.ontology.get_metric("gross_revenue").metric_id == "gross_revenue"
    with pytest.raises(OperationError) as bad:
        await ops.import_semantic_layer(STEWARD, "cortex_yaml", "tables: [1]")
    assert bad.value.status == 400


DIM_ONLY = AuthPrincipal(user_id="d", tenant_id="acme", roles=["analyst"],
                         allowed_catalogs=["dim_customers"])


@pytest.mark.asyncio
async def test_benchmarks_are_filtered_by_table_access() -> None:
    """G3: list_benchmarks / run_benchmarks show only benchmarks over tables the caller can see."""
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    item = await ops.add_benchmark(STEWARD, "Net revenue?", GOOD_SQL)
    assert ops.list_benchmarks(ANALYST) == [item]
    assert ops.list_benchmarks(DIM_ONLY) == []
    assert (await ops.run_benchmarks(DIM_ONLY))["total"] == 0


@pytest.mark.asyncio
async def test_import_over_the_size_cap_is_400(monkeypatch) -> None:
    """G4: a semantic-layer file above the cap is refused before it is parsed."""
    from adk_nl2sql import operations

    monkeypatch.setattr(operations, "MAX_IMPORT_CHARS", 20)
    ops = NL2SQLOperations(await _build_enterprise_multi_cloud_engine())
    with pytest.raises(OperationError) as big:
        await ops.import_semantic_layer(STEWARD, "wren_mdl", json.dumps({"models": [], "x": "y" * 20}))
    assert big.value.status == 400 and "larger than" in str(big.value)
    await ops.import_semantic_layer(STEWARD, "wren_mdl", json.dumps({"models": []}))


@pytest.mark.asyncio
async def test_store_error_text_is_not_returned() -> None:
    """G5: the Postgres driver's message stays in the log, not in the 503 body."""
    store = FakeGovernanceStore()
    _, ops = await _engine_with(store)

    async def boom(*_a) -> None:
        raise ConnectionError('password authentication failed for user "nl2sql" at db.internal')

    store.put = boom
    with pytest.raises(OperationError) as err:
        await ops.set_instructions(STEWARD, ["x"])
    assert err.value.status == 503
    assert "nl2sql" not in str(err.value) and "db.internal" not in str(err.value)


@pytest.mark.asyncio
async def test_column_only_terms_follow_the_prompt_visibility_rule() -> None:
    """G6: list_glossary and apply_rows also check the tables of a term's mapped columns."""
    from adk_nl2sql.models import BusinessConcept

    engine = await _build_enterprise_multi_cloud_engine()
    engine.ontology.upsert_concept(BusinessConcept(
        concept_id="secret_rev", name="secret rev", mapped_columns=["fact_orders.net_amount"]))
    ops = NL2SQLOperations(engine)
    ids = lambda p: {t["concept_id"] for t in ops.list_glossary(p)["terms"]}  # noqa: E731
    assert "secret_rev" in ids(STEWARD) and "secret_rev" not in ids(DIM_ONLY)

    ghost = BusinessConcept(concept_id="ghost", name="ghost", mapped_columns=["no_such_table.x"])
    apply_rows(engine, [("*", "term", "ghost", ghost.model_dump(mode="json"))])
    assert engine.ontology.get_concept("ghost") is None


@pytest.mark.asyncio
async def test_imported_metric_survives_restart() -> None:
    """G9: metrics written by an import are persisted like upserted ones."""
    store = FakeGovernanceStore()
    _, ops = await _engine_with(store)
    assert (await ops.import_semantic_layer(STEWARD, "cortex_yaml", CORTEX_SPACED_METRIC))["metrics"] == 1
    engine2, _ = await _engine_with(store)
    assert engine2.ontology.get_metric("gross_revenue").canonical_sql_expr


@pytest.mark.asyncio
async def test_shutdown_closes_both_postgres_pools(monkeypatch, tmp_path) -> None:
    """G7: `serve` closes the learned-memory pool and the governance pool when it stops."""
    import argparse

    import uvicorn

    from adk_nl2sql import cli

    engine = await _build_enterprise_multi_cloud_engine()
    closed = []

    class Store(FakeGovernanceStore):
        async def close(self) -> None:
            closed.append("governance")

    async def mem_close() -> None:
        closed.append("memory")

    engine.governance, engine.memory.close = Store(), mem_close

    async def build(_args):
        return engine

    class Server:
        def __init__(self, _config) -> None: ...

        async def serve(self) -> None: ...

    monkeypatch.setattr(cli, "build_engine", build)
    monkeypatch.setattr(uvicorn, "Server", Server)
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"k": {"user_id": "sam"}}), encoding="utf-8")
    await cli._serve(argparse.Namespace(api_keys_file=str(keys), host="127.0.0.1", port=0))
    assert sorted(closed) == ["governance", "memory"]


@pytest.mark.asyncio
async def test_benchmark_candidates_with_literals_are_hidden_from_row_filtered_stewards() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    engine.registry.get(None)._local_backing.add_query_history([
        HistoricalQueryEvent(query_id="h4", provider_id="dbx_back", is_certified_bi=True,
                             sql="SELECT COUNT(*) FROM dim_customers WHERE segment = 'ENT'",
                             execution_count=7),
    ])
    ops = NL2SQLOperations(engine)
    assert any("'ENT'" in c["sql"] for c in await ops.list_benchmark_candidates(STEWARD))
    filtered = STEWARD.model_copy(update={"row_filter_attributes": {"region": "EU"}})
    assert not any("'" in c["sql"] for c in await ops.list_benchmark_candidates(filtered))


@pytest.mark.asyncio
async def test_benchmark_candidates_hide_databricks_double_quoted_literals() -> None:
    # Databricks reads "ENT" as a string literal: the same parsed-tree rule as learnings applies.
    engine = await _build_enterprise_multi_cloud_engine()
    engine.registry.get(None)._local_backing.add_query_history([
        HistoricalQueryEvent(query_id="h5", provider_id="dbx_back", is_certified_bi=True,
                             sql='SELECT COUNT(*) FROM dim_customers WHERE segment = "ENT"',
                             execution_count=7),
    ])
    ops = NL2SQLOperations(engine)
    # Candidates are re-rendered comment-free in their dialect, where "ENT" prints as 'ENT'.
    assert any("'ENT'" in c["sql"] for c in await ops.list_benchmark_candidates(STEWARD))
    filtered = STEWARD.model_copy(update={"row_filter_attributes": {"region": "EU"}})
    assert not any("ENT" in c["sql"] for c in await ops.list_benchmark_candidates(filtered))

