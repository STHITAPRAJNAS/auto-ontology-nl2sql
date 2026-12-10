"""A caller never gets the columns, filters, joins, SQL or stored values of a table it is not
granted (or values at all when row-filtered), over REST, the model prompt or a resumed session.
No LLM: the scripted stand-in model only records or relays what the runtime puts in its prompt."""
from __future__ import annotations

import re

import httpx
import pytest
import sqlglot
from fake_llm import OntologyAwareDeterministicLlm, make_function_call_response, make_text_response
from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine
from test_close_gaps import DIM_ONLY
from test_close_gaps import STEWARD as MC_STEWARD
from test_cte_scope_rbac import SECRET, SECRET_NARROW, _secret_engine

from adk_nl2sql import AuthPrincipal, create_app
from adk_nl2sql.adapters import semantic_importers as si
from adk_nl2sql.adapters.base import ProviderRegistry
from adk_nl2sql.adapters.duckdb_adapter import DuckDBAdapter
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.learning.memory_service import (
    _key_principal,
    carries_stored_values,
    parse_sql,
    shows_only_visible_tables,
)
from adk_nl2sql.models import (
    ArtifactKind,
    CanonicalMetric,
    HistoricalQueryEvent,
    LearnedArtifact,
    PhysicalAssetNode,
    ShareScope,
    split_principal_key,
)
from adk_nl2sql.ontology import ast_linter
from adk_nl2sql.ontology.ast_linter import DeterministicSqlAstLinter, canonical_sql
from adk_nl2sql.ontology.auto_inducer import AutoOntologyInducer
from adk_nl2sql.ontology.graph import (
    EnterpriseOntologyGraph,
    mandatory_filters_for,
    metric_shown_to,
    shown_to,
)
from adk_nl2sql.operations import NL2SQLOperations

# No known tables: stored SQL's tables are judged by name as written.
NO_ONTO = EnterpriseOntologyGraph()

MC_NARROW = AuthPrincipal(user_id="n", tenant_id="acme", roles=("analyst",),
                          allowed_catalogs=("dim_customers",))
STEWARD = AuthPrincipal(user_id="s", tenant_id="t", roles=("analyst", "data_steward"),
                        allowed_catalogs=("secret_salaries", "public_regions"))
FILTERED = AuthPrincipal(user_id="f", tenant_id="t", allowed_catalogs=("secret_salaries",),
                         row_filter_attributes={"region": "north"})


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


# ---- F1: linter messages for a hidden table name its mandatory filter and join columns
async def test_f1_teach_error_does_not_describe_a_hidden_table() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    app = create_app(engine, api_keys={"k": MC_NARROW})
    h = {"Authorization": "Bearer k"}
    async with _client(app) as c:
        assert (await c.get("/v1/tables/fact_orders", headers=h)).status_code == 404  # hidden
        r1 = await c.post("/v1/teach", json={"question": "q", "sql": "SELECT 1 AS x FROM fact_orders"},
                          headers=h)
        r2 = await c.post("/v1/teach", json={"question": "q", "sql":
                          "SELECT SUM(o.net_amount) FROM fact_orders o JOIN order_promotions p "
                          "ON o.order_id = p.order_id WHERE o.is_deleted = FALSE"}, headers=h)
    print("\nF1 /v1/teach:", r1.status_code, r1.text)
    print("F1 /v1/teach fan-out:", r2.status_code, r2.text)
    assert "is_deleted" not in r1.text, "mandatory-filter column of a hidden table returned"


async def test_f1_ask_prompt_does_not_describe_a_hidden_table() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    seen: list[str] = []

    def policy(_req, sys_inst, tool_results):
        seen.append(sys_inst + repr(tool_results))
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql="SELECT 1 AS x FROM fact_orders")

    engine._model.custom_policy = policy
    async with _client(create_app(engine, api_keys={"k": MC_NARROW})) as c:
        await c.post("/v1/ask", json={"question": "customers"}, headers={"Authorization": "Bearer k"})
    hits = [s for s in seen if "is_deleted" in s]
    print("\nF1 prompt excerpt:", re.findall(r"[^\n]{0,80}is_deleted[^\n]{0,40}", hits[0])[:1] if hits else None)
    assert not hits, "model prompt names a hidden table's filter column"


# ---- F2: describe_table lists join edges whose other side is a hidden table.column
async def test_f2_describe_table_hides_joins_to_hidden_tables() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    joins = ops.describe_table(MC_NARROW, "dim_customers")["joins"]
    hidden = [j for j in joins for side in (j["left"], j["right"])
              if not MC_NARROW.can_access_asset(side.rpartition(".")[0], dialect=None)]
    print("\nF2 joins:", joins)
    print("F2 list_joins (filtered):", ops.list_joins(MC_NARROW))
    assert not hidden, f"describe_table names hidden columns: {hidden}"


# ---- F3: a VALUE_MAPPING learning quotes a stored value to a row-filtered user
async def test_f3_value_mapping_learning_is_hidden_from_row_filtered_user() -> None:
    engine = await _secret_engine()
    author = AuthPrincipal(user_id="g", tenant_id="t", allowed_catalogs=("secret_salaries",))
    real = "SELECT salary FROM secret_salaries WHERE emp = "
    arts = engine.generalizability.classify_and_extract_learnings(
        question="salary of the boss", principal=author, verified_sql=real + f"'{SECRET}'",
        dialect="duckdb", failed_attempts=[(real + "'boss'", "ZERO_ROWS: hint")])
    await engine.memory.ingest_artifacts(arts, app_name=engine.app_name)
    filtered = AuthPrincipal(user_id="f", tenant_id="t", allowed_catalogs=("secret_salaries",),
                             row_filter_attributes={"region": "north"})
    # The graph and describe_table withhold values from this user...
    assert all(not s for s in [vm for vm in engine.ontology.retrieve_subgraph(
        "salary of the boss", principal=filtered).value_matches])
    assert SECRET not in str(NL2SQLOperations(engine).describe_table(filtered, "secret_salaries"))
    # ...but the learnings do not.
    app = create_app(engine, api_keys={"k": filtered})
    async with _client(app) as c:
        r = await c.get("/v1/learnings", headers={"Authorization": "Bearer k"})
    prompt_rules = [a.rule_instruction for a in engine.memory.retrieve_applicable_learnings(
        "salary of the boss", principal=filtered, subgraph_assets=["secret_salaries"])]
    print("\nF3 /v1/learnings has secret:", SECRET in r.text, "| prompt rules:", prompt_rules)
    assert SECRET not in r.text and not any(SECRET in t for t in prompt_rules)


# ---- F4: a learned value synonym is filed under the first table of the SQL, not the column's
async def test_f4_value_synonym_is_filed_under_the_columns_table() -> None:
    engine = await _secret_engine()
    wide = AuthPrincipal(user_id="w", tenant_id="t",
                         allowed_catalogs=("public_regions", "secret_salaries"))
    q = ("SELECT r.name FROM public_regions r JOIN secret_salaries s ON r.id = 1 "
         "WHERE s.emp = ")
    engine.generalizability.classify_and_extract_learnings(
        question="region of the boss", principal=wide, verified_sql=q + f"'{SECRET}'",
        dialect="duckdb", failed_attempts=[(q + "'boss'", "ZERO_ROWS: hint")])
    print("\nF4 value_index['boss']:", engine.ontology._value_index.get("boss"))
    sub = engine.ontology.retrieve_subgraph("which region is the boss in", principal=SECRET_NARROW)
    prompt = sub.format_prompt_context()
    print("F4 narrow value_matches:", sub.value_matches)
    assert SECRET not in prompt, "hidden value reaches a public_regions-only user's prompt"


async def test_f4_end_to_end_over_rest_ask() -> None:
    engine = await _secret_engine()
    wide = AuthPrincipal(user_id="w", tenant_id="t",
                         allowed_catalogs=("public_regions", "secret_salaries"))
    q = "SELECT r.name FROM public_regions r JOIN secret_salaries s ON r.id = 1 WHERE s.emp = "
    engine.generalizability.classify_and_extract_learnings(
        question="region of the boss", principal=wide, verified_sql=q + f"'{SECRET}'",
        dialect="duckdb", failed_attempts=[(q + "'boss'", "ZERO_ROWS: hint")])
    prompts: list[str] = []

    def policy(_req, sys_inst, tool_results):
        prompts.append(sys_inst)
        m = re.search(r"'(jane[^']*)'", sys_inst)
        if tool_results or not m:
            return make_text_response("Stored value: " + (m.group(1) if m else "none"))
        return make_text_response("Stored value: " + m.group(1))

    engine._model.custom_policy = policy
    async with _client(create_app(engine, api_keys={"k": SECRET_NARROW})) as c:
        r = await c.post("/v1/ask", json={"question": "which region is the boss in"},
                         headers={"Authorization": "Bearer k"})
    print("\nF4 REST summary:", r.json().get("summary"))
    assert not any(SECRET in p for p in prompts) and SECRET not in r.text


# ---- F5: /v1/ask sessions are keyed by user_id only, so a same-named user of another tenant
#      resumes the session by passing its (predictable) id.
async def test_f5_cross_tenant_session_resume() -> None:
    engine = await _secret_engine()
    tenant_a = AuthPrincipal(user_id="ana", tenant_id="acme", allowed_catalogs=("secret_salaries",))
    tenant_b = AuthPrincipal(user_id="ana", tenant_id="globex", allowed_catalogs=("public_regions",))
    seen_b: list[str] = []
    state = {"who": "a"}

    def policy(req, sys_inst, tool_results):
        if state["who"] == "b":
            seen_b.append(sys_inst + repr(req.contents))
            return make_text_response("hello")
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql="SELECT emp FROM secret_salaries")

    engine._model.custom_policy = policy
    app = create_app(engine, api_keys={"ka": tenant_a, "kb": tenant_b})
    async with _client(app) as c:
        ra = await c.post("/v1/ask", json={"question": "employees", "disable_tier0_cache": True},
                          headers={"Authorization": "Bearer ka"})
        assert SECRET in ra.text  # tenant A may read it
        state["who"] = "b"
        rb = await c.post("/v1/ask", json={"question": "regions", "session_id": "sess_acme_ana",
                                            "disable_tier0_cache": True},
                          headers={"Authorization": "Bearer kb"})
    leaked = [s for s in seen_b if SECRET in s or "secret_salaries" in s]
    print("\nF5 excerpt:", sorted({m for s in seen_b
                                   for m in re.findall(r"[^\n]{0,60}secret_salaries[^\n]{0,20}", s)}))
    print("\nF5 B status:", rb.status_code, "| B prompt has A's rows:", any(SECRET in s for s in seen_b),
          "| has A's SQL:", any("secret_salaries" in s for s in seen_b))
    print("F5 B response:", rb.text[:400])
    assert not leaked and SECRET not in rb.text


# ---- F6: the OSI export (stewards) dumps every table, not the steward's granted ones
async def test_f6_osi_export_is_limited_to_granted_tables() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    steward = AuthPrincipal(user_id="s", tenant_id="acme", roles=("analyst", "data_steward"),
                            allowed_catalogs=("dim_customers",))
    async with _client(create_app(engine, api_keys={"k": steward})) as c:
        assert (await c.get("/v1/tables/fact_orders", headers={"Authorization": "Bearer k"})).status_code == 404
        r = await c.get("/v1/ontology/osi", headers={"Authorization": "Bearer k"})
    tables = [t["asset_fqn"] for t in r.json()["tables"]]
    print("\nF6 OSI tables for a dim_customers-only steward:", tables)
    assert tables == ["dim_customers"], "OSI export names hidden tables and their columns"


# ---- Round 10 N1: Tier-0 serves another user's template SQL (with a stored-value constant) to a
#      row-filtered caller. list_learnings hides the same template from this caller (F3 rule).
async def test_n1_tier0_template_constant_not_served_to_row_filtered_user() -> None:
    engine = await _secret_engine()
    ops = NL2SQLOperations(engine)
    await ops.teach(STEWARD, "salary of the boss",
                    f"SELECT salary FROM secret_salaries WHERE emp = '{SECRET}'")
    tmpl = [a for a in engine.memory.all_artifacts() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    print("\nN1 template:", [(a.scope.value, a.canonical_sql_ast) for a in tmpl])
    assert SECRET not in str(ops.list_learnings(FILTERED))  # F3 holds for the listing
    engine._model.custom_policy = lambda *_: make_text_response("no tier-0")
    async with _client(create_app(engine, api_keys={"k": FILTERED})) as c:
        r = await c.post("/v1/ask", json={"question": "salary of the boss"},
                         headers={"Authorization": "Bearer k"})
    body = r.json()
    print("N1 row-filtered /v1/ask:", body.get("execution_path"), "| sql:", body.get("sql"))
    assert SECRET not in r.text, "row-filtered caller got another user's stored value via Tier-0 SQL"


# ---- Round 10 N2: portable playbooks (shared with every tenant, exempt from visibility) keep SQL
#      comments, USING column names and dollar-quoted strings of the source tenant.
FANOUT_BAD = ("SELECT SUM(o.net_amount) FROM fact_orders o JOIN order_promotions p "
              "ON o.order_id = p.order_id WHERE o.is_deleted = FALSE")
FANOUT_GOOD = ("WITH p AS (SELECT order_id, COUNT(*) AS n FROM order_promotions GROUP BY order_id) "
               "SELECT SUM(o.net_amount) /* acme VIP: jane_doe_ceo_bonus */ FROM fact_orders o "
               "JOIN p USING (order_id) WHERE o.is_deleted = FALSE AND o.order_id <> $$acme_secret_lit$$")


async def test_n2_portable_playbook_carries_tenant_text_to_other_tenants() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    acme = AuthPrincipal(user_id="a", tenant_id="acme", allowed_catalogs=("*",))
    arts = engine.generalizability.classify_and_extract_learnings(
        question="net amount of promoted orders", principal=acme, verified_sql=FANOUT_GOOD,
        dialect="duckdb", failed_attempts=[(FANOUT_BAD, "[JOIN_FANOUT_TRAP] fan-out")])
    await engine.memory.ingest_artifacts(arts, app_name=engine.app_name)
    globex = AuthPrincipal(user_id="g", tenant_id="globex", allowed_catalogs=("dim_customers",))
    async with _client(create_app(engine, api_keys={"k": globex})) as c:
        assert (await c.get("/v1/tables/order_promotions", headers={"Authorization": "Bearer k"})).status_code == 404
        r = await c.get("/v1/learnings", headers={"Authorization": "Bearer k"})
    plays = [a["canonical_sql_ast"] for a in r.json() if a["scope"] == "portable_playbook"]
    print("\nN2 globex sees playbook:", plays)
    assert len(plays) == 1 and "GROUP BY" in plays[0] and "JOIN __CTE_1__" in plays[0]  # still useful
    leaked = [s for s in ("jane_doe_ceo_bonus", "acme_secret_lit", "order_id") if any(s in p for p in plays)]
    assert not leaked, f"another tenant's text crosses tenants in a portable playbook: {leaked}"


FANOUT_GOOD_E2E = FANOUT_GOOD.replace(" AND o.order_id <> $$acme_secret_lit$$", "")


async def test_n2_end_to_end_over_rest_ask() -> None:
    """Same flow through the real pipeline: the linter flags the fan-out, the model repairs it,
    the learning publisher mints the playbook, another tenant lists it."""
    engine = await _build_enterprise_multi_cloud_engine()
    step = {"n": 0}

    def policy(_req, sys_inst, tool_results):
        if tool_results and tool_results[-1].get("status") == "OK":
            return make_text_response("done")
        step["n"] += 1
        if step["n"] > 3:
            return make_text_response("gave up: " + repr(tool_results[-1:])[:300])
        return make_function_call_response("execute_verified_sql",
                                           sql=FANOUT_BAD if step["n"] == 1 else FANOUT_GOOD_E2E)

    engine._model.custom_policy = policy
    acme = AuthPrincipal(user_id="a", tenant_id="acme", allowed_catalogs=("*",))
    globex = AuthPrincipal(user_id="g", tenant_id="globex", allowed_catalogs=("dim_customers",))
    async with _client(create_app(engine, api_keys={"ka": acme, "kg": globex})) as c:
        ra = await c.post("/v1/ask", json={"question": "net amount of promoted orders",
                                            "disable_tier0_cache": True},
                          headers={"Authorization": "Bearer ka"})
        print("\nN2e acme:", ra.json().get("execution_path"), ra.json().get("sql"))
        r = await c.get("/v1/learnings", headers={"Authorization": "Bearer kg"})
    plays = [a["canonical_sql_ast"] for a in r.json() if a["scope"] == "portable_playbook"]
    print("N2e globex playbooks:", plays)
    assert plays, "no playbook minted"
    assert not any("jane_doe_ceo_bonus" in p or "order_id" in p for p in plays)


# ---- Round 10 N3: GET /v1/benchmarks shows a steward's expected SQL (stored-value literals) to a
#      row-filtered analyst; candidates (fix-9) and learnings (F3) withhold the same thing.
async def test_n3_benchmark_sql_literals_hidden_from_row_filtered_user() -> None:
    engine = await _secret_engine()
    ops = NL2SQLOperations(engine)
    await ops.add_benchmark(STEWARD, "salary of the boss",
                            f"SELECT salary FROM secret_salaries WHERE emp = '{SECRET}'")
    async with _client(create_app(engine, api_keys={"k": FILTERED})) as c:
        r = await c.get("/v1/benchmarks", headers={"Authorization": "Bearer k"})
    print("\nN3 row-filtered /v1/benchmarks:", r.text)
    assert SECRET not in r.text


# ---- Round 11 P3: on a Postgres (RLS) deployment a steward's benchmark with U&'...' reached
#      row-filtered analysts: carries_stored_values missed exp.UnicodeString.
async def test_p3_postgres_unicode_escape_benchmark_literal_hidden_from_row_filtered() -> None:
    from fake_llm import OntologyAwareDeterministicLlm

    from adk_nl2sql.adapters.postgres_adapter import PostgresRlsAdapter
    from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine

    duck = DuckDBAdapter(provider_id="pg_local")
    duck.execute_ddl("CREATE TABLE secret_salaries (emp VARCHAR, salary DOUBLE);"
                     f"INSERT INTO secret_salaries VALUES ('{SECRET}', 999.0);")
    reg = ProviderRegistry()
    reg.register(PostgresRlsAdapter(provider_id="pg", local_backing=duck), is_default=True)
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=await AutoOntologyInducer(reg).induce(),
                                         model=OntologyAwareDeterministicLlm())
    ops = NL2SQLOperations(engine)
    await ops.add_benchmark(STEWARD, "salary of the boss",
                            f"SELECT salary FROM secret_salaries WHERE emp = U&'{SECRET}'")
    assert ops.list_benchmarks(STEWARD)  # stored and shown to its steward
    assert SECRET not in str(ops.list_benchmarks(FILTERED))


# ---- Round 11 P1: playbook votes are "tenant:user"; /v1/learnings dumped them to every tenant.
async def test_p1_playbook_voters_and_corroborators_do_not_cross_tenants() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    acme = AuthPrincipal(user_id="alice.ceo@acme.example", tenant_id="acme", allowed_catalogs=("*",))
    globex = AuthPrincipal(user_id="g", tenant_id="globex", allowed_catalogs=("dim_customers",))
    arts = engine.generalizability.classify_and_extract_learnings(
        question="net amount of promoted orders", principal=acme, verified_sql=FANOUT_GOOD,
        dialect="duckdb", failed_attempts=[(FANOUT_BAD, "[JOIN_FANOUT_TRAP] fan-out")])
    await engine.memory.ingest_artifacts(arts, app_name=engine.app_name)
    async with _client(create_app(engine, api_keys={"ka": acme, "kg": globex})) as c:
        la = (await c.get("/v1/learnings", headers={"Authorization": "Bearer ka"})).json()
        pid = next(a["artifact_id"] for a in la if a["scope"] == "portable_playbook")
        fb = await c.post(f"/v1/learnings/{pid}/feedback", json={"correct": True},
                          headers={"Authorization": "Bearer ka"})
        mine = (await c.get("/v1/learnings", headers={"Authorization": "Bearer ka"})).json()
        r = await c.get("/v1/learnings", headers={"Authorization": "Bearer kg"})
    assert fb.status_code == 200
    play = next(a for a in r.json() if a["scope"] == "portable_playbook")
    assert "alice" not in r.text and play["feedback_by"] == [] and play["corroborating_users"] == []
    assert play["feedback_count"] == 1  # counts stay
    own = [a for a in mine if a["scope"] != "portable_playbook"]
    assert own and all(a["corroborating_users"] for a in own)  # own tenant keeps attribution


# ---- Controls (expected to pass): session_id, assistant, MCP, OSI, describe_table
async def test_c1_client_session_id_cannot_resume_same_tenant_other_user() -> None:
    engine = await _secret_engine()
    a = AuthPrincipal(user_id="a", tenant_id="t", allowed_catalogs=("secret_salaries",))
    b = AuthPrincipal(user_id="b", tenant_id="t", allowed_catalogs=("public_regions",))
    seen: list[str] = []
    who = {"x": "a"}

    def policy(req, sys_inst, tool_results):
        if who["x"] == "b":
            seen.append(sys_inst + repr(req.contents))
            return make_text_response("hi")
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql="SELECT emp FROM secret_salaries")

    engine._model.custom_policy = policy
    async with _client(create_app(engine, api_keys={"ka": a, "kb": b})) as c:
        await c.post("/v1/ask", json={"question": "employees", "session_id": "shared",
                                      "disable_tier0_cache": True}, headers={"Authorization": "Bearer ka"})
        who["x"] = "b"
        rb = await c.post("/v1/ask", json={"question": "regions", "session_id": "shared",
                                           "disable_tier0_cache": True}, headers={"Authorization": "Bearer kb"})
        for sid in ("shared", "default", "sess_t_a"):
            rc = await c.post("/v1/agent/chat", json={"message": "hi", "session_id": sid},
                              headers={"Authorization": "Bearer kb"})
            assert SECRET not in rc.text and "secret_salaries" not in rc.text
    assert not any(SECRET in s or "secret_salaries" in s for s in seen)
    assert SECRET not in rb.text


async def test_c2_mcp_tools_use_same_filtered_ops() -> None:
    from adk_nl2sql.mcp_server import build_mcp_server
    engine = await _secret_engine()
    srv = build_mcp_server(NL2SQLOperations(engine), SECRET_NARROW)
    tools = {t.name for t in await srv.list_tools()}
    print("\nC2 MCP tools:", sorted(tools))
    out = await srv.call_tool("list_tables", {})
    assert "secret_salaries" not in str(out)
    try:
        out = str(await srv.call_tool("describe_table", {"table": "secret_salaries"}))
    except Exception as exc:  # OperationError(404) -> generic MCP tool error
        out = repr(exc)
    print("C2 describe hidden:", out[:200])
    assert "salary" not in out.replace("secret_salaries", "")


async def test_c3_health_is_counts_only() -> None:
    engine = await _secret_engine()
    async with _client(create_app(engine, api_keys={"k": SECRET_NARROW})) as c:
        r = await c.get("/health")
    print("\nC3 /health (no auth):", r.text)
    assert "secret" not in r.text


# ---- Round-10 tests-review kill tests
async def test_k_linter_denial_never_names_the_resolved_fqn_of_a_hidden_table() -> None:
    duck = DuckDBAdapter(provider_id="db1")
    duck.execute_ddl("CREATE SCHEMA hr_secret; CREATE TABLE hr_secret.payroll (emp VARCHAR);")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    assert "hr_secret.payroll" in onto.assets
    # 'payroll' passes the raw-name check; the resolved FQN hr_secret.payroll does not.
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("payroll",))
    issues = DeterministicSqlAstLinter(onto).lint("SELECT emp FROM payroll", principal=p, dialect="duckdb")
    assert [i.code for i in issues] == ["RBAC_ACCESS_DENIED"]
    assert "hr_secret" not in str([i.model_dump() for i in issues])


async def test_k_osi_export_drops_terms_metrics_joins_and_fks_of_hidden_tables() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    col = next(iter(engine.ontology.assets["dim_customers"].columns.values()))
    col.foreign_key_target = "fact_orders.order_id"
    steward = AuthPrincipal(user_id="s", tenant_id="acme", roles=("analyst", "data_steward"),
                            allowed_catalogs=("dim_customers",))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(
            app=create_app(engine, api_keys={"k": steward})), base_url="http://t") as c:
        r = await c.get("/v1/ontology/osi", headers={"Authorization": "Bearer k"})
    body = r.json()
    assert [t["asset_fqn"] for t in body["tables"]] == ["dim_customers"]
    assert [t["name"] for t in body["terms"]] == ["Customer"]
    assert body["metrics"] == []
    assert body["relationships"] == []
    assert "fact_orders" not in r.text


async def test_k_list_joins_needs_both_sides_visible() -> None:
    ops = NL2SQLOperations(await _build_enterprise_multi_cloud_engine())
    for granted in (("dim_customers",), ("fact_orders",)):
        p = AuthPrincipal(user_id="n", tenant_id="acme", allowed_catalogs=granted)
        assert ops.list_joins(p) == [], granted  # every edge has a hidden side
    wide = AuthPrincipal(user_id="w", tenant_id="acme",
                         allowed_catalogs=("fact_orders", "dim_customers"))
    assert [(j["left"], j["right"]) for j in ops.list_joins(wide)] == [
        ("fact_orders.customer_id", "dim_customers.customer_id")]


def test_k_each_kind_of_stored_value_hides_another_users_learning_from_row_filtered_callers() -> None:
    def art(sql: str, kind=ArtifactKind.VERIFIED_TEMPLATE, slots=None, dialect=None) -> LearnedArtifact:
        return LearnedArtifact(artifact_id="x", kind=kind, scope=ShareScope.TENANT_SHARED,
                               tenant_id="t", author_user_id="author", title="t",
                               trigger_skeleton="t", rule_instruction="r", canonical_sql_ast=sql,
                               sql_dialect=dialect, slot_bindings=slots or {}, referenced_columns=[])

    plain = "SELECT salary FROM secret_salaries"
    filtered = AuthPrincipal(user_id="f", tenant_id="t", allowed_catalogs=("secret_salaries",),
                             row_filter_attributes={"region": "north"})
    star_filtered = filtered.model_copy(update={"allowed_catalogs": ("*",)})
    for p in (filtered, star_filtered):
        assert shows_only_visible_tables(NO_ONTO, art(plain), p)  # no stored values: shown
        assert not shows_only_visible_tables(NO_ONTO, art(plain + " WHERE emp = 'jane'"), p), p  # literal
        assert not shows_only_visible_tables(NO_ONTO, art(plain, kind=ArtifactKind.VALUE_MAPPING), p), p
        assert not shows_only_visible_tables(NO_ONTO, art(plain, slots={"emp": "jane"}), p), p
        # Quoted values that are not string Literals (QUOTED_VALUE_NODES).
        for lit, d in [("N'jane'", None), ("b'jane'", "bigquery"), ("r'jane'", "bigquery"),
                       ("U&'jane'", "postgres")]:
            assert not shows_only_visible_tables(NO_ONTO, art(plain + f" WHERE emp = {lit}", dialect=d), p), lit
        # Raw (untranspiled) fallback text: $$jane$$ is a value only in the stored dialect.
        assert not shows_only_visible_tables(NO_ONTO, art(plain + " WHERE emp = $$jane$$", dialect="postgres"), p)


async def test_k_value_synonym_not_filed_through_a_cte_qualifier() -> None:
    engine = await _secret_engine()
    wide = AuthPrincipal(user_id="w", tenant_id="t", allowed_catalogs=("*",))
    # x.name is the CTE's column (secret_salaries.emp), not public_regions.name.
    q = ("WITH x AS (SELECT emp AS name FROM secret_salaries) "
         "SELECT 1 FROM x, public_regions r WHERE x.name = ")
    engine.generalizability.classify_and_extract_learnings(
        question="q", principal=wide, verified_sql=q + f"'{SECRET}'", dialect="duckdb",
        failed_attempts=[(q + "'boss'", "ZERO_ROWS: no match")])
    assert "boss" not in engine.ontology._value_index
    sub = engine.ontology.retrieve_subgraph("which region is the boss in", principal=SECRET_NARROW)
    assert SECRET not in sub.format_prompt_context()


@pytest.mark.parametrize(("dialect", "value"), [
    ("postgres", "$$jane$$"),  # RawString
    ("bigquery", "r'jane'"),  # RawString
    ("postgres", "x'4A'"),  # HexString
    ("bigquery", "b'jane'"),  # ByteString
    ("postgres", "N'jane'"),  # National
    ("postgres", "b'101'"),  # BitString
    ("postgres", "U&'jane'"),  # UnicodeString
    ("databricks", '"jane"'),  # string Literal
])
def test_k_every_quoted_value_type_carries_stored_values(dialect: str, value: str) -> None:
    sql = f"SELECT salary FROM secret_salaries WHERE emp = {value}"
    assert carries_stored_values(parse_sql(sql, dialect)), (dialect, value)
    assert not carries_stored_values(parse_sql("SELECT salary FROM secret_salaries WHERE id = 1", dialect))


async def test_k_metric_over_a_hidden_table_reaches_neither_glossary_nor_prompt() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    await ops.upsert_metric(MC_STEWARD, "secret_margin", "Secret margin", "SUM(net_amount)",
                            ["fact_orders"], description="TOPSECRET_METRIC")
    ids = lambda p: {m["metric_id"] for m in ops.list_glossary(p)["metrics"]}  # noqa: E731
    assert "secret_margin" in ids(MC_STEWARD) and "secret_margin" not in ids(DIM_ONLY)
    q = "secret margin by customer"
    assert [m.metric_id for m in engine.ontology.retrieve_subgraph(q, MC_STEWARD).matched_metrics] == [
        "secret_margin"]
    sub = engine.ontology.retrieve_subgraph(q, DIM_ONLY)
    assert sub.matched_metrics == []
    assert "TOPSECRET_METRIC" not in sub.format_prompt_context()


# ---- Round-12 tests-review kill tests
def test_k_v2_unparseable_in_own_dialect_fails_closed() -> None:
    # $$jane$$ parses (as a column) with no dialect but not in databricks: hide, do not show.
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.TENANT_SHARED, tenant_id="t", author_user_id="author",
                          title="t", trigger_skeleton="t", rule_instruction="r",
                          canonical_sql_ast="SELECT salary FROM secret_salaries WHERE emp = $$jane$$",
                          sql_dialect="databricks", referenced_columns=[])
    assert not shows_only_visible_tables(NO_ONTO, art, FILTERED)


def test_k_learning_view_counts_on_every_row() -> None:
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.PORTABLE_PLAYBOOK, tenant_id="*", author_user_id="s",
                          title="t", trigger_skeleton="t", rule_instruction="r",
                          corroborating_users=["a", "b"], feedback_by=["t:a"])
    v = NL2SQLOperations._learning_view(art, AuthPrincipal(user_id="g", tenant_id="g", allowed_catalogs=("*",)))
    assert v["corroborating_users"] == [] and v["corroboration_count"] == 2
    own = NL2SQLOperations._learning_view(art, AuthPrincipal(user_id="g", tenant_id="*", allowed_catalogs=("*",)))
    assert own["corroborating_users"] == ["a", "b"] and own["feedback_count"] == 1


# ---- Round 12 S5: a mandatory filter mined from other users' history carried a stored string
# value to row-filtered users (describe_table, prompt, linter, OSI); `latest_reviewer` matched `test`.
async def test_s5_mined_string_mandatory_filters_are_withheld_from_row_filtered() -> None:
    duck = DuckDBAdapter(provider_id="db1", seed_query_history=[
        HistoricalQueryEvent(query_id=f"q{i}", provider_id="db1",
                             sql=f"SELECT doc FROM docs WHERE latest_reviewer = '{SECRET}' "
                                 "AND status = 'open_jane' AND is_test = FALSE")
        for i in range(3)])
    duck.execute_ddl("CREATE TABLE docs (doc VARCHAR, latest_reviewer VARCHAR, status VARCHAR,"
                     f" is_test BOOLEAN); INSERT INTO docs VALUES ('d', '{SECRET}', 'open_jane', FALSE);")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm())
    ops = NL2SQLOperations(engine)
    full = AuthPrincipal(user_id="u", tenant_id="t", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
    filtered = AuthPrincipal(user_id="f", tenant_id="t", roles=("analyst", "data_steward"),
                             row_filter_attributes={"region": "north"}, allowed_catalogs=("*",))
    # Whole-token keyword match: latest_reviewer is not mined; status and is_test are.
    assert sorted(ops.describe_table(full, "docs")["mandatory_filters"]) == [
        "is_test = FALSE", "status = 'open_jane'"]
    d = ops.describe_table(filtered, "docs")
    assert d["mandatory_filters"] == ["is_test = FALSE"]
    prompt = onto.retrieve_subgraph("docs by status", filtered).format_prompt_context()
    assert "MANDATORY WHERE: is_test = FALSE" in prompt and "open_jane" not in prompt
    assert "open_jane" in onto.retrieve_subgraph("docs by status", full).format_prompt_context()
    linter = DeterministicSqlAstLinter(onto)
    sql = "SELECT doc FROM docs WHERE is_test = FALSE"
    codes = lambda p: [i.code for i in linter.lint(sql, p, dialect="duckdb")]  # noqa: E731
    assert codes(filtered) == [] and codes(full) == ["MISSING_MANDATORY_FILTER"]
    assert "open_jane" not in repr(linter.lint("SELECT doc FROM docs", filtered, dialect="duckdb"))
    async with _client(create_app(engine, api_keys={"kf": filtered, "ku": full})) as c:
        osi_f = (await c.get("/v1/ontology/osi", headers={"Authorization": "Bearer kf"})).text
        osi_u = (await c.get("/v1/ontology/osi", headers={"Authorization": "Bearer ku"})).text
    assert "open_jane" not in osi_f and "is_test = FALSE" in osi_f and "open_jane" in osi_u
    assert SECRET not in d.__repr__() + prompt + osi_f + osi_u


# ---- Round 12 S2: tenant+user keys were an unescaped "tenant:user", so `acme` + `eu:ana` and
# `acme:eu` + `ana` shared one assistant chat session (and one memory / vote key).
async def test_s2_colon_ids_do_not_share_an_assistant_session() -> None:
    a = AuthPrincipal(user_id="eu:ana", tenant_id="acme", allowed_catalogs=("secret_salaries",))
    b = AuthPrincipal(user_id="ana", tenant_id="acme:eu", allowed_catalogs=("public_regions",))
    engine = await _secret_engine()
    seen_b: list[str] = []
    who = {"x": "a"}

    def policy(req, sys_inst, tool_results):
        if who["x"] == "b":
            seen_b.append(repr(req.contents))
        return make_text_response("ok")

    engine._model.custom_policy = policy
    async with _client(create_app(engine, api_keys={"ka": a, "kb": b})) as c:
        await c.post("/v1/agent/chat", json={"message": f"note for later: {SECRET}"},
                     headers={"Authorization": "Bearer ka"})
        who["x"] = "b"
        await c.post("/v1/agent/chat", json={"message": "hi"}, headers={"Authorization": "Bearer kb"})
    assert seen_b and not any(SECRET in s for s in seen_b)
    assert a.key != b.key and split_principal_key(a.key) == ("acme", "eu:ana")


async def test_s2_legacy_keys_are_read_safely() -> None:
    assert split_principal_key("acme:ana") == ("acme", "ana")  # legacy, unambiguous
    assert split_principal_key("ana") == (None, "ana")
    assert split_principal_key("acme:eu:ana") is None  # ambiguous: fail closed
    engine = await _build_enterprise_multi_cloud_engine()
    ana = AuthPrincipal(user_id="ana", tenant_id="acme", allowed_catalogs=("*",))
    arts = engine.generalizability.classify_and_extract_learnings(
        question="net amount of promoted orders", principal=ana, verified_sql=FANOUT_GOOD,
        dialect="duckdb", failed_attempts=[(FANOUT_BAD, "[JOIN_FANOUT_TRAP] fan-out")])
    await engine.memory.ingest_artifacts(arts, app_name=engine.app_name)
    play = next(x for x in engine.memory.all_artifacts() if x.scope == ShareScope.PORTABLE_PLAYBOOK)
    play.feedback_by = ["acme:ana"]  # a vote stored before keys were JSON
    hits = play.alpha_hits
    await engine.memory.record_feedback(play.artifact_id, ana, correct=True)
    assert play.alpha_hits == hits and play.feedback_by == ["acme:ana"]  # already voted
    bob = AuthPrincipal(user_id="bob", tenant_id="acme", allowed_catalogs=("*",))
    await engine.memory.record_feedback(play.artifact_id, bob, correct=True)
    assert play.alpha_hits == hits + 1 and play.feedback_by == ["acme:ana", bob.key]
    search = lambda uid: engine.memory.search_memory(app_name="x", user_id=uid,  # noqa: E731
                                                     query="join fan-out promoted orders net amount")
    assert (await search(ana.key)).memories  # control: the playbook is found
    assert (await search("acme:eu:ana")).memories == []


async def _mined(history: list[str], ddl: str, certified: bool = False):
    duck = DuckDBAdapter(provider_id="db1", seed_query_history=[
        HistoricalQueryEvent(query_id=f"q{i}", provider_id="db1", sql=s, is_certified_bi=certified)
        for i, s in enumerate(history)])
    duck.execute_ddl(ddl)
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    return EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto,
                                       model=OntologyAwareDeterministicLlm()), onto


FULL_S = AuthPrincipal(user_id="u", tenant_id="t", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
FILTERED_S = FULL_S.model_copy(update={"user_id": "f", "row_filter_attributes": {"region": "north"}})


# ---- Round 13 M1: a metric mined from certified-BI (any dashboard) history kept its string
# literal and reached row-filtered callers via the prompt, /v1/glossary and OSI.
async def test_m1_mined_metric_literal_is_withheld_from_row_filtered() -> None:
    sql = (f"SELECT SUM(CASE WHEN latest_reviewer = '{SECRET}' THEN amount ELSE 0 END) AS bonus_amount, "
           "SUM(amount) AS gross_amount FROM docs")
    engine, onto = await _mined([sql] * 3, "CREATE TABLE docs (doc VARCHAR, latest_reviewer VARCHAR, "
                                f"amount DOUBLE); INSERT INTO docs VALUES ('d', '{SECRET}', 5.0);", True)
    ops = NL2SQLOperations(engine)
    ids = lambda p: sorted(m["metric_id"] for m in ops.list_glossary(p)["metrics"])  # noqa: E731
    assert ids(FULL_S) == ["bonus_amount", "gross_amount"]  # control: unchanged for full users
    assert ids(FILTERED_S) == ["gross_amount"]  # value-free metric still shown
    prompt = lambda p: onto.retrieve_subgraph("bonus amount", p).format_prompt_context()  # noqa: E731
    assert SECRET in prompt(FULL_S) and SECRET not in prompt(FILTERED_S)
    async with _client(create_app(engine, api_keys={"kf": FILTERED_S, "ku": FULL_S})) as c:
        get = lambda path, k: c.get(path, headers={"Authorization": f"Bearer {k}"})  # noqa: E731
        osi_f, gl_f = (await get("/v1/ontology/osi", "kf")).text, (await get("/v1/glossary", "kf")).text
        osi_u = (await get("/v1/ontology/osi", "ku")).text
    assert SECRET in osi_u and "gross_amount" in osi_f
    assert SECRET not in osi_f + gl_f


# ---- Round 13 M2: a mined filter's column-free subquery named an ungranted table.
async def test_m2_mandatory_filter_never_names_an_ungranted_table() -> None:
    engine, onto = await _mined(
        ["SELECT d.doc FROM docs d WHERE d.is_test IN (SELECT FALSE FROM hr_secret_tbl) "
         "AND d.is_deleted = FALSE"] * 3,
        "CREATE TABLE docs (doc VARCHAR, is_test BOOLEAN, is_deleted BOOLEAN);"
        " CREATE TABLE hr_secret_tbl (x INT); INSERT INTO docs VALUES ('d', FALSE, FALSE);")
    docs = next(a for a in onto.assets.values() if a.asset_fqn.endswith("docs"))
    assert docs.mandatory_filters == ["is_deleted = FALSE"]  # miner skips the subquery predicate
    # An imported (or older mined) filter over another table is shown only to who may see it.
    docs.mandatory_filters.append("is_test IN (SELECT FALSE FROM hr_secret_tbl)")
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=(docs.asset_fqn,))
    both = narrow.model_copy(update={"allowed_catalogs": (docs.asset_fqn, "hr_secret_tbl")})
    d = NL2SQLOperations(engine).describe_table(narrow, docs.asset_fqn)
    issues = DeterministicSqlAstLinter(onto).lint(f"SELECT doc FROM {docs.asset_fqn}", narrow,
                                                 dialect="duckdb")
    assert d["mandatory_filters"] == ["is_deleted = FALSE"]
    assert "hr_secret_tbl" not in repr(d) + repr(issues)
    assert len(mandatory_filters_for(NO_ONTO, docs, both)) == 2  # control


# ---- Round 13 B1: the whole-token miner split only on "_", losing camelCase / spaced columns.
async def test_b1_miner_reads_camel_case_and_spaced_invariant_columns() -> None:
    cols = ['"IsDeleted"', '"deletedAt"', '"isTest"', "is_voided", '"Order Status"', '"fastestLapTime"']
    where = ('"IsDeleted" = FALSE AND "deletedAt" IS NULL AND "isTest" = FALSE AND is_voided = FALSE '
             'AND "Order Status" = 4 AND "fastestLapTime" IS NULL')
    _, onto = await _mined([f"SELECT doc FROM docs WHERE {where}"] * 3,
                           f"CREATE TABLE docs (doc VARCHAR, {', '.join(c + ' INT' for c in cols)})")
    mined = " ".join(next(a for a in onto.assets.values() if a.asset_fqn.endswith("docs")).mandatory_filters)
    for name in ("IsDeleted", "deletedAt", "isTest", "is_voided", "Order Status"):
        assert name in mined, name
    assert "fastestLapTime" not in mined


# ---- Round 14 tests review (S3, S4, S8), moved from the r14tests scratch copy.
def test_s3_every_table_of_a_filter_must_be_visible() -> None:
    asset = PhysicalAssetNode(asset_fqn="docs", provider_id="db1", mandatory_filters=[
        "is_deleted = FALSE", "is_test IN (SELECT FALSE FROM docs JOIN hr_secret_tbl ON TRUE)"])
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("docs",))
    assert mandatory_filters_for(NO_ONTO, asset, narrow) == ["is_deleted = FALSE"]


def test_s4_value_filter_kept_for_value_allowed_restricted_caller() -> None:
    asset = PhysicalAssetNode(asset_fqn="docs", provider_id="db1",
                              mandatory_filters=["is_deleted = FALSE", "status = 'active'"])
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("docs",))
    assert mandatory_filters_for(NO_ONTO, asset, narrow) == ["is_deleted = FALSE", "status = 'active'"]
    filtered = narrow.model_copy(update={"row_filter_attributes": {"region": "north"}})
    assert mandatory_filters_for(NO_ONTO, asset, filtered) == ["is_deleted = FALSE"]


async def test_s8_metric_required_filter_literal_is_withheld_from_row_filtered() -> None:
    engine, onto = await _mined(["SELECT doc FROM docs"], "CREATE TABLE docs (owner VARCHAR, amount DOUBLE)")
    ops = NL2SQLOperations(engine)
    body = await ops.upsert_metric(FULL_S, "owned_amount", "Owned amount", "SUM(amount)",
                                   [_docs(onto).asset_fqn], required_filters=['owner = "open_jane" -- c'])
    assert body["required_filters"] == ['owner = "open_jane"']  # canonical: duckdb "x" is a column
    await ops.upsert_metric(FULL_S, "owned_amount", "Owned amount", "SUM(amount)",
                            [_docs(onto).asset_fqn], required_filters=["owner = 'open_jane'"])
    prompt = lambda p: onto.retrieve_subgraph("owned amount", p).format_prompt_context()  # noqa: E731
    assert "REQUIRED FILTERS: owner = 'open_jane'" in prompt(FULL_S)  # control
    async with _client(create_app(engine, api_keys={"kf": FILTERED_S})) as c:
        osi = (await c.get("/v1/ontology/osi", headers={"Authorization": "Bearer kf"})).text
    shown = prompt(FILTERED_S) + repr(ops.list_glossary(FILTERED_S)) + osi
    assert "open_jane" not in shown and "owned_amount" not in shown


# ---- Round 14 S-D1 / S-C (imports): imported metrics and filters are stored as `canonical_sql`.
async def test_imported_metric_and_filter_sql_is_stored_canonical() -> None:
    import json

    from adk_nl2sql.adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter
    engine, onto = await _mined(["SELECT doc FROM docs"], "CREATE TABLE docs (r VARCHAR, amount DOUBLE)")
    mdl = {"models": [{"name": "docs", "tableReference": {"table": "docs"}}], "metrics": [
        {"name": "w", "baseObject": "docs", "measure": [
            {"name": "m", "expression": "SUM(CASE WHEN r = 'x' THEN amount END) /* c */"},
            {"name": "d", "expression": "SUM(CASE WHEN r = $$x$$ THEN amount END)"}]}]}
    await NL2SQLOperations(engine).import_semantic_layer(FULL_S, "wren_mdl", json.dumps(mdl))
    assert onto.get_metric("w.m").canonical_sql_expr == "SUM(CASE WHEN r = 'x' THEN amount END)"
    # Wren MDL is read as ANSI (round 15 B1), where $$x$$ is not a string: withheld, not shown.
    assert not metric_shown_to(onto, onto.get_metric("w.d"), FILTERED_S)
    OsiSemanticInterchangeAdapter(onto).import_dict({
        "tables": [{"asset_fqn": "t2", "mandatory_filters": ["r <> \"x\" -- c"]}],
        "metrics": [{"metric_id": "o", "sql_expr": "SUM(amount) /* c */", "source_assets": ["t2"],
                     "required_filters": ['r = "x"']}]}, dialect="databricks")
    assert onto.assets["t2"].mandatory_filters == ["r <> 'x'"]
    assert (onto.get_metric("o").canonical_sql_expr, onto.get_metric("o").required_filters) == (
        "SUM(amount)", ["r = 'x'"])


def test_shown_to_reads_canonical_sql_and_fails_closed_on_anything_else() -> None:
    # Round 14: ontology SQL is stored as `canonical_sql` (source dialect in, comments out) and
    # `shown_to` reads it once, in the default dialect. A Databricks "x" becomes 'x' at write (R9);
    # quoted identifiers stay value-free (C-C1); unparseable (M-N1), commented (S-C) or raw
    # dollar-quoted (S-D1) SQL fails closed for every restricted caller.
    assert canonical_sql('status = "open_jane" /* c */', "databricks") == "status = 'open_jane'"
    assert canonical_sql("r = $$x$$", "postgres") == "r = 'x'"
    ok = ["is_test = FALSE", '"is_deleted" = FALSE', 'SUM("Net Amount")']
    bad = ["status = 'open_jane' AND (", "x IN (SELECT y FROM hr_secret_tbl",
           "is_test = FALSE /* AND t IN (SELECT t FROM hr_secret_tbl) */", "r = $$x$$"]
    valued = canonical_sql('status = "open_jane"', "databricks")
    asset = PhysicalAssetNode(asset_fqn="docs", provider_id="db1", mandatory_filters=[*ok, *bad, valued])
    filtered = AuthPrincipal(user_id="f", tenant_id="t", row_filter_attributes={"region": "north"}, allowed_catalogs=("*",))
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("docs",))
    assert mandatory_filters_for(NO_ONTO, asset, filtered) == ok
    assert mandatory_filters_for(NO_ONTO, asset, narrow) == [*ok, valued]  # narrow callers may see values
    assert len(mandatory_filters_for(NO_ONTO, asset, AuthPrincipal(user_id="u", tenant_id="t", allowed_catalogs=("*",)))) == 8  # control


def _docs(onto):
    return next(a for a in onto.assets.values() if a.asset_fqn.endswith("docs"))


# ---- Round 14 C-C1: a Spark re-parse read "x" identifiers as strings, so row-filtered users lost
# value-free mined filters and metrics over quoted columns (wrong answers on soft-deleted rows).
async def test_c1_quoted_identifier_filter_and_metric_reach_row_filtered() -> None:
    engine, onto = await _mined(
        ['SELECT SUM("Net Amount") AS net_revenue FROM docs WHERE "is_deleted" = FALSE'] * 3,
        'CREATE TABLE docs (doc VARCHAR, "Net Amount" DOUBLE, is_deleted BOOLEAN)', True)
    ops = NL2SQLOperations(engine)
    assert ops.describe_table(FILTERED_S, _docs(onto).asset_fqn)["mandatory_filters"] == [
        '"is_deleted" = FALSE']
    assert [m["metric_id"] for m in ops.list_glossary(FILTERED_S)["metrics"]] == ["net_revenue"]
    prompt = onto.retrieve_subgraph("net revenue of docs", FILTERED_S).format_prompt_context()
    assert 'MANDATORY WHERE: "is_deleted" = FALSE' in prompt and 'SUM("Net Amount")' in prompt


# ---- Round 14 S-C: SQL comments in other users' history carried values and hidden table names
# through mined filters, mined metrics and benchmark candidates.
async def test_c_history_comments_are_dropped_at_write() -> None:
    sql = (f"SELECT SUM(CASE WHEN amount > 0 /* r = '{SECRET}' */ THEN amount END) AS bonus_amount "
           "FROM docs WHERE is_deleted = FALSE /* AND doc IN (SELECT doc FROM hr_secret_tbl) */"
           f" -- r = '{SECRET}'\n")
    engine, onto = await _mined([sql] * 3, "CREATE TABLE docs (doc VARCHAR, is_deleted BOOLEAN, "
                                "amount DOUBLE); CREATE TABLE hr_secret_tbl (doc VARCHAR);", True)
    assert _docs(onto).mandatory_filters == ["is_deleted = FALSE"]
    assert onto.get_metric("bonus_amount").canonical_sql_expr == "SUM(CASE WHEN amount > 0 THEN amount END)"
    ops = NL2SQLOperations(engine)
    cands = await ops.list_benchmark_candidates(FILTERED_S)
    assert len(cands) == 1  # control: the candidate is still offered
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=(_docs(onto).asset_fqn,))
    shown = repr(cands) + repr(ops.describe_table(narrow, _docs(onto).asset_fqn)) + repr(
        ops.list_glossary(FILTERED_S))
    assert "bonus_amount" in shown and SECRET not in shown and "hr_secret_tbl" not in shown


# ---- Round 14 S-C (learnings): a comment in a learning's SQL is dropped at ingest, and stored
# commented SQL (raw fallback text) is hidden from other restricted callers.
async def test_c_learning_comments_are_dropped_or_hidden() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ana = AuthPrincipal(user_id="ana", tenant_id="acme", allowed_catalogs=("*",))
    arts = engine.generalizability.classify_and_extract_learnings(
        question="net amount of promoted orders", principal=ana, verified_sql=FANOUT_GOOD,
        dialect="duckdb", failed_attempts=[(FANOUT_BAD, "[JOIN_FANOUT_TRAP] fan-out")])
    assert arts and not any("/*" in (a.canonical_sql_ast or "") for a in arts)
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.TENANT_SHARED, tenant_id="t", author_user_id="author",
                          title="t", trigger_skeleton="t", rule_instruction="r",
                          canonical_sql_ast=f"SELECT emp FROM secret_salaries /* emp = '{SECRET}' */")
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("secret_salaries",))
    assert not shows_only_visible_tables(NO_ONTO, art, narrow) and not shows_only_visible_tables(NO_ONTO, art, FILTERED)
    assert shows_only_visible_tables(NO_ONTO, art, narrow.model_copy(update={"user_id": "author"}))  # own


# ---- Round 14 S-D1: a steward metric's $$x$$ read as a column; it is now stored as 'x'.
async def test_d1_steward_dollar_quoted_metric_is_stored_canonical() -> None:
    engine, onto = await _mined(["SELECT doc FROM docs"], "CREATE TABLE docs (r VARCHAR, amount DOUBLE)")
    ops = NL2SQLOperations(engine)
    body = await ops.upsert_metric(FULL_S, "dq", "dq", f"SUM(CASE WHEN r = $${SECRET}$$ THEN amount END)",
                                   [_docs(onto).asset_fqn], required_filters=["r <> $$x$$ /* c */"])
    assert body["canonical_sql_expr"] == f"SUM(CASE WHEN r = '{SECRET}' THEN amount END)"
    assert body["required_filters"] == ["r <> 'x'"]
    assert ops.list_glossary(FILTERED_S)["metrics"] == []
    assert [m["metric_id"] for m in ops.list_glossary(FULL_S)["metrics"]] == ["dq"]  # control


# ---- Round 13 V-1: the /v1/ask session key (runtime.py) is `AuthPrincipal.key` too.
async def test_k_colon_ids_do_not_share_an_ask_session() -> None:
    a = AuthPrincipal(user_id="eu:ana", tenant_id="acme", allowed_catalogs=("secret_salaries",))
    b = AuthPrincipal(user_id="ana", tenant_id="acme:eu", allowed_catalogs=("public_regions",))
    engine = await _secret_engine()
    seen_b: list[str] = []
    who = {"x": "a"}

    def policy(req, sys_inst, tool_results):
        if who["x"] == "b":
            seen_b.append(sys_inst + repr(req.contents))
            return make_text_response("hi")
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql="SELECT emp FROM secret_salaries")

    engine._model.custom_policy = policy
    async with _client(create_app(engine, api_keys={"ka": a, "kb": b})) as c:
        ra = await c.post("/v1/ask", json={"question": "employees", "session_id": "shared",
                                           "disable_tier0_cache": True}, headers={"Authorization": "Bearer ka"})
        assert SECRET in ra.text  # control: a may read it
        who["x"] = "b"
        rb = await c.post("/v1/ask", json={"question": "regions", "session_id": "shared",
                                           "disable_tier0_cache": True}, headers={"Authorization": "Bearer kb"})
    assert seen_b  # control: b's prompt was captured
    assert not any(SECRET in s or "secret_salaries" in s for s in seen_b) and SECRET not in rb.text


def test_k_principal_key_edge_cases() -> None:
    # Non-ASCII stays unescaped (ADK sessions: varchar(128)); empty tenant round-trips (M15);
    # non-list JSON is legacy text, never a (tenant, user) pair.
    hindi = AuthPrincipal(user_id="राजेश.कुमार.शर्मा@उदाहरण.भारत", tenant_id="जन-आदेश", allowed_catalogs=("*",))
    assert len(hindi.key) <= 64 and split_principal_key(hindi.key) == ("जन-आदेश", hindi.user_id)
    assert split_principal_key(AuthPrincipal(user_id="ana", tenant_id="", allowed_catalogs=("*",)).key) == ("", "ana")
    assert split_principal_key("42") == (None, "42")
    assert split_principal_key('"ab"') == (None, '"ab"')  # not the pair ("a", "b")
    assert split_principal_key('["a", 1]') is None and split_principal_key('["a"]') is None
    # N1: the ADK memory key gives the right user for an empty tenant too.
    empty = _key_principal(AuthPrincipal(user_id="ana", tenant_id="", allowed_catalogs=("*",)).key)
    assert (empty.user_id, empty.tenant_id) == ("ana", "")  # M-N2: not default_enterprise
    assert _key_principal("ana").tenant_id == AuthPrincipal(user_id="x", allowed_catalogs=("*",)).tenant_id  # legacy bare id


# ---- Round 15 S-T1/T2: a table read through a table function (DuckDB query_table('t'), Snowflake
# TABLE('t')) was invisible to `physical_tables`, so mined metrics and benchmark candidates showed
# a narrow caller SQL over an ungranted table. Now `physical_tables` raises: every caller fails closed.
_T_DDL = ("CREATE TABLE docs (doc VARCHAR, latest_reviewer VARCHAR, is_deleted BOOLEAN, amount DOUBLE); "
          f"INSERT INTO docs VALUES ('d', '{SECRET}', FALSE, 5.0); "
          "CREATE TABLE hr_secret_tbl (doc VARCHAR, ceo_bonus_salary DOUBLE); "
          "INSERT INTO hr_secret_tbl VALUES ('d', 9.0);")


def _t_narrow(onto, steward: bool = False) -> AuthPrincipal:
    roles = ("analyst", "data_steward") if steward else ("analyst",)
    return AuthPrincipal(user_id="n", tenant_id="t", roles=roles, allowed_catalogs=(_docs(onto).asset_fqn,))


async def test_t1_t2_table_function_reads_fail_closed() -> None:
    metric = ("SELECT SUM(amount) / (SELECT MAX(ceo_bonus_salary) FROM query_table('hr_secret_tbl')) "
              "AS bonus_ratio FROM docs")
    cand = ("SELECT COUNT(*) AS n FROM docs WHERE doc IN "
            "(SELECT doc FROM query_table('hr_secret_tbl') WHERE ceo_bonus_salary > 5)")
    engine, onto = await _mined([metric] * 3 + [cand] * 3 + ["SELECT SUM(amount) AS gross FROM docs"], _T_DDL, True)
    ops = NL2SQLOperations(engine)
    narrow = _t_narrow(onto, steward=True)
    shown = repr(ops.list_glossary(narrow)) + onto.retrieve_subgraph("bonus ratio", narrow).format_prompt_context()
    shown += repr(await ops.list_benchmark_candidates(narrow))
    assert "hr_secret_tbl" not in shown and "gross" in shown  # control: the plain metric is shown
    with pytest.raises(PermissionError):
        ast_linter.physical_tables(parse_sql("SELECT * FROM TABLE('hr_secret_tbl')", "snowflake"), "snowflake")
    lint = DeterministicSqlAstLinter(onto).lint("SELECT * FROM TABLE('hr_secret_tbl')", FULL_S, dialect="snowflake")
    assert [i.code for i in lint] == ["WRITE_OPERATION_BLOCKED"] and "Table function" in lint[0].message


# ---- Round 15 S-T3/T3b: benchmark expected_sql was stored and listed raw, so a comment carried a
# value or an ungranted table name to every tenant user through GET /v1/benchmarks.
async def test_t3_benchmark_comments_never_reach_restricted_callers() -> None:
    engine, onto = await _mined(["SELECT doc FROM docs"], _T_DDL)
    fqn = _docs(onto).asset_fqn
    engine.tenant_benchmarks.setdefault("t", {})["b_legacy"] = {  # stored before comments were dropped
        "benchmark_id": "b_legacy", "question": "q", "expected_sql":
        f"SELECT COUNT(*) AS n FROM {fqn} /* latest_reviewer = '{SECRET}' OR doc IN (SELECT doc FROM hr_secret_tbl) */"}
    async with _client(create_app(engine, api_keys={"ks": FULL_S, "kf": FILTERED_S})) as c:
        r = await c.post("/v1/benchmarks", headers={"Authorization": "Bearer ks"}, json={
            "question": "q2", "expected_sql":
            f"SELECT COUNT(*) AS n FROM {fqn} WHERE is_deleted = FALSE -- AND latest_reviewer = '{SECRET}'\n"})
        assert r.status_code == 200 and SECRET not in r.text, r.text
        lst = (await c.get("/v1/benchmarks", headers={"Authorization": "Bearer kf"})).text
    assert SECRET not in lst and "q2" in lst  # control: the comment-free benchmark is listed
    ops = NL2SQLOperations(engine)
    assert [b["benchmark_id"] for b in ops.list_benchmarks(_t_narrow(onto))] == [r.json()["benchmark_id"]]
    assert "b_legacy" in {b["benchmark_id"] for b in ops.list_benchmarks(FULL_S)}  # full callers unchanged


# ---- Round 15 test review: kill tests for surviving mutants A3, C1, E3.
def test_a3_canonical_form_keeps_its_dialect_so_quoted_columns_reach_row_filtered() -> None:
    f = canonical_sql("`Order Status` = 1 AND `is_deleted` = FALSE  -- note", "databricks")
    assert f == "`Order Status` = 1 AND `is_deleted` = FALSE"  # round 17: stored in its own dialect
    asset = PhysicalAssetNode(asset_fqn="docs", provider_id="db1", mandatory_filters=[f],
                              mandatory_filters_dialect="databricks")
    assert mandatory_filters_for(NO_ONTO, asset, FILTERED_S) == [f]
    assert mandatory_filters_for(NO_ONTO, asset.model_copy(update={"mandatory_filters_dialect": None}), FILTERED_S) == []
    met = CanonicalMetric(metric_id="m", display_name="m", canonical_sql_expr="SUM(`Order Status`)",
                          source_assets=["docs"], required_filters=[f], sql_dialect="databricks")
    assert metric_shown_to(NO_ONTO, met, FILTERED_S) and not metric_shown_to(NO_ONTO, met.model_copy(update={"sql_dialect": None}), FILTERED_S)


async def test_c1_imported_metric_filter_is_read_in_the_deployment_dialect() -> None:
    _, onto = await _mined(["SELECT doc FROM docs"], "CREATE TABLE docs (r VARCHAR, amount DOUBLE)")
    mf = f"""
semantic_models:
  - name: docs
    model: ref('{_docs(onto).asset_fqn}')
    measures:
      - name: amt
        agg: sum
        expr: amount
metrics:
  - name: jane_amt
    type: simple
    type_params:
      measure: amt
    filter: r = "open_jane"
"""
    si.import_metricflow(onto, mf, status="verified", can_access=None, dialect="databricks")
    m = onto.get_metric("jane_amt")
    assert m is not None and m.required_filters == ["r = 'open_jane'"] and m.sql_dialect == "databricks"
    assert not metric_shown_to(onto, m, FILTERED_S) and metric_shown_to(onto, m, FULL_S)


def test_e3_undeterminable_tables_fail_closed(monkeypatch) -> None:
    def boom(_ast):
        raise RuntimeError("no scopes")

    monkeypatch.setattr(ast_linter, "traverse_scope", boom)
    narrow = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("docs",))
    assert not shown_to(NO_ONTO, "is_test IN (SELECT FALSE FROM hr_secret_tbl)", narrow)


# ---- Round 15 non-blocking: B3 TokenError -> 400; C3 OSI metric SQL dialect; N1 OSI skip-and-report;
# N2 stored SQL must read back in default; N3 only `$`-edged identifiers are dollar quotes.
async def test_r15_canonical_sql_edges() -> None:
    from sqlglot.errors import UnsupportedError

    from adk_nl2sql.adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter
    from adk_nl2sql.operations import OperationError

    engine, onto = await _mined(["SELECT doc FROM docs"], "CREATE TABLE docs (r VARCHAR, amount DOUBLE)")
    with pytest.raises(OperationError) as bad:  # unterminated string: TokenError
        await NL2SQLOperations(engine).upsert_metric(FULL_S, "x", "X", "SUM(CASE WHEN r = 'abc", ["docs"])
    assert bad.value.status == 400
    res = OsiSemanticInterchangeAdapter(onto).import_dict({"metrics": [
        {"metric_id": "bad", "sql_expr": "SUM(amount", "source_assets": ["docs"]},
        {"metric_id": "ok", "sql_expr": 'SUM(CASE WHEN r = "x" THEN amount END)', "source_assets": ["docs"]}]},
        dialect="databricks")
    assert res["metrics_imported"] == 1 and res["skipped"][0].startswith("metric 'bad'")
    assert onto.get_metric("ok").canonical_sql_expr == "SUM(CASE WHEN r = 'x' THEN amount END)"
    assert onto.get_metric("ok").sql_dialect == "databricks"
    assert canonical_sql("tags @> ARRAY['x']", "postgres") == "tags @> ARRAY['x']"  # own dialect (r16)
    with pytest.raises(UnsupportedError):  # round 16 N1: no silent rewrite to CAST(d AS TEXT)
        canonical_sql("TO_CHAR(d, 'YYYY') = '2026'", None)
    assert shown_to(NO_ONTO, "SUM(amt$usd)", FILTERED_S) and not shown_to(NO_ONTO, "r = $$x$$", FILTERED_S)


# ---- Round 16 S-L1..L4: a table function under LATERAL is an exp.Lateral, not a Table, so
# physical_tables and the linter's table-function rule missed it. Through the executed-SQL gate a
# narrow caller got an ungranted table's rows (json_execute_serialized_sql) and columns
# (duckdb_columns); as history it reached candidates and the glossary (query_table).
_L_DDL = ("CREATE TABLE docs (doc VARCHAR, is_deleted BOOLEAN, amount DOUBLE); INSERT INTO docs VALUES ('d', FALSE, 5.0); "
          "CREATE TABLE hr_secret_tbl (doc VARCHAR, ceo_bonus_salary DOUBLE); "
          "INSERT INTO hr_secret_tbl VALUES ('jane', 987654.0);")


async def test_l1_l4_lateral_table_functions_fail_closed() -> None:
    from adk_nl2sql.operations import OperationError

    cand = "SELECT COUNT(*) AS n FROM docs, LATERAL query_table('hr_secret_tbl') h WHERE h.ceo_bonus_salary > 5"
    metric = ("SELECT SUM(amount) / (SELECT MAX(h.ceo_bonus_salary) FROM docs d2, "
              "LATERAL query_table('hr_secret_tbl') h) AS bonus_ratio FROM docs")
    engine, onto = await _mined([cand] * 3 + [metric] * 3, _L_DDL, True)
    ops, docs = NL2SQLOperations(engine), _docs(onto).asset_fqn
    narrow = _t_narrow(onto, steward=True)
    for sql in (f"SELECT h.* FROM {docs}, LATERAL json_execute_serialized_sql("  # L1 rows
                "json_serialize_sql('SELECT doc, ceo_bonus_salary FROM hr_secret_tbl')) h",
                f"SELECT table_name, column_name FROM {docs}, LATERAL duckdb_columns()",  # L2 columns
                f"SELECT * FROM {docs} JOIN LATERAL duckdb_tables() t ON true"):
        with pytest.raises(OperationError, match="not allowed"):
            await ops._run_checked_sql(narrow, sql)
    shown = repr(await ops.list_benchmark_candidates(narrow)) + repr(ops.list_glossary(narrow))  # L3, L4
    assert "hr_secret_tbl" not in shown + onto.retrieve_subgraph("bonus ratio", narrow).format_prompt_context()
    assert await ops._run_checked_sql(narrow, f"SELECT COUNT(*) AS n FROM {docs}, LATERAL (SELECT 1 AS x) s")


@pytest.mark.parametrize(("dialect", "sql", "tables"), [
    ("duckdb", "SELECT * FROM docs, LATERAL duckdb_views()", None),
    # Table-free row functions (closed list), only with no query or table in their arguments.
    ("postgres", "SELECT * FROM docs, LATERAL generate_series(1, 3) g", ["docs"]),
    ("postgres", "SELECT * FROM docs, LATERAL jsonb_array_elements(docs.j) e", ["docs"]),
    ("postgres", "SELECT * FROM regexp_split_to_table('a,b', ',') x", []),
    ("databricks", "SELECT * FROM docs LATERAL VIEW json_tuple(j, 'a') t AS x", ["docs"]),
    ("databricks", "SELECT * FROM docs LATERAL VIEW stack(2, 1, 2) t AS x", ["docs"]),
    ("tsql", "SELECT * FROM docs CROSS APPLY openjson(docs.j) j", ["docs"]),
    ("tsql", "SELECT * FROM docs CROSS APPLY string_split(docs.s, ',') j", ["docs"]),
    ("snowflake", "SELECT * FROM docs, TABLE(STRTOK_SPLIT_TO_TABLE(docs.s, ',')) t", ["docs"]),
    ("sqlite", "SELECT * FROM docs, json_each(docs.j) x", ["docs"]),
    ("postgres", "SELECT * FROM docs, LATERAL jsonb_each((SELECT j FROM hr)) e", None),
    ("postgres", "SELECT * FROM s.json_each(docs.j) e", None),
    ("postgres", "SELECT * FROM docs, LATERAL jsonb_object_keys(docs.j) k", None),
    ("snowflake", "SELECT * FROM TABLE(STRTOK_SPLIT_TO_TABLE((SELECT s FROM hr), ','))", None),
    # Row-function names are tied to the dialect that has the built-in; elsewhere they are UDFs.
    ("snowflake", "SELECT * FROM docs, json_each(docs.j) x", None),
    ("duckdb", "SELECT * FROM docs, jsonb_each(docs.j) e", None),
    ("duckdb", "SELECT * FROM docs, json_each(docs.j) x", ["docs"]),
    ("duckdb", "SELECT * FROM docs CROSS JOIN LATERAL (SELECT * FROM hr) x", ["docs", "hr"]),
    ("duckdb", "SELECT * FROM docs, LATERAL unnest(docs.a) u", ["docs"]),
    ("duckdb", "SELECT * FROM (VALUES (1)) v(x)", []),
    ("snowflake", "SELECT * FROM docs, LATERAL FLATTEN(input => docs.arr) f", ["docs"]),
    ("databricks", "SELECT * FROM docs LATERAL VIEW posexplode(arr) t AS p, x", ["docs"]),
    # round 16 N3: Snowflake TABLE(<generator>) reads no table; TABLE('t'), $v, RESULT_SCAN still refused
    ("snowflake", "SELECT * FROM TABLE(GENERATOR(ROWCOUNT => 10))", []),
    ("snowflake", "SELECT * FROM docs, TABLE(FLATTEN(input => docs.arr)) f", ["docs"]),
    ("snowflake", "SELECT * FROM docs, TABLE(SPLIT_TO_TABLE(docs.s, ',')) t", ["docs"]),
    ("snowflake", "SELECT * FROM docs, LATERAL SPLIT_TO_TABLE(docs.s, ',') t", ["docs"]),
    ("snowflake", "SELECT * FROM TABLE(FLATTEN(input => (SELECT arr FROM hr)))", ["hr"]),
    ("snowflake", "SELECT * FROM TABLE('hr_secret_tbl')", None),
    ("snowflake", "SELECT * FROM TABLE($v)", None),
    ("snowflake", "SELECT * FROM TABLE(RESULT_SCAN(LAST_QUERY_ID()))", None),
])
def test_l_table_source_allow_list(dialect: str, sql: str, tables: list[str] | None) -> None:
    tree = parse_sql(sql, dialect)
    if tables is None:
        with pytest.raises(ast_linter.UnnamedTableError):
            ast_linter.physical_tables(tree, dialect)
    else:
        assert [n for n, _ in ast_linter.physical_tables(tree, dialect)] == tables


def test_l_unknown_from_source_fails_closed() -> None:
    tree = parse_sql("SELECT * FROM docs", "duckdb")
    tree.find(sqlglot.exp.From).set("this", sqlglot.exp.Anonymous(this="duckdb_tables"))  # no parser emits it
    with pytest.raises(ast_linter.UnnamedTableError):
        ast_linter.physical_tables(tree, "duckdb")


# Denied by name: WRITE_OPERATION_BLOCKED; not vetted: FUNCTION_NOT_ALLOWED (an admin can allow it).
REFUSED = (["WRITE_OPERATION_BLOCKED"], ["FUNCTION_NOT_ALLOWED"])


@pytest.mark.parametrize("sql", [
    "SELECT query_to_xml('SELECT * FROM hr_secret_tbl', true, false, '') FROM docs",
    "SELECT pg_get_viewdef('v') FROM docs", "SELECT get_ddl('table', 'hr_secret_tbl') FROM docs",
    "SELECT COUNT(*) FROM docs WHERE EXISTS (SELECT 1 FROM docs WHERE pragma_version() IS NULL)",
    "SELECT json_execute_serialized_sql(json_serialize_sql('SELECT 1')) FROM docs",
])
def test_l_sql_executing_and_catalog_functions_blocked_anywhere(sql: str) -> None:
    lint = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(sql, FULL_S, dialect="duckdb")
    assert [i.code for i in lint] in REFUSED and "Function" in lint[0].message


# Scalar functions are an allow-list: sqlglot-typed functions, vetted untyped names (per dialect),
# and deployment UDFs. Untyped SQL-executing / catalog functions are refused by the linter and by
# physical_tables (so the miner, candidates and learnings refuse them too).
@pytest.mark.parametrize(("dialect", "sql"), [
    ("duckdb", "SELECT json_serialize_plan('SELECT * FROM hr_secret_tbl') FROM docs"),
    ("duckdb", "SELECT list_transform(['x'], q -> json_serialize_plan(q)) FROM docs"),
    ("postgres", "SELECT (ts_stat('SELECT to_tsvector(doc) FROM hr_secret_tbl')).word FROM docs"),
    ("postgres", "SELECT ts_rewrite('x'::tsquery, 'SELECT a, b FROM hr_secret_tbl') FROM docs"),
    ("postgres", "SELECT obj_description('hr'::regclass) FROM docs"),
    ("postgres", "SELECT to_regclass('hr') FROM docs"),
    ("postgres", "SELECT has_table_privilege('hr', 'select') FROM docs"),
    ("postgres", "SELECT setval('s', 1) FROM docs"),
    ("databricks", "SELECT reflect('java.lang.System', 'getenv', 'X') FROM docs"),
    ("snowflake", "SELECT GET_PRESIGNED_URL(@st, 'f') FROM docs"),
    ("duckdb", "SELECT to_timestamp_ntz(1) FROM docs"),  # vetted for Snowflake only
    ("snowflake", "SELECT TO_FILE('@st/f') FROM docs"),  # typed, denied by name
    # Snowflake SYSTEM$ scalars: a denied table's partition stats, or its plan.
    ("snowflake", "SELECT SYSTEM$CLUSTERING_INFORMATION('hr_secret_tbl') AS x FROM docs"),
    ("snowflake", "SELECT SYSTEM$EXPLAIN_PLAN_JSON('SELECT * FROM hr_secret_tbl') AS x FROM docs"),
])
def test_untyped_function_refused_unless_vetted(dialect: str, sql: str) -> None:
    lint = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(sql, FULL_S, dialect=dialect)
    assert [i.code for i in lint] in REFUSED and "not allowed" in lint[0].message
    with pytest.raises(ast_linter.UnnamedTableError):
        ast_linter.physical_tables(sqlglot.parse_one(sql, read=dialect), dialect)


@pytest.mark.parametrize(("dialect", "sql"), [
    ("duckdb", "SELECT julianday(d), date_part('year', d), SUM(a) FROM docs GROUP BY 1, 2"),
    ("postgres", "SELECT pg_typeof(a), row_to_json(d), to_tsvector(doc) FROM docs d"),
    ("duckdb", "SELECT gcd(a, 2), strip_accents(doc) FROM docs"),
    ("databricks", "SELECT crc32(doc), schema_of_json(j) FROM docs"),
    ("snowflake", "SELECT TO_TIMESTAMP_NTZ(d), ST_AREA(g) FROM docs"),
    ("bigquery", "SELECT FORMAT_TIMESTAMP('%Y', d) FROM docs"),
    ("postgres", "SELECT timezone('UTC', d), jsonb_object_keys(j), json_build_array(a), gcd(a, 2) FROM docs"),
    ("duckdb", "SELECT json_valid(j), json_array_length(j), list_unique(l), datepart('year', d) FROM docs"),
    ("databricks", "SELECT try_to_timestamp(s), zeroifnull(a), bround(a, 2), xxhash64(s) FROM docs"),
    ("tsql", "SELECT ISNUMERIC(s), DATALENGTH(s), ISJSON(j), SYSUTCDATETIME() FROM docs"),
    ("databricks", "SELECT timestamp_seconds(a), try_sum(a) FROM docs"),
    ("postgres", "SELECT ST_GeomFromText(s), jsonb_path_exists(j, '$.a') FROM docs"),
    ("snowflake", "SELECT OBJECT_DELETE(j, 'k') FROM docs"),
    ("bigquery", "SELECT IEEE_DIVIDE(a, 2) FROM docs"),
])
def test_vetted_untyped_functions_pass(dialect: str, sql: str) -> None:
    assert DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(sql, FULL_S, dialect=dialect) == []


def test_deployment_udf_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    lint = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint
    assert lint("SELECT fiscal_q(d) FROM docs", FULL_S, dialect="duckdb")
    monkeypatch.setenv(ast_linter.ALLOWED_FUNCTIONS_ENV, " Fiscal_Q , query_table, ts_stat, json_serialize_plan,"
                       " ts_rewrite, query_to_xml, system$explain_plan_json")
    assert lint("SELECT fiscal_q(d) FROM docs", FULL_S, dialect="duckdb") == []
    # An explicit deny wins over the deployment list.
    for dialect, sql in [("duckdb", "SELECT query_table('hr') FROM docs"),
                         ("postgres", "SELECT ts_stat('SELECT 1') FROM docs"),
                         ("postgres", "SELECT ts_rewrite('x'::tsquery, 'SELECT 1') FROM docs"),
                         ("duckdb", "SELECT json_serialize_plan('SELECT 1') FROM docs"),
                         ("postgres", "SELECT query_to_xml('SELECT 1', true, false, '') FROM docs"),
                         ("snowflake", "SELECT SYSTEM$EXPLAIN_PLAN_JSON('SELECT 1') FROM docs")]:
        assert lint(sql, FULL_S, dialect=dialect)[0].code == "WRITE_OPERATION_BLOCKED", sql
        with pytest.raises(ast_linter.UnnamedTableError, match="^WRITE_OPERATION_BLOCKED"):
            ast_linter.physical_tables(sqlglot.parse_one(sql, read=dialect), dialect)


# An unvetted function gets its own code and a hint the agent (and an admin) can act on.
def test_unvetted_function_refusal_is_actionable() -> None:
    [issue] = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint("SELECT fiscal_q(d) FROM docs", FULL_S,
                                                                        dialect="duckdb")
    assert issue.code == "FUNCTION_NOT_ALLOWED" and issue.severity == "error" and "fiscal_q" in issue.repair_hint
    assert "duckdb" in issue.message and ast_linter.ALLOWED_FUNCTIONS_ENV in issue.repair_hint
    with pytest.raises(ast_linter.UnnamedTableError, match="FUNCTION_NOT_ALLOWED"):
        ast_linter.physical_tables(sqlglot.parse_one("SELECT fiscal_q(d) FROM docs"), "duckdb")
    [issue] = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint("SELECT fiscal_q(d) FROM docs", FULL_S,
                                                                        dialect=None)
    assert issue.message.endswith("for any dialect.")


# Postgres defines a row type for every table: a cast to it names the table's columns and types
# (`(NULL::hidden).*`) without reading it, and Postgres resolves any type name it lacks through
# search_path. So on postgres (and None) only built-in type names pass, judged as sqlglot writes
# the type in Postgres (what the engine runs), and `reg*` OID aliases (an existence oracle) are
# refused; by the linter and by physical_tables.
_TABLE_TYPE_CASTS = [
    "SELECT (NULL::hr_secret_tbl).* FROM docs",
    "SELECT pg_typeof((NULL::hr_secret_tbl).ceo_bonus_salary) FROM docs",
    "SELECT CAST(NULL AS r17sec.hr_secret_tbl) FROM docs",
    "SELECT NULL::hr_secret_tbl[] FROM docs",
    "SELECT to_jsonb(NULL::hr_secret_tbl) FROM docs",
    "SELECT 'hr_secret_tbl'::regclass FROM docs",
    "SELECT 'hr_secret_tbl'::regtype FROM docs",
    # Names sqlglot types but Postgres lacks (a same-named table resolves; review 20 T2 / T2b).
    "SELECT pg_typeof((CAST(NULL AS geography)).ceo_bonus_salary)::text AS t FROM docs",
    'SELECT (NULL::"geography").* FROM docs',
    "SELECT NULL::geography[] FROM docs",
    "SELECT NULL::Text2 FROM docs",
    "SELECT (NULL::citext).* FROM docs",  # an extension type, unless the deployment lists it
    "SELECT JSON_OBJECT('a': 1 RETURNING hr_secret_tbl) FROM docs",  # review 21 N1
    *(f"SELECT (NULL::{name}).* FROM docs" for name in (
        # Of the 64 names that resolved to a same-named table on Postgres 16 (r20sec/types_probe.out),
        # those sqlglot writes in Postgres as a non-built-in (the rest: `_BUILTIN_RENDERED`).
        # `longblob` is written BLOB (refused here); were it run, it would settle to BYTEA.
        "bigdecimal", "bignum", "bignumeric", "bigserial", "decfloat", "decimal128", "decimal256",
        "decimal32", "decimal64", "enum", "geography", "geometry", "hstore", "hugeint", "int128", "int256",
        "list", "longblob", "map", "mediumblob", "mediumint", "object", "range", "ref", "serial", "smallserial", "struct", "time_ns",
        "timestamp_ltz", "timestampltz", "tinyblob", "uhugeint", "uint", "uint128", "uint256", "variant", "vector")),
]
# The other 27 of the 64, and quoted spellings: sqlglot writes them in Postgres as a built-in, and
# the engine runs that text (`engine_text`), so no table can answer. `"CHAR"` runs as unquoted CHAR (bpchar): see
# test_engine_text.py for the real-Postgres run with tables named "CHAR", blob and string.
_BUILTIN_RENDERED = [
    "binary", "blob", "byte", "clob", "datetime", "double", "fixed", "int1", "int16", "int32", "int64",
    "long", "longtext", "longvarchar", "mediumtext", "number", "nvarchar",
    "nvarchar2", "short", "str", "string", "timestamp_ntz", "timestampntz", "tinyint",
    "tinytext", "varbinary", "varchar2", '"Text"', '"CHAR"', '"Char"',
]


@pytest.mark.parametrize("dialect", ["postgres", None])
@pytest.mark.parametrize("sql", _TABLE_TYPE_CASTS)
def test_cast_to_a_table_row_type_is_refused(sql: str, dialect: str | None) -> None:
    [issue] = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(sql, FULL_S, dialect=dialect)
    assert issue.code == "TYPE_NOT_ALLOWED" and issue.severity == "error"
    assert issue.message.startswith("Cast to type")
    assert ast_linter.ALLOWED_TYPES_ENV in issue.repair_hint
    with pytest.raises(ast_linter.UnnamedTableError, match="TYPE_NOT_ALLOWED"):
        ast_linter.physical_tables(sqlglot.parse_one(sql, read=dialect), dialect)


@pytest.mark.parametrize("dialect", ["postgres", None])
@pytest.mark.parametrize("name", _BUILTIN_RENDERED)
def test_a_name_written_as_a_builtin_runs_as_that_builtin(name: str, dialect: str | None) -> None:
    sql = f"SELECT (NULL::{name}).* FROM docs"
    assert DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(sql, FULL_S, dialect=dialect) == []
    run = ast_linter.engine_text(sql, "postgres", read=dialect)  # the text the engine runs
    [target] = re.findall(r"CAST\(NULL AS ([^)]*)\)", run)
    assert target.lower() in ast_linter._POSTGRES_TYPES, run
    ast_linter.physical_tables(sqlglot.parse_one(run, read="postgres"), "postgres")


@pytest.mark.parametrize("sql", [
    "SELECT a::text, a::numeric(10, 2), 'a b'::tsvector, d::timestamptz, 1::oid FROM docs",
    "SELECT CAST(a AS double precision), a::int[], a::varchar(3)[], a::interval day to second FROM docs",
    "SELECT a::timestamp(3) with time zone, a::time without time zone, CAST(a AS character varying(3)) FROM docs",
    "SELECT a::cidr, a::macaddr, a::macaddr8, a::varbit, a::box, a::pg_lsn, a::jsonpath FROM docs",
    "SELECT a::int4range, a::tstzmultirange, a::money, a::inet, a::bit(3), a::float(24), a::INTEGER FROM docs",
    "SELECT DATE '2024-01-01', INTERVAL '1' DAY, s::TSQUERY, s::tsquery FROM docs",
    'SELECT s::"char" FROM docs',
])
def test_cast_to_builtin_types_passes(sql: str) -> None:
    assert DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(sql, FULL_S, dialect="postgres") == []
    ast_linter.physical_tables(sqlglot.parse_one(sql, read="postgres"), "postgres")


# An installed extension type passes once the deployment lists it; other dialects keep their own
# rule (only types sqlglot cannot type are checked) and allow their built-ins.
def test_deployment_types_and_other_dialect_builtins(monkeypatch: pytest.MonkeyPatch) -> None:
    lint = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint
    sql = "SELECT CAST(s AS CITEXT), g::geography(point, 4326) FROM docs"
    assert [i.code for i in lint(sql, FULL_S, dialect="postgres")] == ["TYPE_NOT_ALLOWED"]
    monkeypatch.setenv(ast_linter.ALLOWED_TYPES_ENV, " CITEXT , geography")
    assert lint(sql, FULL_S, dialect="postgres") == []
    for dialect, ok in [("duckdb", "SELECT CAST(a AS STRING), a::varint FROM docs"),
                        ("tsql", "SELECT CAST(a AS HIERARCHYID) FROM docs"),
                        ("snowflake", "SELECT a::variant, a::geography FROM docs")]:
        assert lint(ok, FULL_S, dialect=dialect) == [], ok
    assert lint("SELECT a::mood FROM docs", FULL_S, dialect="duckdb")[0].code == "TYPE_NOT_ALLOWED"


# Dialect None (legacy untagged learnings, sqlglot default form) accepts every dialect's vetted
# names; otherwise shown_to silently hides those learnings.
@pytest.mark.parametrize("sql", ["SELECT TO_TIMESTAMP_NTZ(d) FROM docs", "SELECT row_to_json(d) FROM docs AS d",
                                 "SELECT crc32(doc) FROM docs"])
def test_dialect_none_accepts_every_dialects_vetted_names(sql: str) -> None:
    assert [n for n, _ in ast_linter.physical_tables(sqlglot.parse_one(sql), None)] == ["docs"]


# Stored SQL writes untyped names upper-case; the row-function list must still match it.
def test_row_function_passes_in_its_stored_upper_case_form() -> None:
    stored = sqlglot.parse_one("SELECT e.key FROM docs, jsonb_each(docs.j) AS e", read="postgres").sql("postgres")
    assert "JSONB_EACH" in stored
    tree = sqlglot.parse_one(stored, read="postgres")
    assert [n for n, _ in ast_linter.physical_tables(tree, "postgres")] == ["docs"]


def test_rows_from_is_a_clean_refusal() -> None:
    lint = DeterministicSqlAstLinter(EnterpriseOntologyGraph()).lint(
        "SELECT * FROM docs, ROWS FROM (generate_series(1, 2))", FULL_S, dialect="postgres")
    assert [i.code for i in lint] == ["WRITE_OPERATION_BLOCKED"]


def test_render_sql_falls_back_when_output_does_not_read_back() -> None:
    stored = "tags @> ARRAY['x']"
    for target in ("snowflake", "databricks", None):
        assert ast_linter.render_sql(stored, "postgres", target) == stored
    assert ast_linter.render_sql(stored, "postgres", "databricks", label=True) == stored + " /* postgres SQL */"
    assert ast_linter.render_sql("a = 1", "postgres", "databricks", label=True) == "a = 1"  # rendered: no label


# ---- Round 16 M-N1: add_benchmark parsed with parse_sql (no backtick fallback), so backtick DuckDB
# SQL was stored raw with its comment, then hidden from every list and undeletable (404).
async def test_m_n1_backtick_benchmark_is_stored_listed_and_deletable() -> None:
    from adk_nl2sql.operations import OperationError

    engine, onto = await _mined(["SELECT doc FROM docs"], _T_DDL)
    ops, fqn = NL2SQLOperations(engine), _docs(onto).asset_fqn
    tbl = ".".join(f"`{p}`" for p in fqn.split("."))
    item = await ops.add_benchmark(FULL_S, "q", f"SELECT COUNT(`amount`) AS n FROM {tbl} /* {SECRET} */")
    assert SECRET not in item["expected_sql"]
    assert [b["benchmark_id"] for b in ops.list_benchmarks(_t_narrow(onto))] == [item["benchmark_id"]]
    assert await ops.delete_benchmark(FULL_S, item["benchmark_id"]) == {"deleted": item["benchmark_id"]}
    for bad_sql in ("SELECT (", "SELECT 1; SELECT 2"):  # unparseable, multi-statement
        with pytest.raises(OperationError) as bad:
            await ops.add_benchmark(FULL_S, "q", bad_sql)
        assert bad.value.status == 400


# W8: a mined filter is canonicalised in the history dialect. In default, DuckDB `//` becomes
# `CAST(x / 100 AS BIGINT)`, which DuckDB rounds (299 -> 3, not 2): a silently different filter.
async def test_mined_filter_keeps_its_dialect_form() -> None:
    _, onto = await _mined(["SELECT doc FROM docs WHERE status_code // 100 = 2"] * 3,
                           "CREATE TABLE docs (doc VARCHAR, status_code INTEGER)")
    docs = _docs(onto)
    assert (docs.mandatory_filters, docs.mandatory_filters_dialect) == (["status_code // 100 = 2"], "duckdb")


# W7: one tag per asset. A filter mined in another dialect is not added and does not re-tag the
# asset's filters (re-tagged, a default `"is_deleted" = FALSE` reads as a string in Spark).
async def test_miner_does_not_retag_other_dialect_filters() -> None:
    from adk_nl2sql.models import HistoricalQueryEvent

    engine, onto = await _mined(["SELECT doc FROM docs"], "CREATE TABLE docs (doc VARCHAR, is_deleted BOOLEAN)")
    docs = _docs(onto)
    docs.mandatory_filters, docs.mandatory_filters_dialect = ["\"is_deleted\" = FALSE"], "snowflake"
    duck = engine.registry.get(None)
    ev = HistoricalQueryEvent(query_id="q", provider_id=duck.provider_id,
                              sql="SELECT doc FROM docs WHERE is_deleted = TRUE")
    AutoOntologyInducer(engine.registry)._mine_query_history_asts(
        onto, {}, [(duck, ev)] * 3)
    assert (docs.mandatory_filters, docs.mandatory_filters_dialect) == (["\"is_deleted\" = FALSE"], "snowflake")


# ---- Round 16 M-2: learning exemplars reached the prompt in sqlglot default form, where `"Net
# Amount"` is a Spark string; they are now written in the agent's target dialect (as C-B1).
async def test_m2_learning_exemplar_is_rendered_in_the_target_dialect() -> None:
    engine, _ = await _mined(["SELECT doc FROM docs"], _T_DDL)
    ana = AuthPrincipal(user_id="ana", tenant_id="t", allowed_catalogs=("*",))
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.TENANT_SHARED, tenant_id="t", author_user_id="ana",
                          title="net amount total", trigger_skeleton="net amount total", rule_instruction="r",
                          referenced_columns=["docs.Net Amount"],
                          canonical_sql_ast='SELECT SUM("Net Amount") FROM docs')
    engine.memory._artifacts[art.artifact_id] = art
    rules = [a.rule_instruction for a in engine.memory.retrieve_applicable_learnings(
        "net amount total", ana, subgraph_assets=["docs"], dialect="databricks")]
    assert rules and "SUM(`Net Amount`)" in rules[0], rules


# ---- Round 16 B1: mined filters and metrics are stored in, and tagged with, the history's dialect.
async def test_b1_mined_sql_is_tagged_with_the_history_dialect() -> None:
    _, onto = await _mined(["SELECT SUM(amount) AS gross FROM docs WHERE is_deleted = FALSE /* x */"] * 3,
                           _T_DDL, True)
    docs, gross = _docs(onto), onto.get_metric("gross")
    assert (docs.mandatory_filters, docs.mandatory_filters_dialect) == (["is_deleted = FALSE"], "duckdb")
    assert (gross.canonical_sql_expr, gross.sql_dialect) == ("SUM(amount)", "duckdb")
    # A construct the target cannot write is shown as stored (exactly what shown_to checked).
    assert ast_linter.render_sql("TO_CHAR(d, 'YYYY') = '2026'", "snowflake", "duckdb") == "TO_CHAR(d, 'YYYY') = '2026'"
    assert ast_linter.render_sql("SUM(a) / SUM(b)", "postgres", "postgres") == "SUM(a) / SUM(b)"
