"""A reference is a CTE only when it is unqualified and a CTE of its own scope declares it; a
self-reference counts only in the recursive term of a recursive UNION; identifier case and
implicit recursion follow the dialect's rules. A self-named CTE, a CTE in another subquery, a
recursive anchor or a dialect mismatch between the access check and the executing engine must
never hide a real read of a hidden table from the linter, learning / benchmark visibility, or
execution (`execute_federated_sql` re-checks in the engine's dialect). Every engine here is
DuckDB-backed (no Databricks CTE hoisting to hide the bug)."""

from __future__ import annotations

import duckdb
import httpx
import pytest
import sqlglot
from test_adk_pipeline_e2e import _build_enterprise_multi_cloud_engine
from test_api_and_assistant import _engine

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    ProviderRegistry,
    create_app,
)
from adk_nl2sql.learning.memory_service import shows_only_visible_tables
from adk_nl2sql.models import ArtifactKind, LearnedArtifact, ShareScope
from adk_nl2sql.ontology import ast_linter
from adk_nl2sql.ontology.ast_linter import physical_tables
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph
from adk_nl2sql.operations import STEWARD_ROLE, NL2SQLOperations, OperationError

# No known tables: stored SQL's tables are judged by name as written.
NO_ONTO = EnterpriseOntologyGraph()

RECUR_ANCHOR = ("WITH RECURSIVE sales AS (SELECT sale_id, amount FROM sales "
                "UNION ALL SELECT sale_id, amount FROM sales WHERE FALSE) "
                "SELECT string_agg(sale_id || ':' || amount, ',' ORDER BY sale_id) AS leaked FROM sales")

# name -> (sql, tables really read). Checked in every dialect the engines use.
SHAPES = {
    "recursive": ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) "
                  "SELECT * FROM r", []),
    "recursive base reads table": ("WITH RECURSIVE r(n) AS (SELECT id FROM s UNION ALL "
                                   "SELECT n + 1 FROM r) SELECT * FROM r", ["s"]),
    "self-named": ("WITH s AS (SELECT * FROM s) SELECT * FROM s", ["s"]),
    "union branch": ("WITH a AS (SELECT 1 x) SELECT x FROM a UNION ALL "
                     "(WITH s AS (SELECT 1 x) SELECT x FROM s) UNION ALL SELECT amount FROM s", ["s"]),
    "nested in IN": ("SELECT (SELECT SUM(amount) FROM sales) FROM regions WHERE id IN "
                     "(WITH sales AS (SELECT id FROM regions) SELECT id FROM sales)",
                     ["regions", "regions", "sales"]),
    "derived table": ("SELECT * FROM (WITH s AS (SELECT 1 x) SELECT * FROM s) d JOIN s ON TRUE", ["s"]),
    "lateral reads table": ("WITH c AS (SELECT 1 id) SELECT * FROM c, "
                            "LATERAL (SELECT * FROM s WHERE s.id = c.id) l", ["s"]),
    "lateral reads cte": ("WITH s AS (SELECT 1 id) SELECT * FROM p, "
                          "LATERAL (SELECT * FROM s WHERE s.id = p.id) l", ["p"]),
    "upper-case cte": ("WITH Sales AS (SELECT 1 x FROM p) SELECT * FROM SALES", ["p"]),
    "quoted cte": ('WITH "Sales" AS (SELECT 1 x FROM p) SELECT * FROM "Sales"', ["p"]),
    # Identifier case rules differ by engine (checked on DuckDB and Postgres): DuckDB and
    # Databricks fold every name; Postgres folds only unquoted names.
    "quoted, other case": ('WITH "SALES" AS (SELECT 1 x FROM p) SELECT * FROM "sales"',
                           {"duckdb": ["p"], "databricks": ["p"], "postgres": ["p", "sales"]}),
    "mixed quoting": ('WITH "sales" AS (SELECT 1 x FROM p) SELECT * FROM sales', ["p"]),
    "qualified never a cte": ("WITH sales AS (SELECT 1 x) SELECT * FROM main.sales", ["main.sales"]),
    "forward reference": ("WITH a AS (SELECT * FROM b), b AS (SELECT 1 x FROM p) SELECT * FROM a",
                          ["b", "p"]),
    "cte chain": ("WITH a AS (SELECT * FROM t), b AS (SELECT * FROM a) SELECT * FROM b", ["t"]),
    "inner cte out of scope": ("WITH o AS (WITH i AS (SELECT * FROM t) SELECT * FROM i) "
                               "SELECT * FROM o, i", ["i", "t"]),
    "outer cte in subqueries": ("WITH s AS (SELECT 1 x) SELECT (SELECT x FROM s) FROM p "
                                "WHERE EXISTS (SELECT 1 FROM s)", ["p"]),
    # Round 7: only the recursive (right) term of a RECURSIVE union body reads the CTE itself;
    # a self-name anywhere else in the body reads the real table (DuckDB executes it).
    "recursive anchor reads table": (RECUR_ANCHOR, ["sales"]),
    "recursive 3-branch anchor": ("WITH RECURSIVE sales AS (SELECT amount FROM sales UNION ALL "
                                  "SELECT 1 UNION ALL SELECT amount FROM sales WHERE FALSE) "
                                  "SELECT * FROM sales", ["sales"]),
    "recursive UNION anchor": ("WITH RECURSIVE sales AS (SELECT amount FROM sales UNION "
                               "SELECT amount FROM sales) SELECT * FROM sales", ["sales"]),
    "recursive scalar subquery in anchor": ("WITH RECURSIVE sales AS (SELECT (SELECT MAX(amount) "
                                            "FROM sales) AS amount UNION ALL SELECT amount FROM "
                                            "sales WHERE FALSE) SELECT * FROM sales", ["sales"]),
    "recursive second cte": ("WITH RECURSIVE x AS (SELECT 1 n UNION ALL SELECT n FROM x WHERE "
                             "FALSE), sales AS (SELECT amount FROM sales UNION ALL SELECT amount "
                             "FROM sales WHERE FALSE) SELECT * FROM sales", ["sales"]),
    "recursive in derived table": ("SELECT * FROM (WITH RECURSIVE sales AS (SELECT amount FROM "
                                   "sales UNION ALL SELECT amount FROM sales WHERE FALSE) "
                                   "SELECT * FROM sales) d", ["sales"]),
    "recursive with in anchor": ("WITH RECURSIVE sales AS ((WITH q AS (SELECT amount FROM sales) "
                                 "SELECT amount FROM q) UNION ALL SELECT amount FROM sales WHERE "
                                 "FALSE) SELECT * FROM sales", ["sales"]),
    "recursive non-union body": ("WITH RECURSIVE sales AS (SELECT amount FROM sales) "
                                 "SELECT * FROM sales", ["sales"]),
    "recursive term subqueries": ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM "
                                  "(SELECT * FROM r) d WHERE n < (SELECT MAX(n) FROM r) + 2 AND "
                                  "n IN (SELECT n FROM r)) SELECT * FROM r", []),
    "recursive term nested union": ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL (SELECT n + 1 FROM r "
                                    "WHERE n < 3 UNION ALL SELECT n FROM r WHERE FALSE)) "
                                    "SELECT * FROM r", []),
    "no RECURSIVE keyword": ("WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) "
                             "SELECT * FROM r", ["r"]),
}


@pytest.mark.parametrize("dialect", ["duckdb", "postgres", "databricks"])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_physical_tables_reports_real_reads(shape: str, dialect: str) -> None:
    sql, expected = SHAPES[shape]
    expected = expected[dialect] if isinstance(expected, dict) else expected
    got = sorted(name for name, _ in physical_tables(sqlglot.parse_one(sql, read=dialect), dialect))
    assert got == sorted(expected)


@pytest.mark.parametrize(("dialect", "sql", "expected"), [
    # No dialect is the strictest: mixed quoting never matches, RECURSIVE is required.
    (None, 'WITH "o" AS (SELECT 1 x FROM p) SELECT * FROM o', ["o", "p"]),
    (None, "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r", ["r"]),
    # Snowflake folds unquoted names to upper case; SQLite folds all.
    ("snowflake", 'WITH "o" AS (SELECT 1 x FROM p) SELECT * FROM o', ["o", "p"]),
    ("snowflake", 'WITH "O" AS (SELECT 1 x FROM p) SELECT * FROM o', ["p"]),
    ("sqlite", 'WITH "O" AS (SELECT 1 x FROM p) SELECT * FROM o', ["p"]),
    ("postgres", 'WITH "O" AS (SELECT 1 x FROM p) SELECT * FROM o', ["o", "p"]),
    # Snowflake and SQLite recurse without the keyword, but only in the recursive term.
    ("snowflake", "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r", []),
    ("sqlite", "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT * FROM r", []),
    ("snowflake", "WITH r AS (SELECT n FROM r UNION ALL SELECT n FROM r) SELECT * FROM r", ["r"]),
])
def test_dialect_case_and_recursion_rules(dialect, sql, expected) -> None:
    got = sorted(name for name, _ in physical_tables(sqlglot.parse_one(sql, read=dialect), dialect))
    assert got == expected


DUCK_RECURSIVE = [
    *(SHAPES[k][0] for k in SHAPES if k.startswith("recursive") and "sales" in SHAPES[k][0]),
    # DuckDB-only syntax: UNION BY NAME is not recursive, so both terms read the real table.
    "WITH RECURSIVE sales AS (SELECT 1.0 AS amount UNION ALL BY NAME SELECT amount FROM sales) "
    "SELECT * FROM sales",
    "WITH RECURSIVE sales AS (SELECT 1.0 AS amount UNION ALL SELECT amount + 1 FROM sales "
    "WHERE amount < 3) SELECT * FROM sales",
    "WITH RECURSIVE sales AS (SELECT 1.0 AS amount UNION ALL SELECT amount + 1 FROM (SELECT * "
    "FROM sales) d WHERE amount < (SELECT MAX(amount) FROM sales) + 2 AND amount < 3) "
    "SELECT * FROM sales",
]


@pytest.mark.parametrize("sql", DUCK_RECURSIVE)
def test_duckdb_reads_the_real_table_exactly_when_reported(sql: str) -> None:
    """Ground truth from DuckDB: the real `sales` holds only 43, the CTE never produces it."""
    con = duckdb.connect()
    con.execute("CREATE TABLE sales (sale_id INT, amount DOUBLE); INSERT INTO sales VALUES (1, 43.0)")
    reads_real = "43" in str(con.execute(sql).fetchall())
    reported = "sales" in {n for n, _ in physical_tables(sqlglot.parse_one(sql, read="duckdb"), "duckdb")}
    assert reported == reads_real


# --- multi-cloud fixture engine (DuckDB-backed), principal granted dim_customers only
NARROW_MC = AuthPrincipal(user_id="n", tenant_id="acme", roles=("analyst", STEWARD_ROLE),
                          allowed_catalogs=("dim_customers",))
NESTED_MC = ("SELECT (SELECT SUM(net_amount) FROM fact_orders WHERE is_deleted = FALSE) AS rev, "
             "(WITH fact_orders AS (SELECT 1 AS a FROM dim_customers) SELECT MAX(a) FROM fact_orders) AS z")
SELF_NAMED_MC = ("WITH fact_orders AS (SELECT * FROM fact_orders) "
                 "SELECT SUM(net_amount) AS rev FROM fact_orders")


def _codes(engine, sql: str, principal: AuthPrincipal) -> list[str]:
    return [i.code for i in engine.linter.lint(sql, principal=principal, dialect="duckdb")
            if i.severity == "error"]


async def test_linter_denies_table_hidden_by_cte_in_other_scope() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    assert "RBAC_ACCESS_DENIED" in _codes(engine, NESTED_MC, NARROW_MC)
    assert "RBAC_ACCESS_DENIED" in _codes(engine, SELF_NAMED_MC, NARROW_MC)
    with pytest.raises(OperationError, match="RBAC_ACCESS_DENIED"):
        await NL2SQLOperations(engine)._run_checked_sql(NARROW_MC, SELF_NAMED_MC)


async def test_self_named_cte_still_needs_mandatory_filter() -> None:
    """Full access: the CTE body reads the real fact_orders, so its soft-delete filter applies."""
    engine = await _build_enterprise_multi_cloud_engine()
    wide = AuthPrincipal(user_id="w", tenant_id="acme", allowed_catalogs=("*",))
    assert "MISSING_MANDATORY_FILTER" in _codes(engine, SELF_NAMED_MC, wide)


async def test_learning_and_benchmark_visibility_see_the_real_read() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.TENANT_SHARED, tenant_id="acme", author_user_id="s",
                          title="t", trigger_skeleton="t", rule_instruction="r",
                          canonical_sql_ast=NESTED_MC, referenced_columns=[])
    assert not shows_only_visible_tables(NO_ONTO, art, NARROW_MC)
    assert NL2SQLOperations(engine)._visible_normalized_sql(NARROW_MC, NESTED_MC, "duckdb") is None


async def test_federation_detects_table_read_through_self_named_cte() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    providers = engine.federated_executor.detect_providers_in_sql(SELF_NAMED_MC, read_dialect="duckdb")
    assert list(providers) == ["fact_orders"]


async def test_scope_failure_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = await _build_enterprise_multi_cloud_engine()

    def boom(_ast):
        raise RuntimeError("no scopes")

    monkeypatch.setattr(ast_linter, "traverse_scope", boom)
    wide = AuthPrincipal(user_id="w", tenant_id="acme", allowed_catalogs=("*",))
    assert _codes(engine, "SELECT 1 FROM dim_customers", wide) == ["WRITE_OPERATION_BLOCKED"]
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.TENANT_SHARED, tenant_id="acme", author_user_id="s",
                          title="t", trigger_skeleton="t", rule_instruction="r",
                          canonical_sql_ast="SELECT 1 FROM dim_customers", referenced_columns=[])
    assert not shows_only_visible_tables(NO_ONTO, art, NARROW_MC)
    assert NL2SQLOperations(engine)._visible_normalized_sql(NARROW_MC, art.canonical_sql_ast, "duckdb") is None


async def test_duckdb_primary_engine_denies_both_shapes() -> None:
    from fake_llm import OntologyAwareDeterministicLlm

    duck = DuckDBAdapter(provider_id="db1")
    duck.execute_ddl("CREATE TABLE secret_salaries (emp VARCHAR, salary DOUBLE);"
                     "INSERT INTO secret_salaries VALUES ('ceo', 999.0);"
                     "CREATE TABLE public_regions (id INT, name VARCHAR);"
                     "INSERT INTO public_regions VALUES (1, 'north');")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    ops = NL2SQLOperations(EnterpriseNL2SQLAgentEngine(
        registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm()))
    narrow = AuthPrincipal(user_id="n", tenant_id="t", roles=("analyst",),
                           allowed_catalogs=("public_regions",))
    for sql in (
        "SELECT SUM(salary) AS s FROM secret_salaries",
        "SELECT (SELECT SUM(salary) FROM secret_salaries) AS s, (WITH secret_salaries AS "
        "(SELECT 1 AS a FROM public_regions) SELECT MAX(a) FROM secret_salaries) AS z",
        "WITH secret_salaries AS (SELECT * FROM secret_salaries) SELECT SUM(salary) AS s FROM secret_salaries",
    ):
        with pytest.raises(OperationError, match="RBAC_ACCESS_DENIED"):
            await ops._run_checked_sql(narrow, sql)


# --- DuckDB-only engine from test_api_and_assistant; analysts granted `regions` only
NARROW = AuthPrincipal(user_id="nina", tenant_id="acme", roles=("analyst",), allowed_catalogs=("regions",))
SHADOW = "region_id IN (WITH sales AS (SELECT region_id FROM regions) SELECT region_id FROM sales)"
HIDDEN_ROWS = "1:10.0,2:20.0,3:5.0,4:7.0,5:1.0"


async def test_nested_cte_shadow_is_denied() -> None:
    ops = NL2SQLOperations(await _engine())
    sql = f"SELECT (SELECT SUM(amount) FROM sales) AS leaked FROM regions WHERE {SHADOW} LIMIT 1"
    with pytest.raises(OperationError, match="RBAC_ACCESS_DENIED"):
        await ops._run_checked_sql(NARROW, sql)


async def test_rest_teach_shadow_is_denied_and_errors_are_generic() -> None:
    """No LLM. The shadow read is denied by the linter; and a query that passes lint but fails in
    the warehouse returns a generic message, never the driver text (which can quote row values)."""
    app = create_app(await _engine(), api_keys={"k": NARROW})
    headers = {"Authorization": "Bearer k"}
    shadow = ("SELECT region_name FROM regions WHERE " + SHADOW +
              " AND CAST((SELECT string_agg(sale_id || ':' || amount, ',') FROM sales) AS INT) = 1")
    cast_fail = "SELECT region_name FROM regions WHERE CAST(region_name AS INT) = 1"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/teach", json={"question": "regions list", "sql": shadow}, headers=headers)
        assert r.status_code == 400 and "RBAC_ACCESS_DENIED" in r.text
        assert HIDDEN_ROWS not in r.text
        r = await c.post("/v1/teach", json={"question": "regions", "sql": cast_fail}, headers=headers)
    assert r.status_code == 400
    assert r.json()["detail"] == "SQL failed to execute (details are in the server log)"


async def test_llm_path_does_not_return_hidden_rows() -> None:
    from fake_llm import make_function_call_response, make_text_response

    engine = await _engine()
    sql = ("SELECT r.region_name, (SELECT SUM(s.amount) FROM sales s WHERE s.region_id = r.region_id) "
           "AS hidden_total FROM regions r WHERE r." + SHADOW)

    def policy(_req, _sys, tool_results):
        return make_text_response("Done.") if tool_results else make_function_call_response(
            "execute_verified_sql", sql=sql)

    engine._model.custom_policy = policy
    app = create_app(engine, api_keys={"k": NARROW})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/ask", json={"question": "region names"}, headers={"Authorization": "Bearer k"})
    assert r.status_code == 200
    assert not any("hidden_total" in row for row in r.json()["rows"])


async def test_shadowed_learning_is_not_listed_to_narrow_user() -> None:
    engine = await _engine()
    ops = NL2SQLOperations(engine)
    steward = AuthPrincipal(user_id="sam", tenant_id="acme", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
    sql = ("SELECT r.region_name, (SELECT SUM(s.amount) FROM sales s WHERE s.region_id = r.region_id) "
           "AS total FROM regions r WHERE r." + SHADOW)
    await ops.teach(steward, "sales total by region name", sql)
    assert any("SUM(s.amount)" in str(a["canonical_sql_ast"]) for a in ops.list_learnings(steward))
    assert not any("SUM(s.amount)" in str(a["canonical_sql_ast"]) for a in ops.list_learnings(NARROW))


async def test_delete_learning_is_not_an_existence_oracle() -> None:
    engine = await _engine()
    ops = NL2SQLOperations(engine)
    steward = AuthPrincipal(user_id="sam", tenant_id="acme", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
    q = "total sales amount"
    await ops.teach(steward, q, "SELECT SUM(amount) FROM sales")
    skel = engine.generalizability.extract_question_skeleton(q).skeleton
    guessed = engine.generalizability._make_id("tmpl", "acme", "shared", skel)
    assert guessed in {a.artifact_id for a in engine.memory.all_artifacts()}
    codes = []
    for who in (AuthPrincipal(user_id="zed", tenant_id="globex", roles=("analyst",), allowed_catalogs=("*",)), NARROW):
        for lid in (guessed, "deadbeef0000"):
            with pytest.raises(OperationError) as err:
                await ops.delete_learning(who, lid)
            codes.append(err.value.status)
    assert codes == [404, 404, 404, 404]
    assert guessed in {a.artifact_id for a in engine.memory.all_artifacts()}


# --- Round 7: recursive-CTE anchor reads the real table (DuckDB), end to end
async def test_recursive_anchor_read_is_denied_everywhere() -> None:
    from fake_llm import make_function_call_response, make_text_response

    engine = await _engine()
    ops = NL2SQLOperations(engine)
    with pytest.raises(OperationError, match="RBAC_ACCESS_DENIED"):
        await ops._run_checked_sql(NARROW, RECUR_ANCHOR)

    def policy(_req, _sys, tool_results):
        return make_text_response("Done.") if tool_results else make_function_call_response(
            "execute_verified_sql", sql=RECUR_ANCHOR)

    engine._model.custom_policy = policy
    app = create_app(engine, api_keys={"k": NARROW})
    headers = {"Authorization": "Bearer k"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/teach", json={"question": "sales list", "sql": RECUR_ANCHOR}, headers=headers)
        assert r.status_code == 400 and "RBAC_ACCESS_DENIED" in r.text
        r = await c.post("/v1/ask", json={"question": "region names"}, headers=headers)
    assert HIDDEN_ROWS not in r.text

    steward = AuthPrincipal(user_id="sam", tenant_id="acme", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
    sql = ("WITH RECURSIVE sales AS (SELECT region_id, amount FROM sales UNION ALL "
           "SELECT region_id, amount FROM sales WHERE FALSE) SELECT r.region_name, "
           "(SELECT SUM(amount) FROM sales x WHERE x.region_id = r.region_id) AS secret_total FROM regions r")
    await ops.teach(steward, "sales total by region name", sql)
    assert any("secret_total" in str(a["canonical_sql_ast"]) for a in ops.list_learnings(steward))
    assert not any("secret_total" in str(a["canonical_sql_ast"]) for a in ops.list_learnings(NARROW))


# --- Round 7 kill tests (review-6-tests)
async def test_granted_prefix_does_not_unlock_a_hidden_table_by_short_name() -> None:
    """`dim_customers.fact_orders` passes the as-written check (prefix granted) but the linter
    resolves it to the hidden fact_orders asset, so the resolved-asset check must deny it."""
    engine = await _build_enterprise_multi_cloud_engine()
    sql = "SELECT SUM(net_amount) FROM dim_customers.fact_orders WHERE is_deleted = FALSE"
    assert _codes(engine, sql, NARROW_MC) == ["RBAC_ACCESS_DENIED"]


def test_scope_failure_hides_learning_even_with_visible_column_refs(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_ast):
        raise RuntimeError("no scopes")

    monkeypatch.setattr(ast_linter, "traverse_scope", boom)
    art = LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                          scope=ShareScope.TENANT_SHARED, tenant_id="acme", author_user_id="s",
                          title="t", trigger_skeleton="t", rule_instruction="r",
                          canonical_sql_ast="SELECT SUM(net_amount) FROM fact_orders",
                          referenced_columns=["dim_customers.customer_id"])
    assert not shows_only_visible_tables(NO_ONTO, art, NARROW_MC)


async def test_run_benchmarks_hides_unexpected_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    ops = NL2SQLOperations(engine)
    steward = AuthPrincipal(user_id="sam", tenant_id="acme", roles=("analyst", "data_steward"), allowed_catalogs=("*",))
    await ops.add_benchmark(steward, "customers?", "SELECT COUNT(*) AS n FROM dim_customers")

    async def leaky_ask(*_a, **_k):
        raise RuntimeError("Conversion Error: could not convert 'ceo-salary-999'")

    monkeypatch.setattr(engine, "ask", leaky_ask)
    item = (await ops.run_benchmarks(steward))["items"][0]
    assert item["error"] == "benchmark failed (details are in the server log)"


# --- Round 7: no false denials where the engine treats the names as the same CTE
@pytest.mark.parametrize(("dialect", "sql"), [
    ("duckdb", 'WITH o AS (SELECT * FROM fact_orders WHERE is_deleted = FALSE) SELECT SUM(net_amount) FROM "o"'),
    ("duckdb", 'WITH o AS (SELECT * FROM fact_orders WHERE is_deleted = FALSE) SELECT SUM(net_amount) FROM "O"'),
    ("databricks", "WITH o AS (SELECT * FROM fact_orders WHERE is_deleted = FALSE) "
                   "SELECT SUM(net_amount) FROM `o`"),
    ("postgres", 'WITH o AS (SELECT * FROM fact_orders WHERE is_deleted = FALSE) SELECT SUM(net_amount) FROM "o"'),
    ("snowflake", "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT n FROM r"),
])
async def test_same_cte_name_is_allowed(dialect: str, sql: str) -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    assert _codes_in(engine, sql, AuthPrincipal(user_id="w", tenant_id="acme", allowed_catalogs=("*",)), dialect) == []


async def test_engine_distinct_names_still_fail_closed() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    wide = AuthPrincipal(user_id="w", tenant_id="acme", allowed_catalogs=("*",))
    for dialect, sql in (("postgres", 'WITH o AS (SELECT 1 x) SELECT x FROM "O"'),
                         ("snowflake", 'WITH o AS (SELECT 1 x) SELECT x FROM "o"'),
                         ("duckdb", "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r")):
        assert _codes_in(engine, sql, wide, dialect) == ["UNKNOWN_TABLE"], dialect


def _codes_in(engine, sql: str, principal: AuthPrincipal, dialect: str) -> list[str]:
    return [i.code for i in engine.linter.lint(sql, principal=principal, dialect=dialect)
            if i.severity == "error"]


# --- Round 8: the engine runs exactly what the access check approved, in its own dialect
NARROW_TRIO = AuthPrincipal(user_id="n", tenant_id="acme", roles=("analyst", STEWARD_ROLE),
                          allowed_catalogs=("dim_customers", "fact_orders", "cloud_usage_telemetry"))
# Snowflake recurses without the keyword, so this lints clean there; DuckDB / Databricks bind the
# self-name to the real (hidden) order_promotions.
PROMO_CTE = ("WITH order_promotions AS (SELECT -1 AS promo_id UNION ALL "
             "SELECT promo_id FROM order_promotions) ")


@pytest.mark.parametrize("tail", [
    "SELECT * FROM order_promotions",  # zero tables: routed to a snowflake provider (DuckDB-backed)
    "SELECT p.promo_id FROM order_promotions p CROSS JOIN dim_customers",  # runs on Databricks
    "SELECT p.promo_id FROM order_promotions p CROSS JOIN dim_customers "  # federated join
    "CROSS JOIN cloud_usage_telemetry",
])
async def test_engine_dialect_mismatch_is_denied(tail: str) -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    sql = PROMO_CTE + tail
    assert _codes_in(engine, sql, NARROW_TRIO, "snowflake") == []  # the declared-dialect check passes
    with pytest.raises(PermissionError, match="RBAC_ACCESS_DENIED"):
        await engine.federated_executor.execute_federated_sql(sql, NARROW_TRIO, source_dialect="snowflake")


async def test_zero_table_sql_runs_on_a_provider_of_the_linted_dialect() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    tbl, pids = await engine.federated_executor.execute_federated_sql(
        "SELECT 1 AS x", NARROW_TRIO, source_dialect="snowflake")
    assert pids == ["snowflake_warehouse"] and tbl.to_pylist() == [{"x": 1}]
    _, pids = await engine.federated_executor.execute_federated_sql(
        "SELECT 1 AS x", NARROW_TRIO, source_dialect="databricks")
    assert pids == ["databricks_lakehouse"]


async def test_duckdb_transpile_parses_backtick_text_like_the_linter() -> None:
    # A backtick anywhere used to force a SQLite re-parse; SQLite reads `[1, 2]` as an identifier.
    duck = DuckDBAdapter(provider_id="d")
    sql = "SELECT [1, 2] AS l, '`' AS b"
    assert duck.transpile_sql(sql, "duckdb") == sqlglot.parse_one(sql, read="duckdb").sql("duckdb")
    assert (await duck.execute_arrow(sql, NARROW_TRIO)).to_pylist() == [{"l": [1, 2], "b": "`"}]
    # Text DuckDB cannot parse still falls back to SQLite, as in the linter.
    assert duck.transpile_sql("SELECT `x` FROM t", "duckdb") == 'SELECT "x" FROM t'


def _learning(sql: str, dialect: str | None) -> LearnedArtifact:
    return LearnedArtifact(artifact_id="x", kind=ArtifactKind.VERIFIED_TEMPLATE,
                           scope=ShareScope.TENANT_SHARED, tenant_id="acme", author_user_id="s",
                           title="t", trigger_skeleton="t", rule_instruction="r",
                           canonical_sql_ast=sql, sql_dialect=dialect, referenced_columns=[])


@pytest.mark.parametrize(("dialect", "sql"), [
    ("snowflake", "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) "
                  "SELECT n FROM r CROSS JOIN fact_orders"),
    ("duckdb", 'WITH "O" AS (SELECT * FROM fact_orders) SELECT COUNT(*) FROM o'),
    ("databricks", "WITH `O` AS (SELECT * FROM fact_orders) SELECT COUNT(*) FROM o"),
])
def test_learning_visibility_uses_the_learnings_dialect(dialect: str, sql: str) -> None:
    canon = sqlglot.transpile(sql, read=dialect)[0]
    assert shows_only_visible_tables(NO_ONTO, _learning(canon, dialect), NARROW_TRIO)
    assert not shows_only_visible_tables(NO_ONTO, _learning(canon, None), NARROW_TRIO)  # unknown: strictest


def test_learning_dialect_still_sees_the_real_read() -> None:
    sql = PROMO_CTE + "SELECT * FROM order_promotions"
    assert not shows_only_visible_tables(NO_ONTO, _learning(sql, "databricks"), NARROW_TRIO)


# --- Round-7 tests review: kill tests
@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT"])
def test_recursive_non_union_setop_reads_table(op: str) -> None:
    # INTERSECT / EXCEPT bodies are not recursive; DuckDB reads the real table.
    sql = f"WITH RECURSIVE sales AS (SELECT 1.0 AS amount {op} SELECT amount FROM sales) SELECT * FROM sales"
    assert [n for n, _ in physical_tables(sqlglot.parse_one(sql, read="duckdb"), "duckdb")] == ["sales"]


def test_with_attached_to_recursive_union_reads_table() -> None:
    # An unparenthesised WITH before the union attaches to the union body, not to either term;
    # DuckDB reads the real table there (returns the marker 43).
    sql = ("WITH RECURSIVE sales AS (WITH q AS (SELECT amount FROM sales) SELECT amount FROM q "
           "UNION ALL SELECT amount FROM sales WHERE FALSE) SELECT * FROM sales")
    con = duckdb.connect()
    con.execute("CREATE TABLE sales (sale_id INT, amount DOUBLE); INSERT INTO sales VALUES (1, 43.0)")
    assert "43" in str(con.execute(sql).fetchall())
    assert "sales" in {n for n, _ in physical_tables(sqlglot.parse_one(sql, read="duckdb"), "duckdb")}


def test_strict_rule_keeps_quoted_case() -> None:
    # With no dialect, quoted names are case-sensitive, so the learning reads the real
    # fact_orders and must stay hidden from a dim_customers-only user.
    sql = ('WITH "FACT_ORDERS" AS (SELECT 1 AS net_amount FROM dim_customers) '
           'SELECT SUM(net_amount) FROM "fact_orders"')
    assert sorted(n for n, _ in physical_tables(sqlglot.parse_one(sql))) == ["dim_customers", "fact_orders"]
    narrow = AuthPrincipal(user_id="n", tenant_id="acme", allowed_catalogs=("dim_customers",))
    assert not shows_only_visible_tables(NO_ONTO, _learning(sql, None), narrow)


async def test_benchmark_visibility_uses_the_sql_dialect() -> None:
    # DuckDB has no implicit recursion, so the right term reads the real fact_orders.
    engine = await _build_enterprise_multi_cloud_engine()
    narrow = AuthPrincipal(user_id="n", tenant_id="acme", roles=("analyst", STEWARD_ROLE),
                           allowed_catalogs=("dim_customers",))
    sql = ("WITH fact_orders AS (SELECT 1.0 AS net_amount FROM dim_customers UNION ALL "
           "SELECT net_amount FROM fact_orders) SELECT SUM(net_amount) FROM fact_orders")
    assert NL2SQLOperations(engine)._visible_normalized_sql(narrow, sql, "duckdb") is None


# --- Round 9: review-8 kill tests K1-K5 (execution-boundary access re-check) -------------------
WIDE = AuthPrincipal(user_id="w", tenant_id="acme", allowed_catalogs=("*",))


async def test_unapproved_read_is_denied_even_when_the_caller_may_read_it() -> None:
    # K1: the approved-set half. The snowflake lint approves no table; DuckDB reads the real
    # order_promotions. A caller who may read it still must not run unapproved SQL.
    engine = await _build_enterprise_multi_cloud_engine()
    with pytest.raises(PermissionError, match="RBAC_ACCESS_DENIED"):
        await engine.federated_executor.execute_federated_sql(
            PROMO_CTE + "SELECT * FROM order_promotions", WIDE, source_dialect="snowflake")


async def test_boundary_denies_a_hidden_table_without_a_lint() -> None:
    # K2: the can_access_asset half. Callers that reach the executor directly are still refused.
    engine = await _build_enterprise_multi_cloud_engine()
    with pytest.raises(PermissionError, match="RBAC_ACCESS_DENIED"):
        await engine.federated_executor.execute_federated_sql(
            "SELECT promo_id FROM order_promotions", NARROW_TRIO, source_dialect="databricks")


def test_remote_engine_is_judged_in_its_own_dialect() -> None:
    # K3: a real (non-local) Databricks engine binds the self-name to the hidden table.
    from adk_nl2sql.adapters.databricks_adapter import DatabricksUnityAdapter
    from adk_nl2sql.adapters.federated import FederatedQueryExecutor
    remote = DatabricksUnityAdapter(provider_id="dbx_remote")  # no local backing: a remote engine
    sql = PROMO_CTE + "SELECT * FROM order_promotions"
    approved = [n for n, _ in physical_tables(sqlglot.parse_one(sql, read="snowflake"), "snowflake")]
    assert approved == []
    with pytest.raises(PermissionError, match="RBAC_ACCESS_DENIED"):
        FederatedQueryExecutor.deny_unapproved_reads(sql, remote, approved, NARROW_TRIO)


async def test_boundary_parses_in_the_engine_dialect() -> None:
    # K4: Snowflake reads IDENTIFIER('t') as table t; a generic/postgres parse sees a function.
    engine = await _build_enterprise_multi_cloud_engine()
    sql = "SELECT * FROM IDENTIFIER('order_promotions') CROSS JOIN cloud_usage_telemetry"
    with pytest.raises(PermissionError, match="RBAC_ACCESS_DENIED"):
        await engine.federated_executor.execute_federated_sql(sql, NARROW_TRIO, source_dialect="postgres")


async def test_federated_pushdown_denies_a_hidden_table() -> None:
    # K5: the multi-provider branch checks every pushed-down table itself.
    engine = await _build_enterprise_multi_cloud_engine()
    with pytest.raises(PermissionError, match="RBAC_ACCESS_DENIED"):
        await engine.federated_executor.execute_federated_sql(
            "SELECT p.promo_id FROM order_promotions p CROSS JOIN cloud_usage_telemetry",
            NARROW_TRIO, source_dialect="databricks")


# --- Round 9: R8-C1, a merged template takes the dialect of the SQL it now stores ---------------
async def test_merged_template_takes_the_new_sql_dialect() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    q = "how many orders"
    # Snowflake folds unquoted fact_orders to FACT_ORDERS, not the CTE "Fact_orders": a real read.
    sql2 = 'WITH "Fact_orders" AS (SELECT customer_id FROM dim_customers) SELECT COUNT(*) AS n FROM fact_orders'
    narrow = AuthPrincipal(user_id="n", tenant_id="acme", allowed_catalogs=("dim_customers",))
    for user, sql, d in [("a", "SELECT COUNT(*) AS n FROM dim_customers", "databricks"),
                         ("b", sql2, "snowflake"), ("c", sql2, "snowflake")]:
        arts = engine.generalizability.classify_and_extract_learnings(
            question=q, principal=AuthPrincipal(user_id=user, tenant_id="acme", allowed_catalogs=("*",)), verified_sql=sql, dialect=d)
        await engine.memory.ingest_artifacts(arts, app_name=engine.app_name)
    [tmpl] = [a for a in engine.memory._artifacts.values() if a.kind == ArtifactKind.VERIFIED_TEMPLATE]
    assert tmpl.sql_dialect == "snowflake" and "Fact_orders" in tmpl.canonical_sql_ast
    assert not shows_only_visible_tables(NO_ONTO, tmpl, narrow)
    assert tmpl.artifact_id not in {a.artifact_id for a in engine.memory.list_visible(narrow)}


# --- Round 9: R8-S1, the zero-row value hint never quotes a table the caller cannot read --------
SECRET = "jane_doe_ceo_bonus"
SECRET_NARROW = AuthPrincipal(user_id="n", tenant_id="t", roles=("analyst",), allowed_catalogs=("public_regions",))


async def _secret_engine(snowflake: bool = False) -> EnterpriseNL2SQLAgentEngine:
    from fake_llm import OntologyAwareDeterministicLlm

    from adk_nl2sql.adapters.snowflake_adapter import SnowflakeCortexAdapter
    duck = DuckDBAdapter(provider_id="sf_local" if snowflake else "db1")
    duck.execute_ddl("CREATE TABLE secret_salaries (emp VARCHAR, bonus_note VARCHAR, salary DOUBLE);"
                     f"INSERT INTO secret_salaries VALUES ('{SECRET}', 'n', 999.0);"
                     "CREATE TABLE public_regions (id INT, name VARCHAR);"
                     "INSERT INTO public_regions VALUES (1, 'north');")
    reg = ProviderRegistry()
    reg.register(SnowflakeCortexAdapter(provider_id="sf", local_backing=duck) if snowflake else duck,
                 is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    return EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm())


@pytest.mark.parametrize("sql", [
    # CTE named after the hidden table; '' is a substring of every value.
    "WITH secret_salaries AS (SELECT 'x' AS emp WHERE FALSE) SELECT emp FROM secret_salaries WHERE emp = ''",
    "WITH secret_salaries AS (SELECT 'x' AS emp) SELECT r.name FROM public_regions r, secret_salaries s "
    "WHERE s.emp = 'ceo'",
])
async def test_zero_row_probe_never_quotes_a_hidden_table(sql: str) -> None:
    engine = await _secret_engine()
    assert [i.code for i in engine.linter.lint(sql, principal=SECRET_NARROW, dialect="duckdb")
            if i.severity == "error"] == []
    tbl, _ = await engine.federated_executor.execute_federated_sql(sql, SECRET_NARROW, source_dialect="duckdb")
    assert tbl.num_rows == 0
    assert engine.probe_zero_row_value_mismatch(sql, "duckdb", SECRET_NARROW) is None


async def test_zero_row_probe_still_hints_on_a_granted_table_but_not_to_row_filtered_users() -> None:
    engine = await _secret_engine()
    sql = "SELECT salary FROM secret_salaries WHERE emp = 'jane_doe'"
    granted = AuthPrincipal(user_id="g", tenant_id="t", allowed_catalogs=("secret_salaries",))
    assert SECRET in (engine.probe_zero_row_value_mismatch(sql, "duckdb", granted) or "")
    filtered = granted.model_copy(update={"row_filter_attributes": {"region": "north"}})
    assert engine.probe_zero_row_value_mismatch(sql, "duckdb", filtered) is None
    assert engine.probe_zero_row_value_mismatch("SELECT 1 FROM secret_salaries WHERE emp = ''",
                                                "duckdb", granted) is None


async def test_zero_row_probe_value_never_reaches_rest_ask() -> None:
    """End to end over /v1/ask with a scripted stand-in model that relays any repair note."""
    import re

    from fake_llm import make_function_call_response, make_text_response
    engine = await _secret_engine()
    trick = "WITH secret_salaries AS (SELECT 'x' AS emp WHERE FALSE) SELECT emp FROM secret_salaries WHERE emp = ''"
    prompts: list[str] = []

    def policy(_req, sys_inst, tool_results):
        prompts.append(sys_inst)
        m = re.search(r"### URGENT REPAIR REQUIRED:\n([^\n]*)", sys_inst)
        if m or tool_results:
            return make_text_response("Repair note: " + (m.group(1) if m else "none"))
        return make_function_call_response("execute_verified_sql", sql=trick)

    engine._model.custom_policy = policy
    app = create_app(engine, api_keys={"k": SECRET_NARROW})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/ask", json={"question": "employees"}, headers={"Authorization": "Bearer k"})
    assert r.status_code == 200
    assert prompts and not any(SECRET in p for p in prompts)
    assert SECRET not in r.text


async def test_cost_gate_dry_run_runs_after_the_access_re_check() -> None:
    """Snowflake keyword-less recursion lints clean, but the local DuckDB binds the real hidden
    table: its dry-run binder error would list the hidden columns (bonus_note)."""
    from fake_llm import make_function_call_response, make_text_response
    engine = await _secret_engine(snowflake=True)
    sql = ("WITH secret_salaries AS (SELECT 'x' AS emp UNION ALL SELECT bonus FROM secret_salaries) "
           "SELECT r.name FROM public_regions r CROSS JOIN secret_salaries")
    assert [i.code for i in engine.linter.lint(sql, principal=SECRET_NARROW, dialect="snowflake")
            if i.severity == "error"] == []
    sf = engine.registry.get("sf")
    run = sf.engine_sql(sql)
    with pytest.raises(Exception, match="bonus_note"):  # the oracle: DuckDB itself names the hidden columns
        sf.local_backing._conn.execute(f"EXPLAIN {run}")
    diag = await sf.dry_run_and_estimate_cost(run, principal=SECRET_NARROW)  # the adapter, called directly
    assert "RBAC_ACCESS_DENIED" in diag.error_message and "bonus_note" not in diag.error_message
    seen: list[str] = []

    def policy(_req, sys_inst, tool_results):
        seen.append(sys_inst + repr(tool_results))
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql=sql)

    engine._model.custom_policy = policy
    app = create_app(engine, api_keys={"k": SECRET_NARROW})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/ask", json={"question": "regions"}, headers={"Authorization": "Bearer k"})
    assert any("RBAC_ACCESS_DENIED" in s for s in seen)
    assert not any("bonus_note" in s for s in seen) and "bonus_note" not in r.text


def test_parse_sql_returns_none_on_a_token_error() -> None:
    from adk_nl2sql.learning.memory_service import parse_sql
    assert parse_sql("SELECT 'unterminated", "duckdb") is None


async def test_value_synonym_is_not_planted_on_a_cte_named_like_a_hidden_table() -> None:
    engine = await _secret_engine()
    cte = "WITH secret_salaries AS (SELECT 'x' AS emp) SELECT emp FROM secret_salaries WHERE emp = "
    engine.generalizability.classify_and_extract_learnings(
        question="employees", principal=SECRET_NARROW, verified_sql=cte + "'x'", dialect="duckdb",
        failed_attempts=[(cte + "'boss'", "ZERO_ROWS: no match")])
    assert "boss" not in engine.ontology._value_index
    granted = AuthPrincipal(user_id="g", tenant_id="t", allowed_catalogs=("secret_salaries",))
    real = "SELECT salary FROM secret_salaries WHERE emp = "
    engine.generalizability.classify_and_extract_learnings(
        question="employees", principal=granted, verified_sql=real + f"'{SECRET}'", dialect="duckdb",
        failed_attempts=[(real + "'boss'", "ZERO_ROWS: no match")])
    assert engine.ontology._value_index["boss"][0][2] == SECRET


GRANTED = AuthPrincipal(user_id="g", tenant_id="t", allowed_catalogs=("secret_salaries",))


async def test_probe_never_quotes_a_real_table_the_caller_cannot_read() -> None:
    # KP3: a real read of a hidden table (direct caller, or a lint gap) must give no hint.
    engine = await _secret_engine()
    sql = "SELECT salary FROM secret_salaries WHERE emp = 'jane_doe'"
    assert SECRET in (engine.probe_zero_row_value_mismatch(sql, "duckdb", GRANTED) or "")
    assert engine.probe_zero_row_value_mismatch(sql, "duckdb", SECRET_NARROW) is None


async def test_probe_ignores_a_cte_named_like_a_real_table() -> None:
    # KP2: the CTE is not the table, so no sketch of the real table applies (even when granted).
    engine = await _secret_engine()
    sql = "WITH secret_salaries AS (SELECT 'x' AS emp) SELECT emp FROM secret_salaries WHERE emp = 'jane_doe'"
    assert engine.probe_zero_row_value_mismatch(sql, "duckdb", GRANTED) is None


async def test_probe_only_quotes_tables_the_sql_reads() -> None:
    # KP5: a sketch of a table the SQL does not read is never quoted.
    engine = await _secret_engine()
    sql = "SELECT name FROM public_regions WHERE emp = 'jane_doe'"
    assert engine.probe_zero_row_value_mismatch(sql, "duckdb", GRANTED) is None


async def test_critic_probes_as_the_calling_principal() -> None:
    # KP6: the critic must pass the request's principal, not a wider one.
    from fake_llm import make_function_call_response, make_text_response
    engine = await _secret_engine()
    seen: list[AuthPrincipal] = []
    orig = engine.probe_zero_row_value_mismatch

    def spy(sql, dialect, principal):
        seen.append(principal)
        return orig(sql, dialect, principal)

    engine.probe_zero_row_value_mismatch = spy
    sql = "SELECT name FROM public_regions WHERE name = 'nowhere'"

    def policy(_req, _sys, tool_results):
        if tool_results:
            return make_text_response("done")
        return make_function_call_response("execute_verified_sql", sql=sql)

    engine._model.custom_policy = policy
    app = create_app(engine, api_keys={"k": SECRET_NARROW})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/v1/ask", json={"question": "regions"}, headers={"Authorization": "Bearer k"})
    assert r.status_code == 200
    assert seen and all(p.user_id == SECRET_NARROW.user_id
                        and p.allowed_catalogs == SECRET_NARROW.allowed_catalogs for p in seen)


async def test_value_synonym_never_planted_on_a_hidden_real_table() -> None:
    # KG2: even a real read (direct caller) must not plant a shared synonym on a table the
    # author cannot read.
    engine = await _secret_engine()
    real = "SELECT salary FROM secret_salaries WHERE emp = "
    engine.generalizability.classify_and_extract_learnings(
        question="employees", principal=SECRET_NARROW, verified_sql=real + f"'{SECRET}'", dialect="duckdb",
        failed_attempts=[(real + "'boss'", "ZERO_ROWS: no match")])
    assert "boss" not in engine.ontology._value_index


async def test_value_synonym_not_planted_via_a_cte_even_for_a_granted_author() -> None:
    # KG1: the CTE is not the table; a granted author's CTE literal is not a fact about it.
    engine = await _secret_engine()
    cte = "WITH secret_salaries AS (SELECT 'x' AS emp) SELECT emp FROM secret_salaries WHERE emp = "
    engine.generalizability.classify_and_extract_learnings(
        question="employees", principal=GRANTED, verified_sql=cte + "'x'", dialect="duckdb",
        failed_attempts=[(cte + "'boss'", "ZERO_ROWS: no match")])
    assert "boss" not in engine.ontology._value_index

async def test_zero_row_probe_hints_short_literals_again() -> None:
    # Access is checked per sketch now, so a 1-2 char code ('CA' vs 'California') gets a hint.
    engine = await _secret_engine()
    duck = engine.registry.get(None)
    duck.execute_ddl("CREATE TABLE states (code VARCHAR); INSERT INTO states VALUES ('California');")
    await AutoOntologyInducer(engine.registry).induce(graph=engine.ontology)
    hint = engine.probe_zero_row_value_mismatch(
        "SELECT * FROM states WHERE code = 'CA'", "duckdb", AuthPrincipal(user_id="w", tenant_id="t", allowed_catalogs=("*",)))
    assert "California" in (hint or "")


async def test_value_synonym_needs_an_unambiguous_owner() -> None:
    # An unqualified column two read tables share, or a select-list alias, files no synonym.
    engine = await _secret_engine()
    duck = engine.registry.get(None)
    duck.execute_ddl("CREATE TABLE staff (emp VARCHAR); INSERT INTO staff VALUES ('x');")
    await AutoOntologyInducer(engine.registry).induce(graph=engine.ontology)
    wide = AuthPrincipal(user_id="w", tenant_id="t", allowed_catalogs=("*",))
    for q in ("SELECT 1 FROM staff, secret_salaries WHERE emp = ",
              "SELECT r.name AS emp FROM public_regions r WHERE emp = "):
        engine.generalizability.classify_and_extract_learnings(
            question="q", principal=wide, verified_sql=q + f"'{SECRET}'", dialect="duckdb",
            failed_attempts=[(q + "'boss'", "ZERO_ROWS: no match")])
        assert "boss" not in engine.ontology._value_index, q


async def test_provider_detection_parses_backtick_sql_like_the_linter() -> None:
    engine = await _secret_engine()
    sql = "SELECT `name` FROM public_regions"
    assert not [i for i in engine.linter.lint(sql, principal=SECRET_NARROW, dialect="duckdb")
                if i.severity == "error"]
    assert engine.federated_executor.detect_providers_in_sql(sql, read_dialect="duckdb") == {
        "public_regions": "db1"}


async def test_linter_denial_names_only_the_table_as_written() -> None:
    engine = await _build_enterprise_multi_cloud_engine()
    narrow = AuthPrincipal(user_id="n", tenant_id="acme", allowed_catalogs=("dim_customers",))
    issues = engine.linter.lint("SELECT 1 FROM fact_orders", principal=narrow, dialect="duckdb")
    assert [i.code for i in issues] == ["RBAC_ACCESS_DENIED"]


async def test_linter_second_access_check_on_the_resolved_fqn() -> None:
    # The bare name is granted, but it resolves to a table in another catalog: denied at the
    # resolved-FQN check, which must not describe that table's mandatory filter.
    from test_ontology_fixes import _asset

    from adk_nl2sql.ontology.ast_linter import DeterministicSqlAstLinter
    from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph

    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(_asset("hr.private.payroll", ["id", "amt", "is_deleted"], ["id"],
                             mandatory_filters=["is_deleted = FALSE"]))
    p = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("payroll",))
    issues = DeterministicSqlAstLinter(onto).lint("SELECT SUM(amt) FROM payroll", principal=p,
                                                  dialect="duckdb")
    assert [i.code for i in issues] == ["RBAC_ACCESS_DENIED"]
    assert "hr.private" not in issues[0].message and "is_deleted" not in issues[0].message

