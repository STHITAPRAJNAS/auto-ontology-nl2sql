"""Regression tests for ontology induction, linter and adapter fixes (no LLM, no network)."""

from __future__ import annotations

import sqlite3

import networkx as nx
import pytest
import sqlglot

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DeterministicSqlAstLinter,
    DuckDBAdapter,
    EnterpriseOntologyGraph,
    FederatedQueryExecutor,
    JoinCardinality,
    ProviderRegistry,
)
from adk_nl2sql.adapters.duckdb_adapter import is_truncated
from adk_nl2sql.models import (
    ColumnMetadata,
    ColumnValueSketch,
    JoinEdge,
    PhysicalAssetNode,
)
from adk_nl2sql.ontology.ast_linter import canonical_sql

P = AuthPrincipal(user_id="tester", allowed_catalogs=("*",))


async def _induce(duck: DuckDBAdapter) -> EnterpriseOntologyGraph:
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    return await AutoOntologyInducer(reg).induce()


def _asset(fqn: str, cols: list[str], pks: list[str] | None = None, **kw) -> PhysicalAssetNode:
    return PhysicalAssetNode(
        asset_fqn=fqn,
        provider_id="p",
        primary_keys=pks or [],
        columns={c: ColumnMetadata(name=c, data_type="INT") for c in cols},
        **kw,
    )


@pytest.mark.asyncio
async def test_composite_pk_and_sqlite_fk_resolution(tmp_path) -> None:
    db = tmp_path / "shop.sqlite"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, total REAL);
        CREATE TABLE products (product_id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE order_items (
            order_id INTEGER REFERENCES orders(order_id),
            product_id INTEGER REFERENCES products,      -- NULL `to`: implicit parent PK
            qty INTEGER,
            PRIMARY KEY (order_id, product_id)
        );
        CREATE TABLE shipments (
            ship_no INTEGER PRIMARY KEY, o INTEGER, p INTEGER,
            FOREIGN KEY (o, p) REFERENCES order_items(order_id, product_id)
        );
        INSERT INTO orders VALUES (1, 10.0), (2, 20.0);
        INSERT INTO products VALUES (7, 'a'), (8, 'b');
        INSERT INTO order_items VALUES (1, 7, 1), (1, 8, 2), (2, 7, 1);
        INSERT INTO shipments VALUES (1, 1, 7);
        """
    )
    con.close()
    duck = DuckDBAdapter(provider_id="shop")
    duck.load_sqlite_database(str(db))
    onto = await _induce(duck)

    # Bug 1: composite-PK member order_id is NOT unique -> N:1, never 1:1
    (edge,) = onto.find_edges_between("order_items", "orders", on_columns=[("order_id", "order_id")])
    assert edge.provenance == "declared_fk"
    assert edge.cardinality == JoinCardinality.MANY_TO_ONE
    # Bug 3: NULL `to` resolved to the parent PK, not "products.None"
    assert onto.assets["order_items"].columns["product_id"].foreign_key_target == "products.product_id"
    assert all("None" not in (c.foreign_key_target or "") for a in onto.assets.values() for c in a.columns.values())
    # Bug 3: composite FK is not split into misleading single-column declared edges
    assert not any(e.provenance == "declared_fk" for e in onto.find_edges_between("shipments", "order_items"))

    issues = DeterministicSqlAstLinter(onto).lint(
        "SELECT SUM(o.total) FROM orders o JOIN order_items i ON o.order_id = i.order_id",
        principal=P,
        dialect="duckdb",
    )
    assert any(i.code == "JOIN_FANOUT_TRAP" for i in issues)


@pytest.mark.asyncio
async def test_tiny_tables_are_not_inferred_unique() -> None:
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl(
        "CREATE TABLE tiny (thing_id INT, label VARCHAR);"
        "INSERT INTO tiny VALUES (1,'a'),(2,'b'),(3,'c');"
        "CREATE TABLE big AS SELECT range AS thing_id FROM range(12);"
    )
    tiny = {s.column_name: s for s in await duck.profile_columns("tiny")}
    big = {s.column_name: s for s in await duck.profile_columns("big")}
    assert not tiny["thing_id"].is_unique_key_candidate
    assert not tiny["label"].is_unique_key_candidate
    assert big["thing_id"].is_unique_key_candidate
    onto = await _induce(duck)
    assert onto.assets["tiny"].primary_keys == []
    assert onto.assets["big"].primary_keys == ["thing_id"]


@pytest.mark.asyncio
async def test_join_probe_checks_full_parent_key_set_and_escapes_quotes() -> None:
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl(
        "CREATE TABLE accounts AS SELECT range AS acct_id FROM range(1, 5001);"
        "CREATE TABLE events AS SELECT 4990 + (range % 10) AS acct_id FROM range(50);"
        'CREATE TABLE "we""ird" AS SELECT 4991 AS acct_id;'
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    inducer = AutoOntologyInducer(reg)
    onto = await inducer.induce()
    (edge,) = onto.find_edges_between("events", "accounts")
    assert edge.provenance == "sql_join_probed"
    assert edge.cardinality == JoinCardinality.MANY_TO_ONE
    assert '"we""ird"' in onto.assets  # a part holding `"` is stored quoted (`identifiers`)
    assert await inducer._probe_sql_join_overlap("d", '"we""ird"', "acct_id", "accounts", "acct_id", P)


@pytest.mark.asyncio
async def test_truncation_is_flagged_not_silent() -> None:
    duck = DuckDBAdapter(provider_id="d")
    duck.execute_ddl("CREATE TABLE t AS SELECT range AS x FROM range(10)")
    cut = await duck.execute_arrow("SELECT x FROM t", P, row_limit=5)
    assert cut.num_rows == 5 and is_truncated(cut)
    full = await duck.execute_arrow("SELECT x FROM t", P, row_limit=None)
    assert full.num_rows == 10 and not is_truncated(full)
    exact = await duck.execute_arrow("SELECT x FROM t", P, row_limit=10)
    assert exact.num_rows == 10 and not is_truncated(exact)

    other = DuckDBAdapter(provider_id="o")
    other.execute_ddl("CREATE TABLE u AS SELECT range AS x FROM range(10)")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    reg.register(other)
    reg.bind_asset("t", "d")
    reg.bind_asset("u", "o")
    fed = FederatedQueryExecutor(reg)
    sql = "SELECT t.x FROM t JOIN u ON t.x = u.x"
    tbl, _ = await fed.execute_federated_sql(sql, P, pushdown_row_limit=3, final_row_limit=None)
    assert is_truncated(tbl)  # partial pushdown input -> incomplete answer, flagged
    tbl, _ = await fed.execute_federated_sql(sql, P, final_row_limit=None)
    assert tbl.num_rows == 10 and not is_truncated(tbl)


def _filtered_onto() -> EnterpriseOntologyGraph:
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(
        _asset("fact", ["id", "amt", "is_deleted"], ["id"], mandatory_filters=["is_deleted = FALSE"])
    )
    onto.upsert_asset(_asset("dim", ["id", "region"], ["id"]))
    return onto


def test_mandatory_filter_must_be_a_predicate_in_the_reading_scope() -> None:
    lint = DeterministicSqlAstLinter(_filtered_onto())

    def codes(sql: str) -> set[str]:
        return {i.code for i in lint.lint(sql, principal=P, dialect="duckdb")}

    assert "MISSING_MANDATORY_FILTER" in codes("SELECT is_deleted, SUM(amt) FROM fact GROUP BY is_deleted")
    assert "MISSING_MANDATORY_FILTER" in codes(
        "SELECT d.region FROM dim d WHERE d.id IN (SELECT f.id FROM fact f) AND d.region = 'x'"
    )
    assert "MISSING_MANDATORY_FILTER" not in codes("SELECT SUM(amt) FROM fact WHERE is_deleted = FALSE")
    assert "MISSING_MANDATORY_FILTER" not in codes(
        "SELECT SUM(f.amt) FROM dim d JOIN fact f ON f.id = d.id AND f.is_deleted = FALSE"
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_parquet('s3://bucket/x.parquet')",
        "SELECT * FROM glob('*')",
        "SELECT read_text('secret.txt')",
        "SELECT * FROM 'https://example.com/x.csv'",
        "SELECT getenv('HOME')",
        "ATTACH 'other.db'",
        "COPY fact TO 'out.csv'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "PRAGMA table_info('fact')",
        "SET threads = 1",
        "SELECT * FROM unknown_table",
        "SELECT 1; SELECT 2",
    ],
)
def test_linter_rejects_non_read_only_sql(sql: str) -> None:
    issues = DeterministicSqlAstLinter(_filtered_onto()).lint(sql, principal=P, dialect="duckdb")
    assert any(i.severity == "error" for i in issues), sql


@pytest.mark.asyncio
async def test_duckdb_query_connection_has_no_external_access(tmp_path) -> None:
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    duck = DuckDBAdapter(provider_id="d")
    sql = f"SELECT * FROM read_csv('{f.as_posix()}')"
    with pytest.raises(PermissionError, match="NOT_ENGINE_TEXT"):  # the engine-text check
        await duck.execute_arrow(sql, P)
    with pytest.raises(Exception, match="(?i)permission|disabled"):  # and the connection itself
        duck._conn.execute(sql)


def test_find_edges_uses_fqn_and_on_clause_columns() -> None:
    onto = EnterpriseOntologyGraph()
    for fqn in ("sales.orders", "archive.orders", "crm.customers"):
        onto.upsert_asset(_asset(fqn, ["order_id", "customer_id", "region", "amt"]))
    onto.upsert_join_edge(
        JoinEdge(left_asset="sales.orders", left_col="customer_id", right_asset="crm.customers",
                 right_col="customer_id", cardinality=JoinCardinality.MANY_TO_ONE)
    )
    onto.upsert_join_edge(
        JoinEdge(left_asset="sales.orders", left_col="region", right_asset="crm.customers",
                 right_col="region", cardinality=JoinCardinality.MANY_TO_MANY)
    )
    assert onto.find_edges_between("archive.orders", "crm.customers") == []
    assert len(onto.find_edges_between("crm.customers", "sales.orders")) == 2
    (e,) = onto.find_edges_between("crm.customers", "sales.orders", on_columns=[("customer_id", "customer_id")])
    assert e.cardinality == JoinCardinality.MANY_TO_ONE

    lint = DeterministicSqlAstLinter(onto)
    ok = lint.lint(
        "SELECT SUM(o.amt) FROM sales.orders o JOIN crm.customers c ON o.customer_id = c.customer_id",
        principal=P,
        dialect="duckdb",
    )
    assert not any(i.code == "JOIN_FANOUT_TRAP" for i in ok)
    bad = lint.lint(
        "SELECT SUM(o.amt) FROM sales.orders o JOIN crm.customers c ON o.region = c.region",
        principal=P,
        dialect="duckdb",
    )
    assert any(i.code == "JOIN_FANOUT_TRAP" for i in bad)


def _value_onto(**kw) -> EnterpriseOntologyGraph:
    onto = EnterpriseOntologyGraph(**kw)
    onto.upsert_asset(_asset("customers", ["customer_id", "region_code"], ["customer_id"]))
    onto.index_column_sketch(
        ColumnValueSketch(asset_fqn="customers", column_name="region_code", top_values=["EU_MEA", "NA"])
    )
    return onto


def test_value_synonyms_come_from_config_not_code() -> None:
    q = "revenue for customers in EMEA"
    assert _value_onto().retrieve_subgraph(q, P).value_matches == []
    cfg = _value_onto(value_synonyms={"EMEA": ["eu_mea"]}).retrieve_subgraph(q, P)
    assert [vm.canonical_value for vm in cfg.value_matches] == ["EU_MEA"]


def test_row_filtered_principal_gets_no_sample_values() -> None:
    onto = _value_onto(value_synonyms={"emea": ["eu_mea"]})
    restricted = AuthPrincipal(user_id="r", row_filter_attributes={"region": "NA"}, allowed_catalogs=("*",))
    sub = onto.retrieve_subgraph("customers in EMEA region_code", restricted)
    assert sub.value_matches == []
    ctx = sub.format_prompt_context()
    assert "EU_MEA" not in ctx and "samples" not in ctx
    assert "EU_MEA" in onto.retrieve_subgraph("customers in EMEA region_code", P).format_prompt_context()


def test_personalized_pagerank_actually_runs(monkeypatch) -> None:
    import scipy  # noqa: F401  (networkx pagerank needs it; no silent fallback anymore)

    calls: list[dict] = []
    real = nx.pagerank

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(nx, "pagerank", spy)
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(_asset("orders", ["order_id", "customer_id"], ["order_id"]))
    onto.upsert_asset(_asset("customers", ["customer_id"], ["customer_id"]))
    onto.upsert_join_edge(
        JoinEdge(left_asset="orders", left_col="customer_id", right_asset="customers", right_col="customer_id")
    )
    sub = onto.retrieve_subgraph("orders by customers", P)
    assert calls and calls[0]["personalization"]
    assert {a.asset_fqn for a in sub.assets} == {"orders", "customers"}


def test_canonical_sql_refuses_a_write_nested_in_an_expression() -> None:
    import sqlglot

    from adk_nl2sql.ontology.ast_linter import canonical_sql
    for dialect in ("postgres", "duckdb"):
        with pytest.raises(sqlglot.errors.ParseError):
            canonical_sql("x = (WITH d AS (DELETE FROM t RETURNING 1) SELECT 1)", dialect)


# X4: steward/imported SQL fragments are one expression, never statements.
@pytest.mark.parametrize("bad", ["DROP TABLE x", "a > 0; DROP TABLE x", "SELECT 1", "x = 1; SELECT 2"])
def test_canonical_sql_refuses_statements(bad: str) -> None:
    with pytest.raises(sqlglot.errors.ParseError):
        canonical_sql(bad, "duckdb")
    assert canonical_sql("a > (SELECT 1)", "duckdb") == "a > (SELECT 1)"
