"""Grant rules against the catalog: a one-part grant covers a one-part name only when a table has
it, each table is judged by its own provider's known tables (queries, stored SQL and what is
shown), unknown or malformed names are refused, hints never name a table the caller may not see
or guess between two, and restore keeps a term or metric only if every table it names exists."""

from __future__ import annotations

import types

import sqlglot
from helpers import ALL, _catalog

from adk_nl2sql import AuthPrincipal
from adk_nl2sql.governance_store import apply_rows
from adk_nl2sql.models import BusinessConcept, CanonicalMetric, PhysicalAssetNode
from adk_nl2sql.ontology.ast_linter import DeterministicSqlAstLinter, tables_as_run
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph


def test_a_one_part_grant_covers_a_one_part_name_only_if_a_table_has_it() -> None:
    g, dialects = _catalog()
    lint = DeterministicSqlAstLinter(g, provider_dialect=dialects.__getitem__).lint

    def codes(grant, sql, d):
        return [i.code for i in lint(sql, AuthPrincipal(user_id="u", allowed_catalogs=grant), dialect=d)]
    assert codes(("sales", "crm"), "SELECT * FROM sales", "postgres") == ["RBAC_ACCESS_DENIED"]
    assert codes(("crm",), "SELECT * FROM crm.sales", "postgres") == []  # control
    assert codes(("orders",), "SELECT * FROM orders", "duckdb") == []  # DuckDB's stored bare table
    # Known tables are those of the table's own provider: DuckDB `orders` does not stop the schema
    # grant `orders` on a Postgres table `orders.x`.
    g.upsert_asset(PhysicalAssetNode(asset_fqn="orders.x", provider_id="pg"))
    assert codes(("orders",), "SELECT * FROM orders.x", "postgres") == []
    # No catalog at all: names are judged as written.
    assert AuthPrincipal(user_id="u", allowed_catalogs=("t",)).can_access_asset("t", dialect="postgres")


def test_an_empty_or_malformed_name_is_never_granted() -> None:
    for p in (AuthPrincipal(user_id="u", allowed_catalogs=("*",)), AuthPrincipal(user_id="u", allowed_catalogs=('a"b', ""))):
        for name in ('a"b', "", "a..b", '"a'):
            assert not p.can_access_asset(name, dialect="postgres"), (p.allowed_catalogs, name)


def test_a_table_of_an_unknown_provider_is_refused() -> None:
    g, dialects = _catalog()
    g.upsert_asset(PhysicalAssetNode(asset_fqn="ghost_t", provider_id="ghost"))
    assert not g.visible(ALL, ["ghost_t"]) and g.visible(ALL, ["orders"])
    [issue] = DeterministicSqlAstLinter(g).lint("SELECT * FROM ghost_t", ALL, dialect="duckdb")
    assert issue.code == "UNKNOWN_TABLE"


def test_stored_sql_over_an_uncatalogued_table_is_hidden() -> None:
    g, _ = _catalog()
    for sql, shown in (("SELECT * FROM nowhere", False), ("SELECT * FROM crm.sales", True)):
        assert g.sql_tables_visible(ALL, tables_as_run(sqlglot.parse_one(sql, read="postgres"), "postgres"),
                                    "postgres") is shown, sql


def test_a_full_name_grant_is_told_the_full_name() -> None:
    g, dialects = _catalog()
    lint = DeterministicSqlAstLinter(g, provider_dialect=dialects.__getitem__).lint
    [issue] = lint("SELECT * FROM sales", AuthPrincipal(user_id="u", allowed_catalogs=("crm.sales",)), dialect="postgres")
    assert issue.code == "RBAC_ACCESS_DENIED" and "Did you mean crm.sales?" in issue.repair_hint
    [issue] = lint("SELECT * FROM sales", AuthPrincipal(user_id="u", allowed_catalogs=("other",)), dialect="postgres")
    assert "crm" not in issue.repair_hint  # nothing named that the caller may not see


def test_an_ambiguous_spelling_names_no_table() -> None:
    # Two visible case twins match `s.docs` loosely: the hint must not pick one of them.
    onto = EnterpriseOntologyGraph()
    for fqn in ('s."Docs"', 's."DOCS"'):
        onto.upsert_asset(PhysicalAssetNode(asset_fqn=fqn, provider_id="pg"))
    [issue] = DeterministicSqlAstLinter(onto).lint("SELECT 1 FROM s.docs", ALL, dialect="postgres")
    assert issue.code == "UNKNOWN_TABLE" and "Did you mean" not in issue.repair_hint, issue.repair_hint


def test_a_schema_grant_is_judged_by_its_providers_tables_when_shown() -> None:
    # DuckDB `orders` does not stop the schema grant `orders` on Postgres `orders.x` (as in the linter).
    g, _ = _catalog()
    g.upsert_asset(PhysicalAssetNode(asset_fqn="orders.x", provider_id="pg"))
    p = AuthPrincipal(user_id="u", allowed_catalogs=("orders",))
    assert g.visible(p, ["orders.x"])
    tables = tables_as_run(sqlglot.parse_one("SELECT * FROM orders.x", read="postgres"), "postgres")
    assert g.sql_tables_visible(p, tables, "postgres")


def test_restore_checks_every_table_of_a_term_or_metric(caplog) -> None:
    onto = EnterpriseOntologyGraph()
    onto.upsert_asset(PhysicalAssetNode(asset_fqn="s.a", provider_id="pg"))
    rows = [("t", "term", "half", BusinessConcept(concept_id="half", name="Half", mapped_assets=["s.a", "s.gone"])
             .model_dump(mode="json")),
            ("t", "metric", "halfm", CanonicalMetric(metric_id="halfm", display_name="H", canonical_sql_expr="1",
                                                     source_assets=["s.a", "s.lost"]).model_dump(mode="json"))]
    with caplog.at_level("WARNING", logger="adk_nl2sql.governance_store"):
        apply_rows(types.SimpleNamespace(ontology=onto, tenant_instructions={}), rows)
    assert onto.get_concept("half") is None and onto.get_metric("halfm") is None
    assert "s.gone" in caplog.text and "s.lost" in caplog.text


def test_a_one_part_grant_does_not_show_an_uncatalogued_name() -> None:
    g, _ = _catalog()
    assert not g.visible(AuthPrincipal(user_id="u", allowed_catalogs=("t",)), ["t"])  # no known table `t`
    assert g.visible(AuthPrincipal(user_id="u", allowed_catalogs=("orders",)), ["orders"])  # control
