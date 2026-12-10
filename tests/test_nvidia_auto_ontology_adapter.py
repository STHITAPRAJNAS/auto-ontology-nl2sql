"""Tests for SQL Join-Probe Pruning, PPR Certification Weighting, OSI YAML Adapter & Semantic Abstention."""

from __future__ import annotations

import pytest
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    CanonicalMetric,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    EnterpriseOntologyGraph,
    HistoricalQueryEvent,
    OntologyCertStatus,
    OsiSemanticInterchangeAdapter,
    ProviderRegistry,
)


@pytest.mark.asyncio
async def test_empirical_join_probe_prunes_false_homonym_keys() -> None:
    duck = DuckDBAdapter(provider_id="dbx_probe")
    duck.execute_ddl(
        """
        CREATE TABLE dim_accounts (entity_id INT, account_name VARCHAR);
        INSERT INTO dim_accounts VALUES (1, 'Acme'), (2, 'Globex');

        CREATE TABLE fact_revenue (rev_id INT, entity_id INT, net_amount DOUBLE);
        INSERT INTO fact_revenue VALUES (10, 1, 5000.0), (11, 2, 7000.0);

        -- Unrelated HR facility badge table with homonym `entity_id` (0 data overlap -> pruned!)
        CREATE TABLE hr_badge_doors (door_pk INT, entity_id INT, building VARCHAR);
        INSERT INTO hr_badge_doors VALUES (1, 9001, 'HQ-North'), (2, 9002, 'HQ-South');
        """
    )
    duck.add_query_history(
        [
            HistoricalQueryEvent(
                query_id="q1",
                provider_id="dbx_probe",
                sql="SELECT SUM(net_amount) AS total_revenue FROM fact_revenue",
                is_certified_bi=True,
                execution_count=10,
            )
        ]
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)

    onto = await AutoOntologyInducer(reg, validate_joins_via_sql=True).induce()

    valid_edges = onto.find_edges_between("fact_revenue", "dim_accounts")
    assert len(valid_edges) == 1
    assert valid_edges[0].provenance == "sql_join_probed"
    assert valid_edges[0].cert_status == OntologyCertStatus.VERIFIED

    # False-positive homonym join `hr_badge_doors <-> dim_accounts` MUST be pruned!
    assert onto.find_edges_between("hr_badge_doors", "dim_accounts") == []


@pytest.mark.asyncio
async def test_ppr_certification_weights_osi_yaml_adapter_and_semantic_abstention() -> None:
    duck = DuckDBAdapter(provider_id="dbx_native")
    duck.execute_ddl(
        """
        CREATE TABLE dim_customers (customer_id INT, region_code VARCHAR);
        INSERT INTO dim_customers VALUES (1, 'EU_MEA');
        CREATE TABLE fact_orders_certified (order_id INT, customer_id INT, net_amount DOUBLE);
        INSERT INTO fact_orders_certified VALUES (100, 1, 2500.0);
        CREATE TABLE fact_orders_draft (order_id INT, customer_id INT, net_amount DOUBLE);
        INSERT INTO fact_orders_draft VALUES (100, 1, 9999.0);
        """
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()

    # Register competing CERTIFIED vs DRAFT metrics -> CERTIFIED (1.20x) outranks DRAFT (0.75x) in PPR!
    onto.upsert_metric(
        CanonicalMetric(
            metric_id="bookings_draft",
            display_name="Bookings Total",
            synonyms=["bookings"],
            canonical_sql_expr="SUM(net_amount)",
            source_assets=["fact_orders_draft"],
            cert_status=OntologyCertStatus.DRAFT,
        )
    )
    onto.upsert_metric(
        CanonicalMetric(
            metric_id="bookings_certified",
            display_name="Bookings Total",
            synonyms=["bookings"],
            canonical_sql_expr="SUM(net_amount)",
            source_assets=["fact_orders_certified"],
            cert_status=OntologyCertStatus.CERTIFIED,
        )
    )

    sub = onto.retrieve_subgraph(
        "What were total bookings?",
        principal=AuthPrincipal(user_id="analyst", allowed_catalogs=("*",)),
        max_tables=2,
    )
    assert sub.assets[0].asset_fqn == "fact_orders_certified"

    # Deprecating a term removes it cleanly from retrieval
    assert onto.certify_term("bookings_draft", OntologyCertStatus.DEPRECATED) is True
    assert all(m.metric_id != "bookings_draft" for m in onto.metrics)

    # OSI YAML boundary interchange roundtrip
    osi = OsiSemanticInterchangeAdapter(onto)
    yaml_payload = osi.export_yaml()
    fresh_onto = EnterpriseOntologyGraph()
    imported_counts = OsiSemanticInterchangeAdapter(fresh_onto).import_yaml(yaml_payload)
    assert imported_counts["tables_imported"] == 3
    assert imported_counts["metrics_imported"] == 1

    # Zero-overhead LLM `abstain_unanswerable` tool abstains cleanly on out-of-domain queries!
    engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm())
    abstained = await engine.ask(
        "What were our TikTok influencer ad impressions in Tokyo?",
        principal=AuthPrincipal(user_id="analyst", allowed_catalogs=("*",)),
    )
    assert abstained.execution_path == "unanswerable_abstained"
    assert abstained.sql == ""
    assert abstained.rows == []

    # Valid in-domain query executes cleanly in 1 pass with 0 extra latency!
    valid_resp = await engine.ask(
        "What were total bookings in EMEA?",
        principal=AuthPrincipal(user_id="analyst", allowed_catalogs=("*",)),
    )
    assert valid_resp.execution_path == "tier1_single_pass"
    assert valid_resp.rows == [{"net_revenue": 2500.0}]
