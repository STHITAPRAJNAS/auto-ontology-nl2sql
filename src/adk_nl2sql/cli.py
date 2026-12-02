"""Command-line interface for Enterprise Auto-Ontology & Self-Learning NL2SQL."""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from .adapters import DuckDBAdapter, ProviderRegistry
from .agents import EnterpriseNL2SQLAgentEngine
from .ontology import AutoOntologyInducer
from .server import create_app


async def _run_quick_demo() -> None:
    duck = DuckDBAdapter(provider_id="duckdb_demo")
    duck.execute_ddl(
        """
        CREATE TABLE dim_customers (customer_id INT, name VARCHAR, region_code VARCHAR, segment VARCHAR);
        INSERT INTO dim_customers VALUES
            (1, 'Acme Global', 'EU_MEA', 'ENT'),
            (2, 'Northwind Corp', 'NA', 'ENT'),
            (3, 'Solstice GmbH', 'EU_DACH', 'MM');
        CREATE TABLE fact_orders (order_id INT, customer_id INT, order_date DATE, net_amount DOUBLE, is_deleted BOOLEAN);
        INSERT INTO fact_orders VALUES
            (101, 1, '2026-02-10', 120000.0, FALSE),
            (102, 2, '2026-03-15', 250000.0, FALSE),
            (103, 1, '2026-04-01', 999999.0, TRUE),
            (104, 3, '2026-05-20', 85000.0, FALSE);
        """
    )
    registry = ProviderRegistry()
    registry.register(duck, is_default=True)
    ontology = await AutoOntologyInducer(registry).induce()
    engine = EnterpriseNL2SQLAgentEngine(registry=registry, ontology=ontology)
    resp = await engine.ask("What was net revenue in EMEA in 2026?")
    print(json.dumps(resp.model_dump(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="adk-nl2sql")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run a self-contained Auto-Ontology + ADK NL2SQL demo.")
    serve_p = sub.add_parser("serve", help="Start the FastAPI NL2SQL server.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8090)

    args = parser.parse_args()
    if args.cmd == "demo":
        asyncio.run(_run_quick_demo())
    elif args.cmd == "serve":
        registry = ProviderRegistry()
        registry.register(DuckDBAdapter(), is_default=True)
        ontology = asyncio.run(AutoOntologyInducer(registry).induce())
        engine = EnterpriseNL2SQLAgentEngine(registry=registry, ontology=ontology)
        uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
