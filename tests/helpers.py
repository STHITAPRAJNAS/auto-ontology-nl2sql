"""Shared by the feature test files: the test Postgres (DSN only), unique per-run names, a
stale-object sweep, and an engine over adapters harvested as the server harvests them."""

from __future__ import annotations

import socket
import time
import uuid

import pytest
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, ProviderRegistry
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.models import PhysicalAssetNode
from adk_nl2sql.ontology.graph import EnterpriseOntologyGraph
from adk_nl2sql.operations import NL2SQLOperations, OperationError

HOST, PORT = "localhost", 5435
ADMIN = f"postgresql://nl2sql:nl2sql_local@{HOST}:{PORT}/warehouse"
READER = f"postgresql://nl2sql_reader:reader_local@{HOST}:{PORT}/warehouse"
RUN = uuid.uuid4().hex[:8]  # unique schema names per run: parallel runs share the database


def _pg_up() -> bool:
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


async def _drop_stale_tables(c, prefix: str, max_age_s: int = 3600) -> None:
    """`_drop_stale_schemas` for `public.<prefix>_<epoch>_...` twin tables."""
    for (name,) in await c.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename LIKE $1",
                                 prefix + r"\_%"):
        stamp = name.split("_")[1]
        if stamp.isdigit() and int(stamp) < time.time() - max_age_s:
            await c.execute(f'DROP TABLE IF EXISTS public."{name}"')


async def _drop_stale_schemas(c, prefix: str, max_age_s: int = 3600) -> None:
    """Drop `<prefix>_<epoch>_...` schemas over an hour old: left by a run that was killed before
    its `finally` (a timeout), never by a run still going."""
    for (name,) in await c.fetch("SELECT nspname FROM pg_namespace WHERE nspname LIKE $1", prefix + r"\_%"):
        stamp = name.split("_")[1]
        if stamp.isdigit() and int(stamp) < time.time() - max_age_s:
            await c.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


ALL = AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=("*",))
pg_only = pytest.mark.skipif(not _pg_up(), reason=f"postgres on {HOST}:{PORT} not reachable")


async def _ops(*adapters) -> NL2SQLOperations:
    reg = ProviderRegistry()
    for i, a in enumerate(adapters):
        reg.register(a, is_default=i == 0)
    onto = await AutoOntologyInducer(reg).induce()
    return NL2SQLOperations(EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto,
                                                        model=OntologyAwareDeterministicLlm()))


async def _run(ops: NL2SQLOperations, grant: tuple[str, ...], sql: str):
    try:
        return await ops._run_checked_sql(AuthPrincipal(user_id="n", tenant_id="t", allowed_catalogs=grant), sql)
    except OperationError as exc:
        return f"BLOCKED: {exc}"


def _catalog() -> tuple[EnterpriseOntologyGraph, dict[str, str]]:
    dialects = {"sf": "snowflake", "db": "databricks", "pg": "postgres", "dk": "duckdb"}
    g = EnterpriseOntologyGraph()
    for fqn, pid in [("DB2.PUBLIC.T", "sf"), ("cat2.sch.t", "db"), ("crm.sales", "pg"), ("orders", "dk")]:
        g.upsert_asset(PhysicalAssetNode(asset_fqn=fqn, provider_id=pid))
    g.provider_dialect = dialects.__getitem__
    g.provider_defaults = {"dk": ("memory", "main"), "pg": ("warehouse", "public"), "db": ("cat2", None),
                           "sf": ("DB2", None)}.get  # what each engine completes a short name with
    return g, dialects
