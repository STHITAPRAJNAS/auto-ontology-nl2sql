"""Postgres write-through for steward governance: glossary terms, governed metrics (catalog-wide,
tenant '*'), and per-tenant instructions and benchmarks. One table, keyed by tenant, so one tenant's
rows can never be read or overwritten through another tenant's key.

shortcut: loads at startup and on refresh only; add LISTEN/NOTIFY when running multiple instances.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from .identifiers import asset_key
from .models import BusinessConcept, CanonicalMetric

if TYPE_CHECKING:
    from .agents.runtime import EnterpriseNL2SQLAgentEngine

log = logging.getLogger(__name__)

CATALOG_WIDE = "*"

_DDL = """
CREATE TABLE IF NOT EXISTS nl2sql_governance (
    tenant_id  TEXT NOT NULL,
    kind       TEXT NOT NULL,
    item_id    TEXT NOT NULL,
    body       JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, kind, item_id)
)
"""


class GovernanceStore:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    @classmethod
    async def attach(cls, engine: EnterpriseNL2SQLAgentEngine, dsn: str) -> GovernanceStore:
        """Open the pool, create the table, load every row into `engine`, and wire it up."""
        import asyncpg

        store = cls(await asyncpg.create_pool(dsn, min_size=1, max_size=4))
        async with store._pool.acquire() as conn:
            await conn.execute(_DDL)
        await store.load_into(engine)
        engine.governance = store
        return store

    async def put(self, tenant_id: str, kind: str, item_id: str, body: Any) -> None:
        await self._pool.execute(
            "INSERT INTO nl2sql_governance (tenant_id, kind, item_id, body) "
            "VALUES ($1, $2, $3, $4::jsonb) ON CONFLICT (tenant_id, kind, item_id) "
            "DO UPDATE SET body = EXCLUDED.body, updated_at = now()",
            tenant_id, kind, item_id, json.dumps(body),
        )

    async def delete(self, tenant_id: str, kind: str, item_id: str) -> None:
        await self._pool.execute(
            "DELETE FROM nl2sql_governance WHERE tenant_id = $1 AND kind = $2 AND item_id = $3",
            tenant_id, kind, item_id,
        )

    async def rows(self) -> list[tuple[str, str, str, Any]]:
        recs = await self._pool.fetch(
            "SELECT tenant_id, kind, item_id, body::text AS body FROM nl2sql_governance"
        )
        return [(r["tenant_id"], r["kind"], r["item_id"], json.loads(r["body"])) for r in recs]

    async def load_into(self, engine: EnterpriseNL2SQLAgentEngine) -> None:
        apply_rows(engine, await self.rows())

    async def close(self) -> None:
        await self._pool.close()


def apply_rows(engine: EnterpriseNL2SQLAgentEngine, rows: list[tuple[str, str, str, Any]]) -> None:
    """Put persisted rows into the engine. Terms and metrics whose tables are not in this catalog
    are left alone, so a stale row cannot plant a table the catalog lacks."""
    onto = engine.ontology
    known = set(onto.assets)  # `asset_key`s
    for tenant, kind, item_id, body in rows:
        if kind == "term":
            term = BusinessConcept.model_validate(body)
            if missing := [a for a in term.tables() if asset_key(a) not in known]:
                log.warning("governance restore: term %r skipped, tables not in the catalog: %s", item_id, missing)
            else:
                onto.upsert_concept(term)
        elif kind == "metric":
            metric = CanonicalMetric.model_validate(body)
            if missing := [a for a in metric.source_assets if asset_key(a) not in known]:
                log.warning("governance restore: metric %r skipped, tables not in the catalog: %s", item_id, missing)
            else:
                onto.upsert_metric(metric)
        elif kind == "instructions":
            engine.tenant_instructions[tenant] = list(body)
        elif kind == "benchmark":
            engine.tenant_benchmarks.setdefault(tenant, {})[item_id] = body
        elif kind == "synonym":
            fqn = body.get("asset_fqn", "")
            if asset_key(fqn) not in known:
                log.warning("governance restore: synonym %r skipped, table not in catalog: %s", item_id, fqn)
            else:
                onto.add_value_synonym(body["alias"], fqn, body["column"], body["value"])
