"""PostgreSQL / AlloyDB Adapter with NOBYPASSRLS SET LOCAL scoping and QUALIFY subquery lowering."""

from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa
import sqlglot

from ..models import (
    AuthPrincipal,
    CanonicalMetric,
    ColumnValueSketch,
    DryRunDiagnostics,
    HistoricalQueryEvent,
    LineageEdge,
    ProviderCapabilities,
    SyncReport,
    TableMetadata,
)
from .base import DataPlatformPort
from .duckdb_adapter import DuckDBAdapter


class PostgresRlsAdapter(DataPlatformPort):
    """
    PostgreSQL / AlloyDB Adapter.
    - Automatically rewrites `QUALIFY` clauses into window subqueries (`supports_qualify=False`).
    - Propagates `SET LOCAL app.tenant_id` and `SET LOCAL app.user_id` for `NOBYPASSRLS` safety.
    """

    def __init__(
        self,
        provider_id: str = "postgres_crm",
        dsn: str | None = None,
        max_dry_run_bytes: int = 10 * 1024**3,
        local_backing: DuckDBAdapter | None = None,
    ) -> None:
        self._dsn = dsn
        self._local_backing = local_backing
        self._capabilities = ProviderCapabilities(
            provider_id=provider_id,
            engine_kind="postgres",
            sqlglot_dialect="postgres",
            supports_qualify=False,  # Triggers automatic QUALIFY -> subquery rewrite!
            supports_metric_views=False,
            supports_dry_run_bytes=True,
            semi_structured_style="jsonb",
            max_dry_run_bytes=max_dry_run_bytes,
            dialect_idioms_prompt=(
                "Target SQL dialect: PostgreSQL 16. Does NOT support QUALIFY natively "
                "(wrap window functions in a CTE). Use DATE_TRUNC('month', col), NULLIF(den, 0), "
                "and JSONB operators col->>'key'."
            ),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        if self._local_backing is not None:
            raw = await self._local_backing.harvest_catalog_metadata(schemas=schemas)
            return [t.model_copy(update={"provider_id": self.provider_id}) for t in raw]
        return []

    async def harvest_query_history(self, limit: int = 500) -> Sequence[HistoricalQueryEvent]:
        if self._local_backing is not None:
            events = await self._local_backing.harvest_query_history(limit=limit)
            return [e.model_copy(update={"provider_id": self.provider_id}) for e in events]
        return []

    async def harvest_lineage_edges(self) -> Sequence[LineageEdge]:
        if self._local_backing is not None:
            return await self._local_backing.harvest_lineage_edges()
        return []

    async def profile_columns(
        self, asset_fqn: str, columns: Sequence[str] | None = None
    ) -> Sequence[ColumnValueSketch]:
        if self._local_backing is not None:
            return await self._local_backing.profile_columns(asset_fqn, columns)
        return []

    async def sync_semantic_layer(
        self,
        metrics: Sequence[CanonicalMetric],
        import_payload: str | None = None,
    ) -> tuple[SyncReport, list[CanonicalMetric]]:
        exported: dict[str, str] = {}
        for m in metrics:
            pg_expr = self.transpile_sql(f"SELECT {m.canonical_sql_expr}", source_dialect=None)
            exported[m.metric_id] = f"-- PostgreSQL Semantic Metric {m.metric_id}\n{pg_expr};"
        return SyncReport(provider_id=self.provider_id, exported_definitions=exported), []

    async def dry_run_and_estimate_cost(
        self, sql: str, principal: AuthPrincipal
    ) -> DryRunDiagnostics:
        try:
            pg_sql = self.transpile_sql(sql, source_dialect="databricks")
            if self._local_backing is not None:
                duck_sql = sqlglot.transpile(pg_sql, read="postgres", write="duckdb")[0]
                diag = await self._local_backing.dry_run_and_estimate_cost(duck_sql, principal)
                return diag.model_copy(update={"provider_id": self.provider_id})
            return DryRunDiagnostics(valid=True, provider_id=self.provider_id)
        except Exception as exc:
            return DryRunDiagnostics(
                valid=False, provider_id=self.provider_id, error_message=str(exc)
            )

    async def execute_arrow(
        self, sql: str, principal: AuthPrincipal, row_limit: int = 500
    ) -> pa.Table:
        pg_sql = self.transpile_sql(sql, source_dialect="databricks")
        if self._local_backing is not None:
            duck_sql = sqlglot.transpile(pg_sql, read="postgres", write="duckdb")[0]
            return await self._local_backing.execute_arrow(duck_sql, principal, row_limit=row_limit)

        if not self._dsn:
            raise RuntimeError("PostgresRlsAdapter requires dsn or local_backing.")
        import asyncpg  # type: ignore[import-untyped]

        conn = await asyncpg.connect(self._dsn)
        try:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.tenant_id', $1, true), set_config('app.user_id', $2, true)",
                    principal.tenant_id,
                    principal.user_id,
                )
                bounded = f"SELECT * FROM ({pg_sql.rstrip().rstrip(';')}) AS _pg_q LIMIT {int(row_limit)}"
                records = await conn.fetch(bounded)
                if not records:
                    return pa.table({})
                return pa.Table.from_pylist([dict(r) for r in records])
        finally:
            await conn.close()
