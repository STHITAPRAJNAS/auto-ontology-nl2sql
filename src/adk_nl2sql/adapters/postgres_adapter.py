"""PostgreSQL / AlloyDB Adapter with NOBYPASSRLS SET LOCAL scoping and QUALIFY subquery lowering."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pyarrow as pa

from ..identifiers import Defaults, engine_fqn, split_name
from ..models import (
    SYSTEM_PRINCIPAL,
    AuthPrincipal,
    CanonicalMetric,
    ColumnMetadata,
    ColumnValueSketch,
    DryRunDiagnostics,
    HistoricalQueryEvent,
    LineageEdge,
    ProviderCapabilities,
    SyncReport,
    TableMetadata,
)
from .base import DataPlatformPort
from .duckdb_adapter import (
    MIN_ROWS_FOR_UNIQUE_INFERENCE,
    DuckDBAdapter,
    apply_row_limit,
    quote_ident,
)

_SETTING_KEY_RE = re.compile(r"[^a-z0-9_]")


class PostgresRlsAdapter(DataPlatformPort):
    """
    PostgreSQL / AlloyDB Adapter.
    - Automatically rewrites `QUALIFY` clauses into window subqueries (`supports_qualify=False`).
    - Runs every query in a READ ONLY transaction that first sets transaction-local session
      settings `app.tenant_id`, `app.user_id` and `app.<key>` for each
      `principal.row_filter_attributes` entry, so RLS policies on a NOBYPASSRLS role such as
      `USING (region = current_setting('app.region', true))` scope rows to the caller.
    """

    def __init__(
        self,
        provider_id: str = "postgres_crm",
        dsn: str | None = None,
        max_dry_run_bytes: int = 10 * 1024**3,
        local_backing: DuckDBAdapter | None = None,
        schemas: Sequence[str] = ("public",),
        min_rows_for_unique_inference: int = MIN_ROWS_FOR_UNIQUE_INFERENCE,
    ) -> None:
        self._dsn = dsn
        self._local_backing = local_backing
        self._schemas = list(schemas)
        self._min_rows_for_unique = min_rows_for_unique_inference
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

    @property
    def local_backing(self) -> DataPlatformPort | None:
        return self._local_backing

    def default_qualifiers(self) -> Defaults | None:
        """The DSN connection's current database and schema (asked once; the backing's in local
        mode); None if it cannot be asked."""
        if self._local_backing is not None:
            return self._local_backing.default_qualifiers()
        if not hasattr(self, "_defaults"):
            async def ask() -> Defaults:
                conn = await asyncpg.connect(self._dsn, timeout=10)
                try:
                    row = await conn.fetchrow("SELECT current_database(), current_schema()")
                    return tuple(None if p is None else engine_fqn([p], "postgres") for p in row)
                finally:
                    await conn.close()
            import asyncpg  # type: ignore[import-untyped]

            try:  # sync callers (the name match) may run inside an event loop: ask from a thread
                with ThreadPoolExecutor(1) as pool:
                    self._defaults = pool.submit(asyncio.run, ask()).result() if self._dsn else None
            except Exception:
                self._defaults = None
        return self._defaults

    async def _connect(self) -> Any:
        if not self._dsn:
            raise RuntimeError("PostgresRlsAdapter requires dsn or local_backing.")
        import asyncpg  # type: ignore[import-untyped]

        return await asyncpg.connect(self._dsn)

    # --- Plane 1: catalog harvesting & profiling ---

    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        if self._local_backing is not None:
            raw = await self._local_backing.harvest_catalog_metadata(schemas=schemas)
            return [t.model_copy(update={"provider_id": self.provider_id}) for t in raw]

        target_schemas = list(schemas or self._schemas)
        conn = await self._connect()
        try:
            tables = await conn.fetch(
                """
                SELECT table_schema, table_name, table_type
                FROM information_schema.tables
                WHERE table_schema = ANY($1::text[])
                ORDER BY table_schema, table_name
                """,
                target_schemas,
            )
            # Single-column PK/FK constraints; composite FKs are skipped (not single-column edges).
            cons = await conn.fetch(
                """
                SELECT n.nspname AS schema_name, c.relname AS table_name,
                       con.contype::text AS contype,
                       ARRAY(SELECT a.attname FROM unnest(con.conkey) WITH ORDINALITY k(attnum, i)
                             JOIN pg_attribute a ON a.attrelid = con.conrelid
                              AND a.attnum = k.attnum ORDER BY k.i) AS cols,
                       rn.nspname AS ref_schema, rc.relname AS ref_table,
                       ARRAY(SELECT a.attname FROM unnest(con.confkey) WITH ORDINALITY k(attnum, i)
                             JOIN pg_attribute a ON a.attrelid = con.confrelid
                              AND a.attnum = k.attnum ORDER BY k.i) AS ref_cols
                FROM pg_constraint con
                JOIN pg_class c ON c.oid = con.conrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                LEFT JOIN pg_class rc ON rc.oid = con.confrelid
                LEFT JOIN pg_namespace rn ON rn.oid = rc.relnamespace
                WHERE con.contype IN ('p', 'f') AND n.nspname = ANY($1::text[])
                """,
                target_schemas,
            )
            pks: dict[tuple[str, str], list[str]] = {}
            fks: dict[tuple[str, str], dict[str, str]] = {}
            for r in cons:
                key = (r["schema_name"], r["table_name"])
                if r["contype"] == "p":
                    pks[key] = list(r["cols"])
                elif len(r["cols"]) == 1 and len(r["ref_cols"]) == 1:
                    ref = f"{engine_fqn((r['ref_schema'], r['ref_table']), 'postgres')}.{r['ref_cols'][0]}"
                    fks.setdefault(key, {})[r["cols"][0]] = ref

            results: list[TableMetadata] = []
            for t in tables:
                schema_name, table_name = t["table_schema"], t["table_name"]
                cols = await conn.fetch(
                    """
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_schema = $1 AND table_name = $2
                    ORDER BY ordinal_position
                    """,
                    schema_name,
                    table_name,
                )
                pk_cols = {c.lower() for c in pks.get((schema_name, table_name), [])}
                fk_map = fks.get((schema_name, table_name), {})
                # shortcut: exact COUNT(*) per table; switch to pg_class.reltuples for big catalogs
                row_cnt = await conn.fetchval(
                    f"SELECT COUNT(*) FROM {quote_ident(schema_name)}.{quote_ident(table_name)}"
                )
                results.append(
                    TableMetadata(
                        provider_id=self.provider_id,
                        asset_fqn=engine_fqn((schema_name, table_name), "postgres"),
                        asset_type="view" if "VIEW" in t["table_type"].upper() else "table",
                        columns=[
                            ColumnMetadata(
                                name=c["column_name"],
                                data_type=c["data_type"],
                                nullable=c["is_nullable"] == "YES",
                                is_primary_key=c["column_name"].lower() in pk_cols,
                                foreign_key_target=fk_map.get(c["column_name"]),
                            )
                            for c in cols
                        ],
                        row_count_estimate=int(row_cnt or 0),
                    )
                )
            return results
        finally:
            await conn.close()

    async def harvest_query_history(self, limit: int = 500) -> Sequence[HistoricalQueryEvent]:
        if self._local_backing is not None:
            events = await self._local_backing.harvest_query_history(limit=limit)
            return [e.model_copy(update={"provider_id": self.provider_id}) for e in events]
        return []  # pg_stat_statements mining not implemented

    async def harvest_lineage_edges(self) -> Sequence[LineageEdge]:
        if self._local_backing is not None:
            return await self._local_backing.harvest_lineage_edges()
        return []

    async def profile_columns(
        self, asset_fqn: str, columns: Sequence[str] | None = None
    ) -> Sequence[ColumnValueSketch]:
        if self._local_backing is not None:
            return await self._local_backing.profile_columns(asset_fqn, columns)

        # The harvested name: a quoted part keeps its case (`engine_fqn`).
        *schema, table_name = [t for t, _ in split_name(asset_fqn)]
        schema_name = schema[-1] if schema else self._schemas[0]
        qtbl = f"{quote_ident(schema_name)}.{quote_ident(table_name)}"
        target = {c.lower() for c in columns} if columns else None
        conn = await self._connect()
        try:
            async with conn.transaction(readonly=True):
                await self._begin_scoped(conn, SYSTEM_PRINCIPAL)
                col_rows = await conn.fetch(
                    """
                    SELECT column_name, data_type FROM information_schema.columns
                    WHERE table_schema = $1 AND table_name = $2 ORDER BY ordinal_position
                    """,
                    schema_name,
                    table_name,
                )
                total = int(await conn.fetchval(f"SELECT COUNT(*) FROM {qtbl}") or 0)
                sketches: list[ColumnValueSketch] = []
                for c in col_rows:
                    name, dtype = c["column_name"], c["data_type"]
                    if target and name.lower() not in target:
                        continue
                    q = quote_ident(name)
                    is_text = any(t in dtype.lower() for t in ("char", "text"))
                    orderable = dtype.lower() not in ("json", "jsonb", "boolean", "bytea")
                    minmax = f"MIN({q})::text, MAX({q})::text" if orderable else "NULL, NULL"
                    stats = await conn.fetchrow(
                        f"SELECT COUNT(DISTINCT {q}), COUNT(*) - COUNT({q}), {minmax} FROM {qtbl}"
                    )
                    ndv, nulls = int(stats[0] or 0), int(stats[1] or 0)
                    top: list[str] = []
                    if is_text and 0 < ndv <= 250:
                        vals = await conn.fetch(
                            f"SELECT {q}::text AS v FROM {qtbl} WHERE {q} IS NOT NULL "
                            f"GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 40"
                        )
                        top = [v["v"] for v in vals]
                    sketches.append(
                        ColumnValueSketch(
                            asset_fqn=asset_fqn,
                            column_name=name,
                            approx_distinct=ndv,
                            total_rows=total,
                            null_ratio=(nulls / total) if total else 0.0,
                            top_values=top,
                            min_value=stats[2],
                            max_value=stats[3],
                            is_unique_key_candidate=(
                                total >= self._min_rows_for_unique and ndv == total and nulls == 0
                            ),
                        )
                    )
                return sketches
        finally:
            await conn.close()

    async def sync_semantic_layer(
        self,
        metrics: Sequence[CanonicalMetric],
        import_payload: str | None = None,
    ) -> tuple[SyncReport, list[CanonicalMetric]]:
        exported: dict[str, str] = {}
        for m in metrics:
            pg_expr = self.transpile_sql(f"SELECT {m.canonical_sql_expr}", source_dialect=m.sql_dialect)
            exported[m.metric_id] = f"-- PostgreSQL Semantic Metric {m.metric_id}\n{pg_expr};"
        return SyncReport(provider_id=self.provider_id, exported_definitions=exported), []

    # --- Plane 2: execution ---

    async def _begin_scoped(self, conn: Any, principal: AuthPrincipal) -> None:
        """Sets transaction-local RLS settings; must run inside the query's transaction."""
        settings = {"app.tenant_id": principal.tenant_id, "app.user_id": principal.user_id}
        for key, val in principal.row_filter_attributes.items():
            settings[f"app.{_SETTING_KEY_RE.sub('_', key.lower())}"] = str(val)
        for name, val in settings.items():
            await conn.execute("SELECT set_config($1, $2, true)", name, val)

    async def dry_run_and_estimate_cost(
        self, sql: str, principal: AuthPrincipal
    ) -> DryRunDiagnostics:
        try:
            self.check_engine_sql(sql, principal)  # engine text (`engine_sql`), run unchanged
            if self._local_backing is not None:
                diag = await self._local_backing.dry_run_and_estimate_cost(sql, principal)
                return diag.model_copy(update={"provider_id": self.provider_id})
            conn = await self._connect()
            try:
                async with conn.transaction(readonly=True):
                    await self._begin_scoped(conn, principal)
                    raw = await conn.fetchval(f"EXPLAIN (FORMAT JSON) {sql}")
            finally:
                await conn.close()
            plan = (json.loads(raw) if isinstance(raw, str) else raw)[0]["Plan"]
            est_rows = int(plan.get("Plan Rows", 0))
            est_bytes = est_rows * int(plan.get("Plan Width", 0) or 1)
            return DryRunDiagnostics(
                valid=est_bytes <= self.capabilities.max_dry_run_bytes,
                provider_id=self.provider_id,
                estimated_bytes=est_bytes,
                estimated_rows=est_rows,
                error_message=(
                    None
                    if est_bytes <= self.capabilities.max_dry_run_bytes
                    else f"Estimated scan ({est_bytes} B) exceeds max_dry_run_bytes."
                ),
            )
        except Exception as exc:
            return DryRunDiagnostics(
                valid=False, provider_id=self.provider_id, error_message=str(exc)
            )

    async def execute_arrow(
        self, sql: str, principal: AuthPrincipal, row_limit: int | None = 500
    ) -> pa.Table:
        """Runs Postgres SQL as the principal (READ ONLY txn + RLS settings). Results over
        `row_limit` are flagged truncated (`is_truncated`), never cut silently."""
        self.check_engine_sql(sql, principal)  # engine text (`engine_sql`), run unchanged
        if self._local_backing is not None:
            return await self._local_backing.execute_arrow(sql, principal, row_limit=row_limit)

        bounded = sql.rstrip().rstrip(";")
        if row_limit is not None:
            bounded = f"SELECT * FROM ({bounded}) AS _pg_q LIMIT {int(row_limit) + 1}"
        conn = await self._connect()
        try:
            async with conn.transaction(readonly=True):
                await self._begin_scoped(conn, principal)
                stmt = await conn.prepare(bounded)
                records = await stmt.fetch()
                names = [a.name for a in stmt.get_attributes()]
        finally:
            await conn.close()
        # from_arrays keeps duplicate column names (e.g. SELECT a.name, b.name)
        arrays = [pa.array([r[i] for r in records]) for i in range(len(names))]
        tbl = pa.Table.from_arrays(arrays, names=names)
        return apply_row_limit(tbl, row_limit)
