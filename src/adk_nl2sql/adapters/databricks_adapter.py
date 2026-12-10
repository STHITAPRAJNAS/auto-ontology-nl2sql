"""Databricks Unity Catalog Adapter with OBO Statement Execution, System Tables & Metric Views bi-sync."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from typing import Any

import httpx
import pyarrow as pa
import yaml

from ..identifiers import Defaults, engine_fqn
from ..models import (
    SYSTEM_PRINCIPAL,
    AssetTier,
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
from ..ontology.ast_linter import canonical_sql, render_sql
from .base import DataPlatformPort
from .duckdb_adapter import DuckDBAdapter, apply_row_limit

_DBX_ARROW_TYPES = {
    "BOOLEAN": pa.bool_(), "BYTE": pa.int8(), "SHORT": pa.int16(), "INT": pa.int32(), "LONG": pa.int64(),
    "FLOAT": pa.float32(), "DOUBLE": pa.float64(), "DATE": pa.date32(),
    "TIMESTAMP": pa.timestamp("us", tz="UTC"), "TIMESTAMP_NTZ": pa.timestamp("us"),
}

_BYTES_RE = re.compile(r"sizeInBytes\s*=\s*([0-9.]+)\s*([KMGT]?i?B)", re.IGNORECASE)


class DatabricksUnityAdapter(DataPlatformPort):
    """
    Production Databricks Unity Catalog Adapter.
    - Online mode: Calls `/api/2.0/sql/statements` on a Serverless/Pro SQL Warehouse using the
      caller's OBO OAuth token (preserving Unity Catalog Row Filters & Column Masks).
    - Local/Test mode: Accepts real Databricks Spark SQL, transpiles via `sqlglot(read='databricks')`,
      and executes against an isolated DuckDB backing warehouse for zero-DBU offline verification.
    """

    def __init__(
        self,
        provider_id: str = "databricks_lakehouse",
        workspace_url: str | None = None,
        warehouse_id: str | None = None,
        default_catalog: str = "main",
        service_token: str | None = None,
        max_dry_run_bytes: int = 50 * 1024**3,
        local_backing: DuckDBAdapter | None = None,
        catalogs: Sequence[str] | None = None,
        statement_timeout_s: float = 600.0,
    ) -> None:
        self._workspace_url = workspace_url.rstrip("/") if workspace_url else None
        self._warehouse_id = warehouse_id
        self._default_catalog = default_catalog
        self._catalogs = list(catalogs or [default_catalog])
        self._statement_timeout_s = statement_timeout_s
        self._service_token = service_token
        self._local_backing = local_backing
        self._capabilities = ProviderCapabilities(
            provider_id=provider_id,
            engine_kind="databricks",
            sqlglot_dialect="databricks",
            supports_qualify=True,
            supports_metric_views=True,
            supports_dry_run_bytes=True,
            semi_structured_style="dot_explode",
            max_dry_run_bytes=max_dry_run_bytes,
            dialect_idioms_prompt=(
                "Target SQL dialect: Databricks Spark SQL (Unity Catalog). "
                "Prefer TRY_DIVIDE(num, den), DATE_TRUNC('month', col), QUALIFY ROW_NUMBER() OVER (...), "
                "and Unity Catalog Metric Views via MEASURE(metric_col) when querying metric_view assets."
            ),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def local_backing(self) -> DataPlatformPort | None:
        return self._local_backing

    def default_qualifiers(self) -> Defaults:
        # Every statement runs in `default_catalog`; the schema is the session's, not known here
        # (in local mode: the backing's).
        return engine_fqn([self._default_catalog], "databricks"), (self._local_backing.default_qualifiers()[1] if self._local_backing else None)

    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        if self._local_backing is not None:
            raw = await self._local_backing.harvest_catalog_metadata(schemas=schemas)
            return [t.model_copy(update={"provider_id": self.provider_id}) for t in raw]

        schema_clause = ""
        if schemas:
            quoted = ", ".join("'" + s.replace("'", "''") + "'" for s in schemas)
            schema_clause = f"AND t.table_schema IN ({quoted})"
        grouped: dict[str, TableMetadata] = {}
        for catalog in self._catalogs:
            await self._harvest_one_catalog(catalog, schema_clause, grouped)
        return list(grouped.values())

    async def _harvest_one_catalog(
        self, catalog: str, schema_clause: str, grouped: dict[str, TableMetadata]
    ) -> None:
        cat = "`" + catalog.replace("`", "``") + "`"
        sql = f"""
            SELECT
                t.table_catalog,
                t.table_schema,
                t.table_name,
                t.table_type,
                COALESCE(t.comment, '') AS table_comment,
                c.column_name,
                c.full_data_type,
                c.is_nullable,
                COALESCE(c.comment, '') AS col_comment,
                c.partition_index
            FROM {cat}.information_schema.tables t
            JOIN {cat}.information_schema.columns c
              ON t.table_catalog = c.table_catalog
             AND t.table_schema = c.table_schema
             AND t.table_name = c.table_name
            WHERE t.table_schema != 'information_schema'
            {schema_clause}
            ORDER BY t.table_catalog, t.table_schema, t.table_name, c.ordinal_position
        """
        tbl = await self._execute_statement_rest(sql, SYSTEM_PRINCIPAL)
        for row in tbl.to_pylist():
            fqn = engine_fqn((row["table_catalog"], row["table_schema"], row["table_name"]), "databricks")
            if fqn not in grouped:
                ttype = str(row["table_type"]).upper()
                grouped[fqn] = TableMetadata(
                    provider_id=self.provider_id,
                    asset_fqn=fqn,
                    asset_type="metric_view" if "METRIC" in ttype else ("view" if "VIEW" in ttype else "table"),
                    tier=AssetTier.METRIC_VIEW if "METRIC" in ttype else AssetTier.GOLD,
                    comment=row["table_comment"],
                )
            grouped[fqn].columns.append(
                ColumnMetadata(
                    name=row["column_name"],
                    data_type=row["full_data_type"],
                    nullable=(row["is_nullable"] == "YES"),
                    comment=row["col_comment"],
                    is_partition_col=(row.get("partition_index") is not None),
                )
            )

    async def harvest_query_history(self, limit: int = 500) -> Sequence[HistoricalQueryEvent]:
        if self._local_backing is not None:
            events = await self._local_backing.harvest_query_history(limit=limit)
            return [e.model_copy(update={"provider_id": self.provider_id}) for e in events]

        sql = f"""
            SELECT
                statement_id,
                statement_text,
                executed_by,
                query_source_type,
                total_duration_ms
            FROM system.query.history
            WHERE execution_status = 'FINISHED'
              AND statement_type = 'SELECT'
            ORDER BY start_time DESC
            LIMIT {int(limit)}
        """
        tbl = await self._execute_statement_rest(sql, SYSTEM_PRINCIPAL)
        return [
            HistoricalQueryEvent(
                query_id=str(r["statement_id"]),
                provider_id=self.provider_id,
                sql=str(r["statement_text"]),
                executed_by=str(r.get("executed_by") or "analyst"),
                is_certified_bi=("DASHBOARD" in str(r.get("query_source_type") or "").upper()),
                duration_ms=float(r.get("total_duration_ms") or 0.0),
            )
            for r in tbl.to_pylist()
        ]

    async def harvest_lineage_edges(self) -> Sequence[LineageEdge]:
        if self._local_backing is not None:
            return await self._local_backing.harvest_lineage_edges()

        sql = """
            SELECT DISTINCT source_table_full_name, target_table_full_name
            FROM system.access.table_lineage
            WHERE source_table_full_name IS NOT NULL
              AND target_table_full_name IS NOT NULL
            LIMIT 200000
        """
        tbl = await self._execute_statement_rest(sql, SYSTEM_PRINCIPAL)
        return [
            LineageEdge(
                upstream_fqn=str(r["source_table_full_name"]),
                downstream_fqn=str(r["target_table_full_name"]),
            )
            for r in tbl.to_pylist()
        ]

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
        """Bi-directional Unity Catalog Metric Views YAML (version 0.1) export and import."""
        exported: dict[str, str] = {}
        by_source: dict[str, list[CanonicalMetric]] = {}
        for m in metrics:
            if not m.source_assets:
                raise ValueError(f"Metric {m.metric_id!r} has no source asset; cannot export it.")
            src = m.source_assets[0]
            by_source.setdefault(src, []).append(m)

        for src_asset, group in by_source.items():
            all_filters = sorted({render_sql(flt, m.sql_dialect, "databricks") for m in group for flt in m.required_filters})
            all_dims = sorted({dim for m in group for dim in m.default_grain})
            uc_metric_view_doc: dict[str, Any] = {
                "version": 0.1,
                "source": src_asset,
                "dimensions": [{"name": d.split(".")[-1], "expr": d} for d in all_dims],
                "measures": [
                    {
                        "name": m.metric_id,
                        "expr": render_sql(m.canonical_sql_expr, m.sql_dialect, "databricks"),
                        "comment": m.description or m.display_name,
                    }
                    for m in group
                ],
            }
            if all_filters:
                uc_metric_view_doc["filter"] = " AND ".join(all_filters)
            view_name = f"{src_asset}_metric_view"
            exported[view_name] = yaml.safe_dump(uc_metric_view_doc, sort_keys=False)

        imported: list[CanonicalMetric] = []
        if import_payload:
            doc = yaml.safe_load(import_payload) or {}
            src = str(doc.get("source") or "")
            flt = [canonical_sql(str(doc["filter"]), "databricks")] if doc.get("filter") else []
            dims = [str(d.get("expr") or d.get("name")) for d in doc.get("dimensions", [])]
            for msr in doc.get("measures", []):
                expr_str = str(msr["expr"])
                canonical_expr = canonical_sql(expr_str, "databricks")
                imported.append(
                    CanonicalMetric(
                        metric_id=str(msr["name"]),
                        display_name=str(msr.get("comment") or msr["name"]),
                        description=str(msr.get("comment") or ""),
                        canonical_sql_expr=canonical_expr,
                        source_assets=[src] if src else [],
                        required_filters=flt,
                        default_grain=dims,
                        sql_dialect="databricks",
                    )
                )

        return SyncReport(
            provider_id=self.provider_id,
            exported_definitions=exported,
            imported_metrics=len(imported),
        ), imported

    async def dry_run_and_estimate_cost(
        self, sql: str, principal: AuthPrincipal
    ) -> DryRunDiagnostics:
        try:
            self.check_engine_sql(sql, principal)  # engine text (`engine_sql`), run unchanged
            if self._local_backing is not None:
                diag = await self._local_backing.dry_run_and_estimate_cost(sql, principal)
                return diag.model_copy(update={"provider_id": self.provider_id})

            plan_tbl = await self._execute_statement_rest(f"EXPLAIN COST {sql}", principal)
            plan_text = "\n".join(str(r) for r in plan_tbl.to_pylist())
            est_bytes = self._parse_spark_cost_bytes(plan_text)
            pruned = "PartitionFilters" in plan_text or est_bytes < (5 * 1024**3)
            if est_bytes > self.capabilities.max_dry_run_bytes:
                return DryRunDiagnostics(
                    valid=False,
                    provider_id=self.provider_id,
                    estimated_bytes=est_bytes,
                    partition_pruned=pruned,
                    error_message=(
                        f"Databricks EXPLAIN COST ({est_bytes} B) exceeds warehouse cap "
                        f"({self.capabilities.max_dry_run_bytes} B)."
                    ),
                )
            return DryRunDiagnostics(
                valid=True,
                provider_id=self.provider_id,
                estimated_bytes=est_bytes,
                partition_pruned=pruned,
            )
        except Exception as exc:
            return DryRunDiagnostics(
                valid=False,
                provider_id=self.provider_id,
                error_message=str(exc),
            )

    async def execute_arrow(
        self, sql: str, principal: AuthPrincipal, row_limit: int | None = 500
    ) -> pa.Table:
        """Results over `row_limit` (None = unbounded) are flagged truncated, never cut silently."""
        self.check_engine_sql(sql, principal)  # engine text (`engine_sql`), run unchanged
        if self._local_backing is not None:
            return await self._local_backing.execute_arrow(sql, principal, row_limit=row_limit)
        bounded = sql.rstrip().rstrip(";")
        if row_limit is not None:  # one extra row, so truncation is detected
            bounded = f"SELECT * FROM ({bounded}) AS _dbx_q LIMIT {int(row_limit) + 1}"
        return apply_row_limit(await self._execute_statement_rest(bounded, principal), row_limit)

    async def _execute_statement_rest(self, sql: str, principal: AuthPrincipal) -> pa.Table:
        # System-side only: runs `sql` with no check. Callers pass either text that
        # `check_engine_sql` already passed (execute_arrow, dry run) or fixed catalog queries
        # as SYSTEM_PRINCIPAL. Never call it with caller text directly.
        if not self._workspace_url or not self._warehouse_id:
            raise RuntimeError(
                "DatabricksUnityAdapter requires workspace_url & warehouse_id or local_backing."
            )
        token = principal.obo_token or self._service_token
        if not token:
            raise PermissionError(
                f"Missing OBO OAuth token for Databricks principal {principal.user_id!r}."
            )
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        payload = {
            "warehouse_id": self._warehouse_id,
            "catalog": self._default_catalog,
            "statement": sql,
            "wait_timeout": "30s",
            "disposition": "INLINE",
            "format": "JSON_ARRAY",
        }
        base = f"{self._workspace_url}/api/2.0/sql/statements"
        deadline = asyncio.get_running_loop().time() + self._statement_timeout_s
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(base, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            # Slow statements (e.g. information_schema over thousands of tables) come back PENDING/RUNNING.
            while body.get("status", {}).get("state") in ("PENDING", "RUNNING"):
                if asyncio.get_running_loop().time() > deadline:
                    await client.post(f"{base}/{body['statement_id']}/cancel", headers=headers)
                    raise TimeoutError(f"Databricks statement exceeded {self._statement_timeout_s}s")
                await asyncio.sleep(2.0)
                resp = await client.get(f"{base}/{body['statement_id']}", headers=headers)
                resp.raise_for_status()
                body = resp.json()
            status = body.get("status", {}).get("state")
            if status != "SUCCEEDED":
                err = body.get("status", {}).get("error", {}).get("message", f"State={status}")
                raise RuntimeError(f"Databricks SQL statement failed: {err}")
            cols = body.get("manifest", {}).get("schema", {}).get("columns", [])
            chunk = body.get("result") or {}
            data_array = list(chunk.get("data_array") or [])
            # Large results arrive in several chunks; follow every link.
            # shortcut: INLINE caps a statement at 25 MiB; past that, pass `schemas` or switch to EXTERNAL_LINKS.
            while chunk.get("next_chunk_internal_link"):
                resp = await client.get(f"{self._workspace_url}{chunk['next_chunk_internal_link']}", headers=headers)
                resp.raise_for_status()
                chunk = resp.json()
                data_array.extend(chunk.get("data_array") or [])
        return self._arrow_result(cols, data_array)

    @staticmethod
    def _arrow_result(cols: list[dict[str, Any]], data_array: list[list[Any]]) -> pa.Table:
        """JSON_ARRAY results are strings: typed by the manifest's `type_name` (text that does not
        cast, and types not listed, stay strings). from_arrays keeps duplicate column names."""
        arrays = []
        for i, c in enumerate(cols):
            raw = pa.array([row[i] if i < len(row) else None for row in data_array], pa.string())
            kind = str(c.get("type_name", "STRING")).upper()
            target = (pa.decimal128(int(c.get("type_precision") or 38), int(c.get("type_scale") or 0))
                      if kind == "DECIMAL" else _DBX_ARROW_TYPES.get(kind))
            try:
                arrays.append(raw.cast(target) if target is not None else raw)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                arrays.append(raw)
        return pa.Table.from_arrays(arrays, names=[c["name"] for c in cols])

    @staticmethod
    def _parse_spark_cost_bytes(plan_text: str) -> int:
        multipliers = {
            "B": 1,
            "KB": 1024,
            "KIB": 1024,
            "MB": 1024**2,
            "MIB": 1024**2,
            "GB": 1024**3,
            "GIB": 1024**3,
            "TB": 1024**4,
            "TIB": 1024**4,
        }
        matches = _BYTES_RE.findall(plan_text)
        if not matches:
            return 0
        return max(
            int(float(val) * multipliers.get(unit.upper(), 1))
            for val, unit in matches
        )
