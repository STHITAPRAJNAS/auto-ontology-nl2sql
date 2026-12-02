"""Databricks Unity Catalog Adapter with OBO Statement Execution, System Tables & Metric Views bi-sync."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import httpx
import pyarrow as pa
import sqlglot
import yaml

from ..models import (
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
from .base import DataPlatformPort
from .duckdb_adapter import DuckDBAdapter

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
    ) -> None:
        self._workspace_url = workspace_url.rstrip("/") if workspace_url else None
        self._warehouse_id = warehouse_id
        self._default_catalog = default_catalog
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

    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        if self._local_backing is not None:
            raw = await self._local_backing.harvest_catalog_metadata(schemas=schemas)
            return [t.model_copy(update={"provider_id": self.provider_id}) for t in raw]

        schema_clause = ""
        if schemas:
            quoted = ", ".join(f"'{s}'" for s in schemas)
            schema_clause = f"AND t.table_schema IN ({quoted})"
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
            FROM {self._default_catalog}.information_schema.tables t
            JOIN {self._default_catalog}.information_schema.columns c
              ON t.table_catalog = c.table_catalog
             AND t.table_schema = c.table_schema
             AND t.table_name = c.table_name
            WHERE t.table_schema != 'information_schema'
            {schema_clause}
            ORDER BY t.table_catalog, t.table_schema, t.table_name, c.ordinal_position
        """
        tbl = await self._execute_statement_rest(sql, AuthPrincipal(user_id="system"))
        grouped: dict[str, TableMetadata] = {}
        for row in tbl.to_pylist():
            fqn = f"{row['table_catalog']}.{row['table_schema']}.{row['table_name']}"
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
        return list(grouped.values())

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
        tbl = await self._execute_statement_rest(sql, AuthPrincipal(user_id="system"))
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
            LIMIT 2000
        """
        tbl = await self._execute_statement_rest(sql, AuthPrincipal(user_id="system"))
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
            all_filters = sorted({flt for m in group for flt in m.required_filters})
            all_dims = sorted({dim for m in group for dim in m.default_grain})
            uc_metric_view_doc: dict[str, Any] = {
                "version": 0.1,
                "source": src_asset,
                "dimensions": [{"name": d.split(".")[-1], "expr": d} for d in all_dims],
                "measures": [
                    {
                        "name": m.metric_id,
                        "expr": sqlglot.transpile(m.canonical_sql_expr, write="databricks")[0],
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
            flt = [str(doc["filter"])] if doc.get("filter") else []
            dims = [str(d.get("expr") or d.get("name")) for d in doc.get("dimensions", [])]
            for msr in doc.get("measures", []):
                expr_str = str(msr["expr"])
                canonical_expr = sqlglot.transpile(expr_str, read="databricks")[0]
                imported.append(
                    CanonicalMetric(
                        metric_id=str(msr["name"]),
                        display_name=str(msr.get("comment") or msr["name"]),
                        description=str(msr.get("comment") or ""),
                        canonical_sql_expr=canonical_expr,
                        source_assets=[src] if src else [],
                        required_filters=flt,
                        default_grain=dims,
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
            dbx_sql = self.transpile_sql(sql, source_dialect="databricks")
            if self._local_backing is not None:
                duck_sql = sqlglot.transpile(dbx_sql, read="databricks", write="duckdb")[0]
                diag = await self._local_backing.dry_run_and_estimate_cost(duck_sql, principal)
                return diag.model_copy(update={"provider_id": self.provider_id})

            plan_tbl = await self._execute_statement_rest(f"EXPLAIN COST {dbx_sql}", principal)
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
        self, sql: str, principal: AuthPrincipal, row_limit: int = 500
    ) -> pa.Table:
        dbx_sql = self.transpile_sql(sql, source_dialect="databricks")
        if self._local_backing is not None:
            duck_sql = sqlglot.transpile(dbx_sql, read="databricks", write="duckdb")[0]
            return await self._local_backing.execute_arrow(duck_sql, principal, row_limit=row_limit)
        bounded = f"SELECT * FROM ({dbx_sql.rstrip().rstrip(';')}) AS _dbx_q LIMIT {int(row_limit)}"
        return await self._execute_statement_rest(bounded, principal)

    async def _execute_statement_rest(self, sql: str, principal: AuthPrincipal) -> pa.Table:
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
        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(
                f"{self._workspace_url}/api/2.0/sql/statements",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
        status = body.get("status", {}).get("state")
        if status != "SUCCEEDED":
            err = body.get("status", {}).get("error", {}).get("message", f"State={status}")
            raise RuntimeError(f"Databricks SQL statement failed: {err}")
        cols = [c["name"] for c in body.get("manifest", {}).get("schema", {}).get("columns", [])]
        data_array = body.get("result", {}).get("data_array") or []
        pylist = [dict(zip(cols, row, strict=False)) for row in data_array]
        return pa.Table.from_pylist(pylist) if pylist else pa.table({c: [] for c in cols})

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
