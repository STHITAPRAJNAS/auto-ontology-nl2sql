"""Snowflake Cortex Adapter with OBO SQL REST v2, ACCESS_HISTORY Lineage, and Cortex Semantic YAML bi-sync."""

from __future__ import annotations

import json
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


def _cast(raw: pa.Array, steps: list[pa.DataType]) -> pa.Array | None:
    """`raw` cast through each type in turn; None when there are no steps or a value does not cast."""
    if not steps:
        return None
    try:
        for t in steps:
            raw = raw.cast(t)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        return None
    return raw


class SnowflakeCortexAdapter(DataPlatformPort):
    """
    Enterprise Snowflake Adapter supporting:
    - Snowflake SQL REST API v2 (`/api/v2/statements`) with External OAuth OBO tokens & role scoping.
    - `SNOWFLAKE.ACCOUNT_USAGE` query history & `ACCESS_HISTORY` column lineage extraction.
    - `EXPLAIN USING JSON` micro-partition pruning ratio enforcement.
    - Bi-directional Snowflake Cortex Analyst `semantic_model.yaml` export & import.
    - Local DuckDB backing mode via `sqlglot(read='snowflake', write='duckdb')` for zero-credit evals.
    """

    def __init__(
        self,
        provider_id: str = "snowflake_finance",
        account_url: str | None = None,
        warehouse: str = "COMPUTE_WH",
        database: str = "FINANCE_PROD",
        role: str = "ANALYST_ROLE",
        service_oauth_token: str | None = None,
        max_dry_run_bytes: int = 50 * 1024**3,
        local_backing: DuckDBAdapter | None = None,
    ) -> None:
        self._account_url = account_url.rstrip("/") if account_url else None
        self._warehouse = warehouse
        self._database = database
        self._role = role
        self._service_token = service_oauth_token
        self._local_backing = local_backing
        self._capabilities = ProviderCapabilities(
            provider_id=provider_id,
            engine_kind="snowflake",
            sqlglot_dialect="snowflake",
            supports_qualify=True,
            supports_metric_views=True,
            supports_dry_run_bytes=True,
            semi_structured_style="colon_flatten",
            max_dry_run_bytes=max_dry_run_bytes,
            dialect_idioms_prompt=(
                "Target SQL dialect: Snowflake SQL. "
                "Prefer DIV0NULL(num, den), DATE_TRUNC('MONTH', col), DATEADD(day, -N, col), "
                "IFF(cond, a, b), QUALIFY, and semi-structured VARIANT col:field::VARCHAR."
            ),
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def local_backing(self) -> DataPlatformPort | None:
        return self._local_backing

    def default_qualifiers(self) -> Defaults:
        # The SQL API runs every statement in the configured database (case-sensitive there); the
        # schema is the user's default, not known here (in local mode: the backing's).
        return engine_fqn([self._database], "snowflake"), (self._local_backing.default_qualifiers()[1] if self._local_backing else None)

    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        if self._local_backing is not None:
            raw = await self._local_backing.harvest_catalog_metadata(schemas=schemas)
            return [t.model_copy(update={"provider_id": self.provider_id}) for t in raw]

        sql = f"""
            SELECT
                t.TABLE_CATALOG,
                t.TABLE_SCHEMA,
                t.TABLE_NAME,
                t.TABLE_TYPE,
                COALESCE(t.ROW_COUNT, 0) AS ROW_COUNT,
                COALESCE(t.COMMENT, '') AS TABLE_COMMENT,
                c.COLUMN_NAME,
                c.DATA_TYPE,
                c.IS_NULLABLE,
                COALESCE(c.COMMENT, '') AS COL_COMMENT
            FROM {self._database}.INFORMATION_SCHEMA.TABLES t
            JOIN {self._database}.INFORMATION_SCHEMA.COLUMNS c
              ON t.TABLE_SCHEMA = c.TABLE_SCHEMA AND t.TABLE_NAME = c.TABLE_NAME
            WHERE t.TABLE_SCHEMA != 'INFORMATION_SCHEMA'
            ORDER BY t.TABLE_SCHEMA, t.TABLE_NAME, c.ORDINAL_POSITION
        """
        tbl = await self._execute_snowflake_rest(sql, SYSTEM_PRINCIPAL)
        grouped: dict[str, TableMetadata] = {}
        for row in tbl.to_pylist():
            fqn = engine_fqn((row["TABLE_CATALOG"], row["TABLE_SCHEMA"], row["TABLE_NAME"]), "snowflake")
            if fqn not in grouped:
                grouped[fqn] = TableMetadata(
                    provider_id=self.provider_id,
                    asset_fqn=fqn,
                    asset_type="view" if "VIEW" in str(row["TABLE_TYPE"]).upper() else "table",
                    tier=AssetTier.GOLD,
                    comment=str(row["TABLE_COMMENT"]),
                    row_count_estimate=int(row["ROW_COUNT"] or 0),
                )
            grouped[fqn].columns.append(
                ColumnMetadata(
                    name=str(row["COLUMN_NAME"]),
                    data_type=str(row["DATA_TYPE"]),
                    nullable=(str(row["IS_NULLABLE"]) == "YES"),
                    comment=str(row["COL_COMMENT"]),
                )
            )
        return list(grouped.values())

    async def harvest_query_history(self, limit: int = 500) -> Sequence[HistoricalQueryEvent]:
        if self._local_backing is not None:
            events = await self._local_backing.harvest_query_history(limit=limit)
            return [e.model_copy(update={"provider_id": self.provider_id}) for e in events]

        sql = f"""
            SELECT QUERY_ID, QUERY_TEXT, USER_NAME, TOTAL_ELAPSED_TIME
            FROM SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY
            WHERE EXECUTION_STATUS = 'SUCCESS' AND QUERY_TYPE = 'SELECT'
            ORDER BY START_TIME DESC
            LIMIT {int(limit)}
        """
        tbl = await self._execute_snowflake_rest(sql, SYSTEM_PRINCIPAL)
        return [
            HistoricalQueryEvent(
                query_id=str(r["QUERY_ID"]),
                provider_id=self.provider_id,
                sql=str(r["QUERY_TEXT"]),
                executed_by=str(r.get("USER_NAME") or "analyst"),
                duration_ms=float(r.get("TOTAL_ELAPSED_TIME") or 0.0),
            )
            for r in tbl.to_pylist()
        ]

    async def harvest_lineage_edges(self) -> Sequence[LineageEdge]:
        """Known limit: a live Snowflake account returns no lineage (ACCOUNT_USAGE is not read);
        only a local backing's lineage is returned."""
        if self._local_backing is not None:
            return await self._local_backing.harvest_lineage_edges()
        return []

    async def profile_columns(
        self, asset_fqn: str, columns: Sequence[str] | None = None
    ) -> Sequence[ColumnValueSketch]:
        """Known limit: a live Snowflake account is not profiled (no value sketches, so no value
        hints or literal repair); only a local backing is."""
        if self._local_backing is not None:
            return await self._local_backing.profile_columns(asset_fqn, columns)
        return []

    async def sync_semantic_layer(
        self,
        metrics: Sequence[CanonicalMetric],
        import_payload: str | None = None,
    ) -> tuple[SyncReport, list[CanonicalMetric]]:
        """Bi-directional Snowflake Cortex Analyst `semantic_model.yaml` export & import."""
        logical_tables: dict[str, dict[str, Any]] = {}
        for m in metrics:
            if not m.source_assets:
                raise ValueError(f"Metric {m.metric_id!r} has no source asset; cannot export it.")
            src = m.source_assets[0]
            parts = (src.split(".") + ["PUBLIC", "FACT"])[:3]
            if src not in logical_tables:
                logical_tables[src] = {
                    "name": parts[-1].lower(),
                    "base_table": {
                        "database": parts[0],
                        "schema": parts[1],
                        "table": parts[2],
                    },
                    "dimensions": [
                        {"name": g.split(".")[-1], "expr": g} for g in m.default_grain
                    ],
                    "measures": [],
                }
            logical_tables[src]["measures"].append(
                {
                    "name": m.metric_id,
                    "synonyms": m.synonyms,
                    "description": m.description or m.display_name,
                    "expr": render_sql(m.canonical_sql_expr, m.sql_dialect, "snowflake"),
                }
            )

        cortex_doc = {
            "name": f"{self.provider_id}_semantic_model",
            "tables": list(logical_tables.values()),
        }
        exported = {"cortex_semantic_model.yaml": yaml.safe_dump(cortex_doc, sort_keys=False)}

        imported: list[CanonicalMetric] = []
        if import_payload:
            doc = yaml.safe_load(import_payload) or {}
            for tbl_spec in doc.get("tables", []):
                bt = tbl_spec.get("base_table") or {}
                fqn = ".".join(
                    p for p in (bt.get("database"), bt.get("schema"), bt.get("table")) if p
                )
                dims = [str(d.get("expr") or d.get("name")) for d in tbl_spec.get("dimensions", [])]
                for msr in tbl_spec.get("measures", []):
                    canonical_expr = canonical_sql(str(msr["expr"]), "snowflake")
                    imported.append(
                        CanonicalMetric(
                            metric_id=str(msr["name"]),
                            display_name=str(msr.get("description") or msr["name"]),
                            synonyms=list(msr.get("synonyms") or []),
                            description=str(msr.get("description") or ""),
                            canonical_sql_expr=canonical_expr,
                            source_assets=[fqn] if fqn else [],
                            default_grain=dims,
                            sql_dialect="snowflake",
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

            explain_tbl = await self._execute_snowflake_rest(
                f"EXPLAIN USING JSON {sql}", principal
            )
            rows = explain_tbl.to_pylist()
            plan_obj = json.loads(str(next(iter(rows[0].values())))) if rows else {}
            global_stats = plan_obj.get("GlobalStats", {})
            bytes_assigned = int(global_stats.get("bytesAssigned", 0) or 0)
            p_assigned = int(global_stats.get("partitionsAssigned", 0) or 0)
            p_total = int(global_stats.get("partitionsTotal", 1) or 1)
            pruning_ratio = 1.0 - (p_assigned / max(1, p_total))
            warnings: list[str] = []
            if p_total > 100 and (p_assigned / p_total) > 0.90:
                warnings.append(
                    f"Low micro-partition pruning ({p_assigned}/{p_total} scanned); consider clustering key filter."
                )
            if bytes_assigned > self.capabilities.max_dry_run_bytes:
                return DryRunDiagnostics(
                    valid=False,
                    provider_id=self.provider_id,
                    estimated_bytes=bytes_assigned,
                    partition_pruned=False,
                    pruning_ratio=pruning_ratio,
                    warnings=warnings,
                    error_message=(
                        f"Snowflake bytesAssigned ({bytes_assigned} B) exceeds cap "
                        f"({self.capabilities.max_dry_run_bytes} B)."
                    ),
                )
            return DryRunDiagnostics(
                valid=True,
                provider_id=self.provider_id,
                estimated_bytes=bytes_assigned,
                partition_pruned=(pruning_ratio >= 0.1 or p_total <= 10),
                pruning_ratio=pruning_ratio,
                warnings=warnings,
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
            bounded = f"SELECT * FROM ({bounded}) AS _sf_q LIMIT {int(row_limit) + 1}"
        return apply_row_limit(await self._execute_snowflake_rest(bounded, principal), row_limit)

    async def _execute_snowflake_rest(self, sql: str, principal: AuthPrincipal) -> pa.Table:
        # System-side only: runs `sql` with no check. Callers pass either text that
        # `check_engine_sql` already passed (execute_arrow, dry run) or fixed catalog queries
        # as SYSTEM_PRINCIPAL. Never call it with caller text directly.
        if not self._account_url:
            raise RuntimeError("SnowflakeCortexAdapter requires account_url or local_backing.")
        token = principal.obo_token or self._service_token
        if not token:
            raise PermissionError(
                f"Missing External OAuth OBO token for Snowflake principal {principal.user_id!r}."
            )
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Snowflake-Authorization-Token-Type": "OAUTH",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "statement": sql,
            "timeout": 30,
            "database": self._database,
            "warehouse": self._warehouse,
            "role": principal.roles[0].upper() if principal.roles else self._role,
        }
        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(
                f"{self._account_url}/api/v2/statements",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
        return self._arrow_result(body.get("resultSetMetaData", {}).get("rowType", []), body.get("data") or [])

    @staticmethod
    def _arrow_result(row_type: list[dict[str, Any]], data: list[list[Any]]) -> pa.Table:
        """SQL API v2 results are strings: typed by `rowType` (text that does not cast, and types
        not listed, stay strings). from_arrays keeps duplicate column names."""
        arrays = []
        for i, c in enumerate(row_type):
            raw = pa.array([row[i] if i < len(row) else None for row in data], pa.string())
            kind, scale = str(c.get("type", "text")).lower(), int(c.get("scale") or 0)
            precision = int(c.get("precision") or 38)
            targets = {"real": [pa.float64()], "boolean": [pa.bool_()], "date": [pa.int32(), pa.date32()],
                       # NUMBER(38,0) holds most integers: int64 when every value fits
                       "fixed": [pa.int64()] if scale == 0 else []}.get(kind, [])
            fallback = pa.decimal128(precision, scale) if kind == "fixed" else None
            typed = _cast(raw, targets)  # `is None`, not falsiness: an empty result keeps its type
            if typed is None and fallback is not None:
                typed = _cast(raw, [fallback])
            arrays.append(raw if typed is None else typed)
        return pa.Table.from_arrays(arrays, names=[c["name"] for c in row_type])
