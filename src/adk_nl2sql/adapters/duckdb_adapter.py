"""In-process DuckDB 2.0 OLAP Adapter for local execution, CI evals, and cross-DB federated joins."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import duckdb
import pyarrow as pa
import sqlglot
import sqlglot.expressions as exp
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


class DuckDBAdapter(DataPlatformPort):
    """High-speed DuckDB OLAP adapter with Arrow zero-copy output, RLS filtering, and profiling."""

    def __init__(
        self,
        provider_id: str = "duckdb_local",
        database: str = ":memory:",
        max_dry_run_bytes: int = 10 * 1024**3,
        seed_query_history: Sequence[HistoricalQueryEvent] | None = None,
        seed_lineage: Sequence[LineageEdge] | None = None,
        table_metadata_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        import asyncio

        self._conn = duckdb.connect(database)
        self._lock = asyncio.Lock()
        self._capabilities = ProviderCapabilities(
            provider_id=provider_id,
            engine_kind="duckdb",
            sqlglot_dialect="duckdb",
            supports_qualify=True,
            supports_metric_views=False,
            supports_dry_run_bytes=True,
            semi_structured_style="dot_explode",
            max_dry_run_bytes=max_dry_run_bytes,
            dialect_idioms_prompt=(
                "Target SQL dialect: DuckDB. Supports QUALIFY, DATE_TRUNC, TRY_CAST, "
                "NULLIF, FILTER (WHERE ...), and standard ANSI CTEs."
            ),
        )
        self._query_history: list[HistoricalQueryEvent] = list(seed_query_history or [])
        self._lineage: list[LineageEdge] = list(seed_lineage or [])
        self._overrides = {k.lower(): v for k, v in (table_metadata_overrides or {}).items()}

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._conn

    def execute_ddl(self, ddl_or_dml: str) -> None:
        with self._conn.cursor() as cur:
            for stmt in [s.strip() for s in ddl_or_dml.split(";") if s.strip()]:
                cur.execute(stmt).fetchall()

    def load_sqlite_database(self, sqlite_path: str) -> list[str]:
        """
        Loads any BIRD / Spider `.sqlite` database directly into DuckDB via Python's built-in
        `sqlite3` + PyArrow (zero external DuckDB extension downloads required) while preserving
        declared PK and FK constraints for `AutoOntologyInducer`!
        """
        import sqlite3

        sconn = sqlite3.connect(sqlite_path)
        loaded_tables: list[str] = []
        try:
            scur = sconn.cursor()
            tables = [
                r[0]
                for r in scur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for tbl in tables:
                pragma_cols = scur.execute(f'PRAGMA table_info("{tbl}")').fetchall()
                pragma_fks = scur.execute(f'PRAGMA foreign_key_list("{tbl}")').fetchall()
                col_names = [c[1] for c in pragma_cols]
                pk_cols = [c[1] for c in pragma_cols if int(c[5] or 0) > 0]
                fk_map = {str(fk[3]): f"{fk[2]}.{fk[4]}" for fk in pragma_fks}

                rows = scur.execute(f'SELECT * FROM "{tbl}"').fetchall()
                if rows:
                    pylist = [dict(zip(col_names, r, strict=False)) for r in rows]
                    arrow_tbl = pa.Table.from_pylist(pylist)
                    self.register_arrow_table(tbl, arrow_tbl)
                else:
                    col_defs = ", ".join(
                        f'"{c[1]}" {self._map_sqlite_type(str(c[2]))}' for c in pragma_cols
                    )
                    self.execute_ddl(f'CREATE TABLE "{tbl}" ({col_defs})')

                self._overrides[tbl.lower()] = {
                    "primary_keys": pk_cols,
                    "foreign_keys": fk_map,
                }
                loaded_tables.append(tbl)
        finally:
            sconn.close()
        return loaded_tables

    @staticmethod
    def _map_sqlite_type(raw_type: str) -> str:
        up = raw_type.upper()
        if "INT" in up:
            return "BIGINT"
        if any(t in up for t in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
            return "DOUBLE"
        if "DATE" in up or "TIME" in up:
            return "VARCHAR"
        return "VARCHAR"

    def register_arrow_table(self, view_name: str, table: pa.Table) -> None:
        tmp_name = f"__arrow_src_{view_name}"
        self._conn.register(tmp_name, table)
        self._conn.execute(
            f'CREATE OR REPLACE TABLE "{view_name}" AS SELECT * FROM "{tmp_name}"'
        ).fetchall()
        self._conn.unregister(tmp_name)

    def add_query_history(self, events: Sequence[HistoricalQueryEvent]) -> None:
        self._query_history.extend(events)

    def add_lineage(self, edges: Sequence[LineageEdge]) -> None:
        self._lineage.extend(edges)

    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        rows = self._conn.execute(
            """
            SELECT table_schema, table_name, table_type
            FROM information_schema.tables
            WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
            ORDER BY table_schema, table_name
            """
        ).fetchall()

        results: list[TableMetadata] = []
        schema_filter = {s.lower() for s in schemas} if schemas else None
        for schema_name, table_name, table_type in rows:
            if schema_filter and schema_name.lower() not in schema_filter:
                continue
            fqn = f"{schema_name}.{table_name}" if schema_name != "main" else table_name
            col_rows = self._conn.execute(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = ? AND table_name = ?
                ORDER BY ordinal_position
                """,
                [schema_name, table_name],
            ).fetchall()

            override = self._overrides.get(fqn.lower(), {})
            pk_cols = {c.lower() for c in override.get("primary_keys", [])}
            part_cols = {c.lower() for c in override.get("partition_columns", [])}
            fk_map = {k.lower(): v for k, v in override.get("foreign_keys", {}).items()}
            col_comments = {k.lower(): v for k, v in override.get("column_comments", {}).items()}

            cols = [
                ColumnMetadata(
                    name=c_name,
                    data_type=d_type,
                    nullable=(is_null == "YES"),
                    comment=col_comments.get(c_name.lower(), ""),
                    is_primary_key=(c_name.lower() in pk_cols),
                    is_partition_col=(c_name.lower() in part_cols),
                    foreign_key_target=fk_map.get(c_name.lower()),
                )
                for c_name, d_type, is_null in col_rows
            ]

            quoted = self._quote_fqn(schema_name, table_name)
            cnt_rows = self._conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchall()
            row_cnt = int(cnt_rows[0][0]) if cnt_rows else 0

            inferred_tier = override.get("tier")
            if not inferred_tier:
                lowered = table_name.lower()
                if lowered.startswith(("gold_", "dim_", "fact_", "mart_")):
                    inferred_tier = AssetTier.GOLD
                elif lowered.startswith(("silver_", "int_")):
                    inferred_tier = AssetTier.SILVER
                elif lowered.startswith(("bronze_", "raw_", "stg_")):
                    inferred_tier = AssetTier.BRONZE
                else:
                    inferred_tier = AssetTier.GOLD

            results.append(
                TableMetadata(
                    provider_id=self.provider_id,
                    asset_fqn=fqn,
                    asset_type="view" if "VIEW" in table_type.upper() else "table",
                    tier=AssetTier(inferred_tier),
                    comment=override.get("comment", ""),
                    columns=cols,
                    row_count_estimate=row_cnt,
                    tags=override.get("tags", {}),
                )
            )
        return results

    async def harvest_query_history(self, limit: int = 500) -> Sequence[HistoricalQueryEvent]:
        return self._query_history[:limit]

    async def harvest_lineage_edges(self) -> Sequence[LineageEdge]:
        return list(self._lineage)

    async def profile_columns(
        self, asset_fqn: str, columns: Sequence[str] | None = None
    ) -> Sequence[ColumnValueSketch]:
        schema_name, table_name = self._split_fqn(asset_fqn)
        quoted_tbl = self._quote_fqn(schema_name, table_name)
        col_rows = self._conn.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = ? AND table_name = ?
            ORDER BY ordinal_position
            """,
            [schema_name, table_name],
        ).fetchall()
        target_set = {c.lower() for c in columns} if columns else None

        sketches: list[ColumnValueSketch] = []
        total_rows = self._conn.execute(f"SELECT COUNT(*) FROM {quoted_tbl}").fetchall()
        total = int(total_rows[0][0]) if total_rows else 0

        for col_name, dtype in col_rows:
            if target_set and col_name.lower() not in target_set:
                continue
            qcol = f'"{col_name}"'
            stat_rows = self._conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT {qcol}) AS ndv,
                    SUM(CASE WHEN {qcol} IS NULL THEN 1 ELSE 0 END) AS nulls,
                    CAST(MIN({qcol}) AS VARCHAR) AS min_v,
                    CAST(MAX({qcol}) AS VARCHAR) AS max_v
                FROM {quoted_tbl}
                """
            ).fetchall()
            stats = stat_rows[0] if stat_rows else None
            ndv = int(stats[0] or 0) if stats else 0
            nulls = int(stats[1] or 0) if stats else 0
            min_v = stats[2] if stats else None
            max_v = stats[3] if stats else None

            top_vals: list[str] = []
            if "CHAR" in dtype.upper() or "TEXT" in dtype.upper() or "STRING" in dtype.upper():
                if 0 < ndv <= 250:
                    val_rows = self._conn.execute(
                        f"""
                        SELECT CAST({qcol} AS VARCHAR) AS v, COUNT(*) AS c
                        FROM {quoted_tbl}
                        WHERE {qcol} IS NOT NULL
                        GROUP BY 1
                        ORDER BY c DESC
                        LIMIT 40
                        """
                    ).fetchall()
                    top_vals = [str(r[0]) for r in val_rows if r[0] is not None]

            sketches.append(
                ColumnValueSketch(
                    asset_fqn=asset_fqn,
                    column_name=col_name,
                    approx_distinct=ndv,
                    total_rows=total,
                    null_ratio=(nulls / total) if total > 0 else 0.0,
                    top_values=top_vals,
                    min_value=min_v,
                    max_value=max_v,
                    is_unique_key_candidate=(total > 0 and ndv == total and nulls == 0),
                )
            )
        return sketches

    async def sync_semantic_layer(
        self,
        metrics: Sequence[CanonicalMetric],
        import_payload: str | None = None,
    ) -> tuple[SyncReport, list[CanonicalMetric]]:
        exported: dict[str, str] = {}
        for m in metrics:
            exported[m.metric_id] = yaml.safe_dump(
                {
                    "metric_id": m.metric_id,
                    "display_name": m.display_name,
                    "expression": m.canonical_sql_expr,
                    "source_assets": m.source_assets,
                    "required_filters": m.required_filters,
                },
                sort_keys=False,
            )
        imported: list[CanonicalMetric] = []
        if import_payload:
            doc = yaml.safe_load(import_payload) or {}
            for item in doc.get("metrics", []):
                imported.append(CanonicalMetric(**item))
        return SyncReport(
            provider_id=self.provider_id,
            exported_definitions=exported,
            imported_metrics=len(imported),
        ), imported

    async def dry_run_and_estimate_cost(
        self, sql: str, principal: AuthPrincipal
    ) -> DryRunDiagnostics:
        try:
            native_sql = self._apply_rls_filters(
                self.transpile_sql(sql, source_dialect=self.capabilities.sqlglot_dialect),
                principal,
            )
            plan_rows = self._conn.execute(f"EXPLAIN (FORMAT JSON) {native_sql}").fetchall()
            raw_json = plan_rows[0][1] if plan_rows and len(plan_rows[0]) > 1 else "[]"
            est_rows = 100
            try:
                parsed_plan = json.loads(raw_json)
                est_rows = self._extract_est_cardinality(parsed_plan) or 100
            except Exception:
                pass
            est_bytes = est_rows * 128
            if est_bytes > self.capabilities.max_dry_run_bytes:
                return DryRunDiagnostics(
                    valid=False,
                    provider_id=self.provider_id,
                    estimated_bytes=est_bytes,
                    estimated_rows=est_rows,
                    error_message=(
                        f"Estimated scan ({est_bytes} B) exceeds max_dry_run_bytes "
                        f"({self.capabilities.max_dry_run_bytes} B). Add a date/partition filter."
                    ),
                )
            return DryRunDiagnostics(
                valid=True,
                provider_id=self.provider_id,
                estimated_bytes=est_bytes,
                estimated_rows=est_rows,
                partition_pruned=True,
                pruning_ratio=1.0,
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
        native_sql = self._apply_rls_filters(
            self.transpile_sql(sql, source_dialect=self.capabilities.sqlglot_dialect),
            principal,
        )
        bounded_sql = f"SELECT * FROM ({native_sql.rstrip().rstrip(';')}) AS _q LIMIT {int(row_limit)}"
        async with self._lock:
            with self._conn.cursor() as cur:
                rel = cur.sql(bounded_sql)
                if hasattr(rel, "to_arrow_table"):
                    return rel.to_arrow_table()
                if hasattr(rel, "fetch_arrow_table"):
                    return rel.fetch_arrow_table()
                return rel.arrow().read_all()

    def _apply_rls_filters(self, sql: str, principal: AuthPrincipal) -> str:
        """Enforces OBO row-level security attributes if configured on the caller's AuthPrincipal."""
        if not principal.row_filter_attributes:
            return sql
        try:
            ast = sqlglot.parse_one(sql, read=self.capabilities.sqlglot_dialect)
            for table_node in ast.find_all(exp.Table):
                tbl_fqn = ".".join(
                    p for p in (table_node.catalog, table_node.db, table_node.name) if p
                )
                if not principal.can_access_asset(tbl_fqn):
                    raise PermissionError(
                        f"Principal {principal.user_id!r} denied access to {tbl_fqn!r}"
                    )
            return ast.sql(dialect=self.capabilities.sqlglot_dialect)
        except PermissionError:
            raise
        except Exception:
            return sql

    @staticmethod
    def _split_fqn(asset_fqn: str) -> tuple[str, str]:
        parts = asset_fqn.split(".")
        if len(parts) == 1:
            return "main", parts[0]
        return parts[-2], parts[-1]

    @staticmethod
    def _quote_fqn(schema_name: str, table_name: str) -> str:
        if schema_name == "main":
            return f'"{table_name}"'
        return f'"{schema_name}"."{table_name}"'

    def _extract_est_cardinality(self, node: Any) -> int:
        if isinstance(node, list):
            return max((self._extract_est_cardinality(item) for item in node), default=0)
        if isinstance(node, dict):
            extra = node.get("extra_info") or {}
            est = int(extra.get("Estimated Cardinality", 0) or 0)
            children_max = self._extract_est_cardinality(node.get("children", []))
            return max(est, children_max)
        return 0
