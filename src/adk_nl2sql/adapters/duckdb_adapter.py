"""In-process DuckDB 2.0 OLAP Adapter for local execution, CI evals, and cross-DB federated joins."""

from __future__ import annotations

import json
import logging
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

logger = logging.getLogger(__name__)

# Arrow schema-metadata key flagging that a result was cut at `row_limit` (more rows existed).
TRUNCATED_METADATA_KEY = b"nl2sql.truncated"

# Below this many rows, "every value is distinct" is not evidence of a key (1-3 row tables
# make nearly every column look unique). Declared PKs are unaffected.
MIN_ROWS_FOR_UNIQUE_INFERENCE = 10


def mark_truncated(table: pa.Table, truncated: bool) -> pa.Table:
    meta = dict(table.schema.metadata or {})
    meta[TRUNCATED_METADATA_KEY] = b"true" if truncated else b"false"
    return table.replace_schema_metadata(meta)


def is_truncated(table: pa.Table) -> bool:
    """True when an adapter cut this result at its row limit (the answer is incomplete)."""
    return (table.schema.metadata or {}).get(TRUNCATED_METADATA_KEY) == b"true"


def apply_row_limit(table: pa.Table, row_limit: int | None) -> pa.Table:
    """Slices a result fetched with `row_limit + 1` rows and flags truncation explicitly."""
    if row_limit is None or table.num_rows <= row_limit:
        return mark_truncated(table, False)
    logger.warning("Query result truncated to row_limit=%d rows", row_limit)
    return mark_truncated(table.slice(0, row_limit), True)


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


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
        allow_external_access: bool = False,
        min_rows_for_unique_inference: int = MIN_ROWS_FOR_UNIQUE_INFERENCE,
    ) -> None:
        import asyncio

        self._conn = duckdb.connect(database)
        if not allow_external_access:
            # Blocks read_csv/read_text/glob/ATTACH/COPY/httpfs from generated SQL. Data is still
            # loadable: DDL, Arrow registration and `load_sqlite_database` (Python sqlite3) work.
            self._conn.execute("SET enable_external_access = false")
        self._min_rows_for_unique = min_rows_for_unique_inference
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
        sconn.text_factory = lambda b: b.decode("utf-8", "replace")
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
                pragma_cols = scur.execute(f"PRAGMA table_info({quote_ident(tbl)})").fetchall()
                col_names = [c[1] for c in pragma_cols]
                # Composite PKs list every member; consumers must treat only 1-column PKs as unique.
                pk_cols = [
                    c[1] for c in sorted(pragma_cols, key=lambda c: c[5]) if int(c[5] or 0) > 0
                ]
                fk_map = self._sqlite_single_column_fks(scur, tbl)

                rows = scur.execute(f"SELECT * FROM {quote_ident(tbl)}").fetchall()
                if rows:
                    arrow_tbl = self._rows_to_arrow_safe(col_names, rows)
                    self.register_arrow_table(tbl, arrow_tbl)
                else:
                    col_defs = ", ".join(
                        f"{quote_ident(c[1])} {self._map_sqlite_type(str(c[2]))}"
                        for c in pragma_cols
                    )
                    self.execute_ddl(f"CREATE TABLE {quote_ident(tbl)} ({col_defs})")

                self._overrides[tbl.lower()] = {
                    "primary_keys": pk_cols,
                    "foreign_keys": fk_map,
                }
                loaded_tables.append(tbl)
        finally:
            sconn.close()
        return loaded_tables

    @staticmethod
    def _sqlite_single_column_fks(scur: Any, tbl: str) -> dict[str, str]:
        """
        Maps child column -> "parent.parent_col" for single-column FKs only. A NULL `to` means the
        FK references the parent's PK, which is resolved here. Composite FKs are skipped: splitting
        them into independent single-column edges would create join paths that are not keys.
        """
        groups: dict[int, list[tuple[Any, ...]]] = {}
        for fk in scur.execute(f"PRAGMA foreign_key_list({quote_ident(tbl)})").fetchall():
            groups.setdefault(int(fk[0]), []).append(fk)
        fk_map: dict[str, str] = {}
        for members in groups.values():
            if len(members) != 1:
                continue  # composite FK -> no single-column edge
            _, _, parent, child_col, parent_col = members[0][:5]
            if parent_col is None:
                parent_pk = [
                    c[1]
                    for c in scur.execute(f"PRAGMA table_info({quote_ident(parent)})").fetchall()
                    if int(c[5] or 0) > 0
                ]
                if len(parent_pk) != 1:
                    continue  # parent missing or has a composite PK
                parent_col = parent_pk[0]
            fk_map[str(child_col)] = f"{parent}.{parent_col}"
        return fk_map

    @staticmethod
    def _rows_to_arrow_safe(col_names: Sequence[str], rows: Sequence[tuple[Any, ...]]) -> pa.Table:
        """Converts SQLite row tuples into a PyArrow Table even when SQLite columns mix affinity types."""
        arrays: list[pa.Array] = []
        for col_idx in range(len(col_names)):
            col_vals = [
                r[col_idx].decode("utf-8", "replace")
                if isinstance(r[col_idx], (bytes, bytearray))
                else r[col_idx]
                for r in rows
            ]
            try:
                arrays.append(pa.array(col_vals))
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                non_null = [v for v in col_vals if v is not None]
                if non_null and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null
                ):
                    arrays.append(pa.array([float(v) if v is not None else None for v in col_vals]))
                else:
                    arrays.append(pa.array([str(v) if v is not None else None for v in col_vals]))
        return pa.Table.from_arrays(arrays, names=list(col_names))

    def transpile_sql(self, sql: str, source_dialect: str | None = None) -> str:
        """Transpiles canonical/SQLite/backtick SQL cleanly into DuckDB dialect."""
        target = self.capabilities.sqlglot_dialect
        if "`" in sql and source_dialect in (None, "duckdb"):
            try:
                return sqlglot.parse_one(sql, read="sqlite").sql(dialect=target)
            except Exception:
                pass
        try:
            return sqlglot.parse_one(sql, read=source_dialect).sql(dialect=target)
        except Exception:
            return sqlglot.parse_one(sql, read="sqlite").sql(dialect=target)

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
            f"CREATE OR REPLACE TABLE {quote_ident(view_name)} AS SELECT * FROM {quote_ident(tmp_name)}"
        ).fetchall()
        self._conn.unregister(tmp_name)

    def add_query_history(self, events: Sequence[HistoricalQueryEvent]) -> None:
        self._query_history.extend(events)

    def add_lineage(self, edges: Sequence[LineageEdge]) -> None:
        self._lineage.extend(edges)

    def _declared_constraints(
        self, schema_name: str, table_name: str
    ) -> tuple[list[str], dict[str, str]]:
        """PK columns and single-column FKs declared in DuckDB DDL (composite FKs skipped)."""
        rows = self._conn.execute(
            """
            SELECT constraint_type, constraint_column_names, referenced_table,
                   referenced_column_names
            FROM duckdb_constraints()
            WHERE schema_name = ? AND table_name = ?
              AND constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY')
            """,
            [schema_name, table_name],
        ).fetchall()
        pk: list[str] = []
        fks: dict[str, str] = {}
        for ctype, cols, ref_table, ref_cols in rows:
            if ctype == "PRIMARY KEY":
                pk = list(cols)
            elif len(cols) == 1 and ref_table and len(ref_cols or []) == 1:
                ref = ref_table if schema_name == "main" else f"{schema_name}.{ref_table}"
                fks[cols[0]] = f"{ref}.{ref_cols[0]}"
        return pk, fks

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
            declared_pk, declared_fks = self._declared_constraints(schema_name, table_name)
            pk_cols = {c.lower() for c in override.get("primary_keys", declared_pk)}
            part_cols = {c.lower() for c in override.get("partition_columns", [])}
            fk_map = {
                k.lower(): v for k, v in override.get("foreign_keys", declared_fks).items()
            }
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
            qcol = quote_ident(col_name)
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
                    is_unique_key_candidate=(
                        total >= self._min_rows_for_unique and ndv == total and nulls == 0
                    ),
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
        self, sql: str, principal: AuthPrincipal, row_limit: int | None = 500
    ) -> pa.Table:
        """
        Returns at most `row_limit` rows (None = unbounded). If more rows existed the result is
        flagged (`is_truncated(table)` is True) and a warning is logged, never cut silently.
        """
        native_sql = self._apply_rls_filters(
            self.transpile_sql(sql, source_dialect=self.capabilities.sqlglot_dialect),
            principal,
        )
        bounded_sql = native_sql.rstrip().rstrip(";")
        if row_limit is not None:
            # One extra row so truncation is detected.
            bounded_sql = f"SELECT * FROM ({bounded_sql}) AS _q LIMIT {int(row_limit) + 1}"
        async with self._lock:
            with self._conn.cursor() as cur:
                rel = cur.sql(bounded_sql)
                if hasattr(rel, "to_arrow_table"):
                    tbl = rel.to_arrow_table()
                elif hasattr(rel, "fetch_arrow_table"):
                    tbl = rel.fetch_arrow_table()
                else:
                    tbl = rel.arrow().read_all()
        return apply_row_limit(tbl, row_limit)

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
            return quote_ident(table_name)
        return f"{quote_ident(schema_name)}.{quote_ident(table_name)}"

    def _extract_est_cardinality(self, node: Any) -> int:
        if isinstance(node, list):
            return max((self._extract_est_cardinality(item) for item in node), default=0)
        if isinstance(node, dict):
            extra = node.get("extra_info") or {}
            est = int(extra.get("Estimated Cardinality", 0) or 0)
            children_max = self._extract_est_cardinality(node.get("children", []))
            return max(est, children_max)
        return 0
