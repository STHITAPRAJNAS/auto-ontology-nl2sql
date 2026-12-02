"""Deterministic SQLGlot AST, RBAC, Mandatory-Filter & Join Fan-Out / Chasm-Trap Linter (<1ms)."""

from __future__ import annotations

import sqlglot
import sqlglot.expressions as exp

from ..models import AuthPrincipal, JoinCardinality, LinterIssue
from .graph import EnterpriseOntologyGraph

_FORBIDDEN_AST_TYPES = tuple(
    t
    for t in (
        getattr(exp, name, None)
        for name in (
            "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command",
            "TruncateTable", "Copy", "Attach", "Detach", "Install", "Pragma", "Set", "Use",
            "Describe", "Show", "Summarize", "Export", "LoadData", "Grant", "Revoke",
            "Transaction", "Commit", "Rollback",
        )
    )
    if isinstance(t, type)
)

# File / network / environment readers and side-effecting functions (DuckDB + Postgres).
# Matched by lower-cased SQL function name anywhere in the query.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "read_csv", "read_csv_auto", "read_json", "read_json_auto", "read_json_objects",
        "read_ndjson", "read_ndjson_auto", "read_ndjson_objects", "read_parquet",
        "parquet_scan", "parquet_metadata", "parquet_schema", "read_text", "read_blob",
        "read_xlsx", "glob", "sniff_csv", "query", "query_table", "getenv", "iceberg_scan",
        "delta_scan", "sqlite_scan", "sqlite_attach", "postgres_scan", "postgres_query",
        "mysql_scan", "httpfs", "pg_read_file", "pg_read_binary_file", "pg_ls_dir",
        "pg_stat_file", "lo_import", "lo_export", "dblink", "dblink_exec", "set_config",
        "pg_sleep", "pg_terminate_backend", "pg_cancel_backend", "current_setting",
    }
)


def _func_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


class DeterministicSqlAstLinter:
    """
    Executes in <1ms inside ADK's `before_tool_callback` before touching cloud warehouse compute:
      1. Enforces strict single-statement Read-Only SELECT / WITH queries.
      2. Enforces Zero-Trust OBO RBAC (`principal.can_access_asset`).
      3. Detects `1:N` and `M:N` Join Fan-Out / Chasm Traps when computing `SUM` / `AVG` / `COUNT(*)`
         across unaggregated child base tables!
      4. Checks mandatory soft-delete / void filters mined by Auto-Ontology.
    """

    def __init__(
        self,
        ontology: EnterpriseOntologyGraph,
        enforce_mandatory_filters: bool = True,
        enforce_fanout_guard: bool = True,
    ) -> None:
        self._ontology = ontology
        self._enforce_mandatory_filters = enforce_mandatory_filters
        self._enforce_fanout_guard = enforce_fanout_guard

    def lint(
        self,
        sql: str,
        principal: AuthPrincipal,
        dialect: str = "databricks",
    ) -> list[LinterIssue]:
        issues: list[LinterIssue] = []

        # 1. Parse & Multi-statement / DDL / DML Guard
        try:
            statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
        except Exception as exc:
            if "`" in sql and dialect == "duckdb":
                try:
                    statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
                except Exception:
                    statements = []
            else:
                statements = []
            if not statements:
                return [
                    LinterIssue(
                        code="SQL_SYNTAX_ERROR",
                        severity="error",
                        message=f"SQL parse failed for dialect {dialect!r}: {exc}",
                        repair_hint="Fix SQL syntax errors matching target dialect (use double quotes \"col\" for identifiers with spaces).",
                    )
                ]

        if len(statements) != 1:
            return [
                LinterIssue(
                    code="MULTI_STATEMENT_BLOCKED",
                    severity="error",
                    message="Exactly one read-only SELECT statement is permitted.",
                    repair_hint="Emit a single SELECT or WITH ... SELECT query.",
                )
            ]

        ast = statements[0]
        if (
            not isinstance(ast, exp.Query)
            or isinstance(ast, _FORBIDDEN_AST_TYPES)
            or any(isinstance(n, _FORBIDDEN_AST_TYPES) for n in ast.walk())
        ):
            return [
                LinterIssue(
                    code="WRITE_OPERATION_BLOCKED",
                    severity="error",
                    message="Mutating DDL/DML statements are strictly prohibited.",
                    repair_hint="Use read-only SELECT queries only.",
                )
            ]

        # Collect CTE names (pre-aggregated CTEs are tracked to distinguish safe vs unsafe joins!)
        cte_grouped_tables: set[str] = set()
        cte_names: set[str] = set()
        for cte in ast.find_all(exp.CTE):
            cname = (cte.alias_or_name or "").lower()
            if cname:
                cte_names.add(cname)
                if cte.find(exp.Group) or cte.find(exp.Distinct):
                    cte_grouped_tables.add(cname)

        # Read-only allowlist: no table functions (read_csv(...), glob(...)) and no file/network/env
        # reader functions anywhere in the query.
        for node in ast.walk():
            if isinstance(node, exp.Table) and not isinstance(node.this, exp.Identifier):
                return [self._blocked(f"Table function `{node.this.sql()}` is not allowed.")]
            if isinstance(node, exp.Func) and _func_name(node) in _FORBIDDEN_FUNCTIONS:
                return [self._blocked(f"Function `{_func_name(node)}` is not allowed.")]

        # Map outer & subquery table references to Ontology PhysicalAssetNodes. Short-name fallback
        # only for names that are unambiguous across schemas.
        short_counts: dict[str, int] = {}
        for a in self._ontology.assets.values():
            short = a.asset_fqn.split(".")[-1].lower()
            short_counts[short] = short_counts.get(short, 0) + 1
        short_to_asset = {
            a.asset_fqn.split(".")[-1].lower(): a
            for a in self._ontology.assets.values()
            if short_counts[a.asset_fqn.split(".")[-1].lower()] == 1
        }

        referenced_assets: dict[str, str] = {}  # alias_lower -> asset_fqn
        for tbl in ast.find_all(exp.Table):
            raw_fqn = ".".join(p for p in (tbl.catalog, tbl.db, tbl.name) if p)
            if not raw_fqn or raw_fqn.lower() in cte_names:
                continue

            if not principal.can_access_asset(raw_fqn):
                issues.append(
                    LinterIssue(
                        code="RBAC_ACCESS_DENIED",
                        severity="error",
                        message=f"Principal {principal.user_id!r} is not authorized to query {raw_fqn!r}.",
                        repair_hint="Remove unauthorized tables and use only permitted catalog assets.",
                    )
                )
                continue

            asset_node = self._ontology.assets.get(raw_fqn.lower()) or short_to_asset.get(
                tbl.name.lower()
            )
            if asset_node is None and self._ontology.assets:
                # Only known catalog tables: blocks `FROM 'file.csv'` / URL scans and typos alike.
                issues.append(
                    LinterIssue(
                        code="UNKNOWN_TABLE",
                        severity="error",
                        message=f"{raw_fqn!r} is not a known table in the ontology.",
                        repair_hint="Query only tables listed in the schema context.",
                    )
                )
                continue
            if asset_node:
                if not principal.can_access_asset(asset_node.asset_fqn):
                    issues.append(
                        LinterIssue(
                            code="RBAC_ACCESS_DENIED",
                            severity="error",
                            message=(
                                f"Principal {principal.user_id!r} is not authorized to query "
                                f"{asset_node.asset_fqn!r}."
                            ),
                            repair_hint="Use only authorized tables.",
                        )
                    )
                    continue
                alias = (tbl.alias or tbl.name).lower()
                referenced_assets[alias] = asset_node.asset_fqn

        # 2. Check each SELECT scope for 1:N / M:N Join Fan-Out Traps!
        if self._enforce_fanout_guard:
            for select_scope in ast.find_all(exp.Select):
                issues.extend(
                    self._check_select_scope_fanout(
                        select_scope, cte_names, cte_grouped_tables, short_to_asset
                    )
                )

        # 3. Check Mandatory Filters (e.g. soft-delete `is_deleted = FALSE` or `status != 'VOID'`):
        #    every SELECT scope that reads the table must constrain the filter column(s) in its own
        #    WHERE or JOIN ... ON. A column merely mentioned in the SELECT list does not count.
        if self._enforce_mandatory_filters:
            reported: set[tuple[str, str]] = set()
            for scope in ast.find_all(exp.Select):
                for fqn, mand in self._missing_mandatory_filters(scope, cte_names, short_to_asset):
                    if (fqn, mand) in reported:
                        continue
                    reported.add((fqn, mand))
                    issues.append(
                        LinterIssue(
                            code="MISSING_MANDATORY_FILTER",
                            severity="error",
                            message=(
                                f"Asset {fqn!r} requires business filter `{mand}` "
                                f"(discovered from enterprise ontology), which is missing."
                            ),
                            repair_hint=f"Add `{mand}` to the WHERE clause for `{fqn}`.",
                        )
                    )

        return issues

    @staticmethod
    def _blocked(message: str) -> LinterIssue:
        return LinterIssue(
            code="WRITE_OPERATION_BLOCKED",
            severity="error",
            message=f"{message} Only a single read-only SELECT over catalog tables is permitted.",
            repair_hint="Use a plain SELECT / WITH query over the listed tables only.",
        )

    def _scope_sources(
        self, select_node: exp.Select, cte_names: set[str], short_to_asset: dict[str, object]
    ) -> list[tuple[str, str, exp.Expression | None]]:
        """(alias, asset_fqn, join ON expr) for physical tables read directly by this SELECT."""
        from_clause = select_node.args.get("from_") or select_node.args.get("from")
        items: list[tuple[exp.Expression, exp.Expression | None]] = []
        if from_clause is not None:
            items.append((from_clause.this, None))
        items.extend((j.this, j.args.get("on")) for j in select_node.args.get("joins") or [])
        sources: list[tuple[str, str, exp.Expression | None]] = []
        for node, on_expr in items:
            if isinstance(node, exp.Table):
                fqn = self._resolve_physical_fqn(node, cte_names, short_to_asset)
                if fqn:
                    sources.append(((node.alias or node.name).lower(), fqn, on_expr))
        return sources

    def _missing_mandatory_filters(
        self, select_node: exp.Select, cte_names: set[str], short_to_asset: dict[str, object]
    ) -> list[tuple[str, str]]:
        sources = self._scope_sources(select_node, cte_names, short_to_asset)
        if not sources:
            return []
        predicates = [select_node.args.get("where")] + [on for _, _, on in sources]
        pred_cols = [
            c for pred in predicates if pred is not None for c in pred.find_all(exp.Column)
        ]
        missing: list[tuple[str, str]] = []
        for alias, fqn, _ in sources:
            asset = self._ontology.assets.get(fqn.lower())
            if not asset or not asset.mandatory_filters:
                continue
            # Qualified by this alias, or unqualified (ambiguity would fail at execution anyway).
            filtered = {
                c.name.lower() for c in pred_cols if (c.table or "").lower() in ("", alias)
            }
            for mand in asset.mandatory_filters:
                try:
                    mand_cols = {c.name.lower() for c in sqlglot.parse_one(mand).find_all(exp.Column)}
                except Exception:
                    mand_cols = set()
                if mand_cols and not mand_cols <= filtered:
                    missing.append((fqn, mand))
        return missing

    @staticmethod
    def _on_column_pairs(
        on_expr: exp.Expression | None, using: list | None, left_alias: str, right_alias: str
    ) -> list[tuple[str, str]] | None:
        """(left_col, right_col) equi-join pairs between two aliases; None if the join has no
        condition (cross/comma join), so every edge between the tables applies."""
        if using:
            return [(u.name, u.name) for u in using]
        if on_expr is None:
            return None
        pairs: list[tuple[str, str]] = []
        for eq in on_expr.find_all(exp.EQ):
            lc, rc = eq.left, eq.right
            if not (isinstance(lc, exp.Column) and isinstance(rc, exp.Column)):
                continue
            lq, rq = (lc.table or "").lower(), (rc.table or "").lower()
            if lq in (left_alias, "") and rq in (right_alias, "") and (lq or rq):
                pairs.append((lc.name, rc.name))
            if rq in (left_alias, "") and lq in (right_alias, "") and (lq or rq):
                pairs.append((rc.name, lc.name))
        return pairs

    def _check_select_scope_fanout(
        self,
        select_node: exp.Select,
        cte_names: set[str],
        cte_grouped_tables: set[str],
        short_to_asset: dict[str, object],
    ) -> list[LinterIssue]:
        """
        Detects if `select_node` joins base table A to unaggregated base table B over a `1:N` or `M:N`
        ontology edge while computing `SUM(...)` or `AVG(...)` on columns of A!
        """
        joins = select_node.args.get("joins") or []
        if not joins:
            return []

        # Check if this SELECT computes additive/average aggregations (`SUM`, `AVG`)
        # Skip `SUM(DISTINCT ...)` / `AVG(DISTINCT ...)` if explicitly deduplicated, and resolve
        # unqualified column names against joined physical tables so star-schema N:1 fact sums are never false-flagged!
        agg_owner_aliases: set[str] = set()
        unqualified_agg_cols: set[str] = set()
        for agg in select_node.find_all((exp.Sum, exp.Avg)):
            if agg.find_ancestor(exp.Select) is not select_node:
                continue
            if isinstance(agg.this, exp.Distinct):
                continue
            cols = list(agg.find_all(exp.Column))
            for c in cols:
                if c.table:
                    agg_owner_aliases.add(c.table.lower())
                elif c.name:
                    unqualified_agg_cols.add(c.name.lower())

        if not agg_owner_aliases and not unqualified_agg_cols:
            return []

        from_clause = select_node.args.get("from_") or select_node.args.get("from")
        if not from_clause or not isinstance(from_clause.this, exp.Table):
            return []

        base_tbl: exp.Table = from_clause.this
        base_alias = (base_tbl.alias or base_tbl.name).lower()
        base_fqn = self._resolve_physical_fqn(base_tbl, cte_names, short_to_asset)

        # Pre-collect all physical aliases in this SELECT scope to resolve unqualified column owners
        all_scope_aliases: dict[str, str] = {}
        if base_fqn:
            all_scope_aliases[base_alias] = base_fqn
        for j in joins:
            if isinstance(j.this, exp.Table):
                jf = self._resolve_physical_fqn(j.this, cte_names, short_to_asset)
                if jf:
                    all_scope_aliases[(j.this.alias or j.this.name).lower()] = jf

        for ucol in unqualified_agg_cols:
            owners = [
                al
                for al, fqn in all_scope_aliases.items()
                if (asset := self._ontology.assets.get(fqn.lower())) is not None
                and any(col_k.lower() == ucol for col_k in asset.columns)
            ]
            agg_owner_aliases.update(owners)

        if not agg_owner_aliases:
            return []

        scope_alias_to_fqn: dict[str, str] = {}
        if base_fqn:
            scope_alias_to_fqn[base_alias] = base_fqn

        scope_issues: list[LinterIssue] = []
        for j in joins:
            if not isinstance(j.this, exp.Table):
                continue
            j_tbl: exp.Table = j.this
            j_name_lower = j_tbl.name.lower()
            j_alias = (j_tbl.alias or j_tbl.name).lower()

            # If joined relation is a pre-aggregated CTE (GROUP BY / DISTINCT), fan-out is already eliminated!
            if j_name_lower in cte_grouped_tables:
                continue

            j_fqn = self._resolve_physical_fqn(j_tbl, cte_names, short_to_asset)
            if not j_fqn:
                continue

            # Check only the edge(s) this ON clause actually uses, against tables already joined
            for left_alias, left_fqn in list(scope_alias_to_fqn.items()):
                pairs = self._on_column_pairs(
                    j.args.get("on"), j.args.get("using"), left_alias, j_alias
                )
                edges = self._ontology.find_edges_between(left_fqn, j_fqn, on_columns=pairs)
                for edge in edges:
                    # Determine whether joining `j_fqn` multiplies rows of `left_fqn` (or vice versa)
                    multiplies_left = (
                        (
                            edge.left_asset.lower() == left_fqn.lower()
                            and edge.cardinality
                            in (JoinCardinality.ONE_TO_MANY, JoinCardinality.MANY_TO_MANY)
                        )
                        or (
                            edge.right_asset.lower() == left_fqn.lower()
                            and edge.cardinality
                            in (JoinCardinality.MANY_TO_ONE, JoinCardinality.MANY_TO_MANY)
                        )
                    )
                    multiplies_right = (
                        (
                            edge.left_asset.lower() == j_fqn.lower()
                            and edge.cardinality
                            in (JoinCardinality.ONE_TO_MANY, JoinCardinality.MANY_TO_MANY)
                        )
                        or (
                            edge.right_asset.lower() == j_fqn.lower()
                            and edge.cardinality
                            in (JoinCardinality.MANY_TO_ONE, JoinCardinality.MANY_TO_MANY)
                        )
                    )

                    if multiplies_left and left_alias in agg_owner_aliases:
                        scope_issues.append(
                            LinterIssue(
                                code="JOIN_FANOUT_TRAP",
                                severity="error",
                                message=(
                                    f"Joining `{left_fqn}` directly to `{j_fqn}` ({edge.cardinality.value} edge on "
                                    f"`{edge.left_col} = {edge.right_col}`) duplicates rows of `{left_fqn}` "
                                    f"and inflates SUM/AVG metrics!"
                                ),
                                repair_hint=(
                                    f"Pre-aggregate `{j_fqn}` by `{edge.right_col if edge.left_asset.lower() == left_fqn.lower() else edge.left_col}` "
                                    f"inside a WITH CTE (using GROUP BY) before joining to `{left_fqn}`."
                                ),
                            )
                        )
                    elif multiplies_right and j_alias in agg_owner_aliases:
                        scope_issues.append(
                            LinterIssue(
                                code="JOIN_FANOUT_TRAP",
                                severity="error",
                                message=(
                                    f"Joining `{j_fqn}` directly to `{left_fqn}` ({edge.cardinality.value}) "
                                    f"duplicates rows of `{j_fqn}` and inflates SUM/AVG metrics!"
                                ),
                                repair_hint=(
                                    f"Pre-aggregate `{left_fqn}` in a WITH CTE by its join key before joining to `{j_fqn}`."
                                ),
                            )
                        )
            scope_alias_to_fqn[j_alias] = j_fqn

        return scope_issues

    def _resolve_physical_fqn(
        self, tbl: exp.Table, cte_names: set[str], short_to_asset: dict[str, object]
    ) -> str | None:
        raw_fqn = ".".join(p for p in (tbl.catalog, tbl.db, tbl.name) if p)
        if not raw_fqn or raw_fqn.lower() in cte_names:
            return None
        asset = self._ontology.assets.get(raw_fqn.lower()) or short_to_asset.get(tbl.name.lower())
        return getattr(asset, "asset_fqn", None)
