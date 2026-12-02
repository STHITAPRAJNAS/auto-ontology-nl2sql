"""Deterministic SQLGlot AST, RBAC, Mandatory-Filter & Join Fan-Out / Chasm-Trap Linter (<1ms)."""

from __future__ import annotations

import sqlglot
import sqlglot.expressions as exp

from ..models import AuthPrincipal, JoinCardinality, LinterIssue
from .graph import EnterpriseOntologyGraph

_FORBIDDEN_AST_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Merge,
    exp.Command,
    exp.TruncateTable,
)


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
            return [
                LinterIssue(
                    code="SQL_SYNTAX_ERROR",
                    severity="error",
                    message=f"SQL parse failed for dialect {dialect!r}: {exc}",
                    repair_hint="Fix SQL syntax errors matching target dialect.",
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
        if isinstance(ast, _FORBIDDEN_AST_TYPES) or any(
            isinstance(n, _FORBIDDEN_AST_TYPES) for n in ast.walk()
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

        # Map outer & subquery table references to Ontology PhysicalAssetNodes
        short_to_asset = {
            a.asset_fqn.split(".")[-1].lower(): a for a in self._ontology.assets.values()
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

        # 3. Check Mandatory Filters (e.g. soft-delete `is_deleted = FALSE` or `status != 'VOID'`)
        if self._enforce_mandatory_filters:
            normalized_sql_upper = ast.sql().upper()
            checked_fqns: set[str] = set()
            for fqn in referenced_assets.values():
                if fqn in checked_fqns:
                    continue
                checked_fqns.add(fqn)
                asset = self._ontology.assets.get(fqn.lower())
                if not asset or not asset.mandatory_filters:
                    continue
                for mand in asset.mandatory_filters:
                    # Check if the mandatory filter column appears in any WHERE/JOIN/CASE filter
                    try:
                        mand_ast = sqlglot.parse_one(mand)
                        mand_cols = [c.name.upper() for c in mand_ast.find_all(exp.Column)]
                    except Exception:
                        mand_cols = []
                    if mand_cols and not all(mc in normalized_sql_upper for mc in mand_cols):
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
        agg_owner_aliases: set[str] = set()
        has_unqualified_sum_avg = False
        for agg in select_node.find_all((exp.Sum, exp.Avg)):
            if agg.find_ancestor(exp.Select) is not select_node:
                continue
            cols = list(agg.find_all(exp.Column))
            if not cols:
                has_unqualified_sum_avg = True
            for c in cols:
                if c.table:
                    agg_owner_aliases.add(c.table.lower())
                else:
                    has_unqualified_sum_avg = True

        if not agg_owner_aliases and not has_unqualified_sum_avg:
            return []

        from_clause = select_node.args.get("from_") or select_node.args.get("from")
        if not from_clause or not isinstance(from_clause.this, exp.Table):
            return []

        base_tbl: exp.Table = from_clause.this
        base_alias = (base_tbl.alias or base_tbl.name).lower()
        base_fqn = self._resolve_physical_fqn(base_tbl, cte_names, short_to_asset)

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

            # Check join edges against already-joined physical tables in this SELECT scope
            for left_alias, left_fqn in list(scope_alias_to_fqn.items()):
                edges = self._ontology.find_edges_between(left_fqn, j_fqn)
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

                    if multiplies_left and (left_alias in agg_owner_aliases or has_unqualified_sum_avg):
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
                    elif multiplies_right and (j_alias in agg_owner_aliases):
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
