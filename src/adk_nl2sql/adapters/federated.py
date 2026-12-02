"""Cross-Provider Federated Query Executor (concurrent pushdown -> zero-copy PyArrow join in DuckDB)."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass

import pyarrow as pa
import sqlglot
import sqlglot.expressions as exp

from ..models import AuthPrincipal
from .base import ProviderRegistry
from .duckdb_adapter import DuckDBAdapter, is_truncated, mark_truncated

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FederatedSubqueryPlan:
    alias_view_name: str
    provider_id: str
    pushdown_sql: str


class FederatedQueryExecutor:
    """
    Executes queries spanning multiple cloud data platforms (e.g. Databricks + Snowflake + Postgres)
    when neither Genie nor Cortex Analyst can join across cloud boundaries:
      1. Identifies each physical table's `provider_id` from `ProviderRegistry`.
      2. Dispatches pushdown subqueries concurrently via `asyncio.gather` using the user's OBO identity.
      3. Registers returned `pyarrow.Table` batches zero-copy into an ephemeral `DuckDBAdapter`
         and runs the final join + post-aggregation in milliseconds.
    """

    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry

    def detect_providers_in_sql(self, sql: str, read_dialect: str | None = None) -> dict[str, str]:
        """Returns mapping of `table_fqn -> provider_id` for all physical base tables (excluding CTEs)."""
        ast = sqlglot.parse_one(sql, read=read_dialect)
        cte_names = {
            cte.alias_or_name.lower()
            for cte in ast.find_all(exp.CTE)
            if cte.alias_or_name
        }
        table_to_provider: dict[str, str] = {}
        for tbl in ast.find_all(exp.Table):
            fqn = ".".join(p for p in (tbl.catalog, tbl.db, tbl.name) if p)
            if not fqn or fqn.lower() in cte_names:
                continue
            adapter = self._registry.resolve_for_asset(fqn)
            table_to_provider[fqn] = adapter.provider_id
        return table_to_provider

    async def execute_federated_sql(
        self,
        sql: str,
        principal: AuthPrincipal,
        source_dialect: str | None = None,
        pushdown_row_limit: int | None = 50_000,
        final_row_limit: int | None = 500,
    ) -> tuple[pa.Table, list[str]]:
        """
        Runs single-provider SQL directly or cross-provider SQL via parallel Arrow pushdown + DuckDB.
        Limits are configurable (None = unbounded). Truncation is never silent: the returned table
        is flagged (`adapters.duckdb_adapter.is_truncated(tbl)`). If any pushdown input was capped,
        the federated join/aggregate ran on partial data, so the result is flagged truncated too.
        """
        table_providers = self.detect_providers_in_sql(sql, read_dialect=source_dialect)
        unique_providers = sorted(set(table_providers.values()))

        if len(unique_providers) <= 1:
            target_pid = unique_providers[0] if unique_providers else None
            adapter = self._registry.get(target_pid)
            tbl = await adapter.execute_arrow(sql, principal=principal, row_limit=final_row_limit)
            return tbl, [adapter.provider_id]

        # Cross-provider execution: extract needed columns per remote table, push down concurrently,
        # register Arrow tables in an ephemeral in-memory DuckDB instance, and rewrite table refs.
        ast = sqlglot.parse_one(sql, read=source_dialect)
        cte_names = {
            cte.alias_or_name.lower()
            for cte in ast.find_all(exp.CTE)
            if cte.alias_or_name
        }

        subplans: dict[str, FederatedSubqueryPlan] = {}
        for idx, (fqn, pid) in enumerate(table_providers.items()):
            safe_view = f"_fed_{idx}_{re.sub(r'[^a-zA-Z0-9_]', '_', fqn)}"
            # Strip provider prefix if asset_fqn was prefixed with provider_id
            physical_table = fqn
            if physical_table.lower().startswith(f"{pid.lower()}."):
                physical_table = physical_table[len(pid) + 1 :]
            subplans[fqn.lower()] = FederatedSubqueryPlan(
                alias_view_name=safe_view,
                provider_id=pid,
                pushdown_sql=f"SELECT * FROM {physical_table}",
            )

        async def _fetch_one(plan: FederatedSubqueryPlan) -> tuple[str, pa.Table]:
            adapter = self._registry.get(plan.provider_id)
            arrow_tbl = await adapter.execute_arrow(
                plan.pushdown_sql,
                principal=principal,
                row_limit=pushdown_row_limit,
            )
            return plan.alias_view_name, arrow_tbl

        fetched = await asyncio.gather(*(_fetch_one(p) for p in subplans.values()))
        partial_inputs = [name for name, tbl in fetched if is_truncated(tbl)]
        if partial_inputs:
            logger.warning(
                "Federated pushdown hit pushdown_row_limit=%s for %s; result is incomplete",
                pushdown_row_limit,
                partial_inputs,
            )

        ephemeral_duck = DuckDBAdapter(provider_id="ephemeral_federation")
        for view_name, arrow_tbl in fetched:
            ephemeral_duck.register_arrow_table(view_name, arrow_tbl)

        def _rewrite_table_nodes(node: exp.Expression) -> exp.Expression:
            if isinstance(node, exp.Table):
                fqn = ".".join(p for p in (node.catalog, node.db, node.name) if p)
                if fqn.lower() not in cte_names and fqn.lower() in subplans:
                    plan = subplans[fqn.lower()]
                    alias = node.alias or node.name
                    return exp.table_(plan.alias_view_name, alias=alias)
            return node

        rewritten_ast = ast.transform(_rewrite_table_nodes)
        federated_duck_sql = rewritten_ast.sql(dialect="duckdb")
        final_arrow = await ephemeral_duck.execute_arrow(
            federated_duck_sql,
            principal=principal,
            row_limit=final_row_limit,
        )
        if partial_inputs:
            final_arrow = mark_truncated(final_arrow, True)
        return final_arrow, unique_providers
