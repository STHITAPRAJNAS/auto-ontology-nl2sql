"""Cross-Provider Federated Query Executor (concurrent pushdown -> zero-copy PyArrow join in DuckDB)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

import pyarrow as pa
import sqlglot.expressions as exp

from ..identifiers import NameIndex, ascii_lower, name_key, table_name, to_table
from ..models import AuthPrincipal
from ..ontology.ast_linter import (
    AccessRefusal,
    UnnamedTableError,
    engine_text,
    parse_statements,
    physical_tables,
    pin_tables,
    rendering,
)
from ..ontology.graph import EnterpriseOntologyGraph
from .base import DataPlatformPort, ProviderRegistry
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

    def __init__(self, registry: ProviderRegistry, ontology: EnterpriseOntologyGraph | None = None) -> None:
        """`ontology`: the one the linter checks against; with it, every reference to a known table
        runs as exactly the stored name (`pin_sql` adds missing qualifiers and drops extra ones)."""
        self._registry = registry
        self._ontology = ontology

    def pin_sql(self, sql: str, dialect: str | None) -> tuple[str, exp.Expression]:
        """`sql` (one statement) with each reference to a known table qualified as the table the
        linter matched (`ast_linter.pin_tables`; unchanged text when nothing needs it), and its
        tree. Raises (ValueError) on text that is not one statement or cannot be written back."""
        statements = parse_statements(sql, dialect)
        if len(statements) != 1:
            raise ValueError("expected exactly one SQL statement")
        ast = statements[0]
        if (index := self._index(dialect)) is not None and pin_tables(ast, dialect, index):
            with rendering(dialect):
                sql = ast.sql(dialect=dialect)
        return sql, ast

    def prepare(self, sql: str, dialect: str | None) -> tuple[str, exp.Expression, list[tuple[exp.Table, str, DataPlatformPort]]]:
        """The one step between the linter and any engine (the guardrail's dry run and execution):
        the pinned text (`pin_sql`), its tree, and (node, name under its provider's rules,
        provider) for every table it reads. Raises like `pin_sql`."""
        sql, ast = self.pin_sql(sql, dialect)
        return sql, ast, [(tbl, *self.route(tbl, dialect)) for _, tbl in physical_tables(ast, dialect)]

    def _index(self, dialect: str | None) -> NameIndex | None:
        """The ontology's tables under each provider's name rules: its own (set by the harvest),
        else the registry's, as the engine's linter matches them (`registry.dialect_of`)."""
        if self._ontology is None:
            return None
        return self._ontology.name_index(dialect, self._ontology.provider_dialect or self._registry.dialect_of)

    def route(self, tbl: exp.Table, dialect: str | None) -> tuple[str, DataPlatformPort]:
        """(name under its provider's rules, provider) for the table `tbl` names: a known table
        runs on the provider that owns it in the ontology (the one the linter judged), however
        the registry would route its name; an uncatalogued one by `registry.resolve_table`."""
        if (index := self._index(dialect)) is not None:
            name, asset, _ = index.lookup(tbl, dialect)
            if asset is not None:
                return name, self._registry.get(asset.provider_id)
        return self._registry.resolve_table(tbl, dialect)

    def detect_providers_in_sql(self, sql: str, read_dialect: str | None = None) -> dict[str, str]:
        """`table name -> provider_id` for every physical table (not CTEs) `prepare` resolves."""
        return {name: adapter.provider_id for _, name, adapter in self.prepare(sql, read_dialect)[2]}

    def _engine_for_dialect(self, dialect: str | None) -> DataPlatformPort:
        """Zero-table SQL runs where its CTE rules were checked: a provider of the linted
        dialect, else the default (whose own view `deny_unapproved_reads` then checks)."""
        default = self._registry.get(None)
        if default.capabilities.sqlglot_dialect == dialect:
            return default
        return next((a for a in self._registry.all_providers()
                     if a.capabilities.sqlglot_dialect == dialect), default)

    @staticmethod
    def deny_unapproved_reads(
        sql: str, adapter: DataPlatformPort, approved: Iterable[str], principal: AuthPrincipal
    ) -> str:
        """The execution gate. Renders `sql` (the adapter's dialect) once into the text its engine
        runs (`adapter.engine_sql`) and checks THAT text re-read in the engine's dialect: refuse a
        function, cast or table source the rules refuse there, a table the caller may not read
        (`check_engine_sql`), or one the access check (`approved`, from the linted dialect) did
        not see. Returns the text to hand to `execute_arrow` / `dry_run_and_estimate_cost`
        unchanged. A parse or scope error raises, so this fails closed."""
        run_sql = adapter.engine_sql(sql)
        case = adapter.capabilities.sqlglot_dialect  # the rules `check_engine_sql` names by
        seen = {name_key(name, case) for name in approved}
        reads = {name for name, _ in adapter.check_engine_sql(run_sql, principal)}
        bad = sorted(n for n in reads if name_key(n, case) not in seen)
        if bad:
            raise AccessRefusal(
                f"RBAC_ACCESS_DENIED: on {adapter.provider_id} ({adapter.engine_dialect}) this SQL reads "
                f"{bad}, which the access check did not approve."
            )
        return run_sql

    def _pushdown_table(self, tbl: exp.Table, pid: str, dialect: str | None) -> exp.Table:
        """What provider `pid` reads for `tbl`: a known table's stored full name, so the remote
        engine never fills a qualifier from its session defaults (refused if `pid` does not own
        it: never shortened); an uncatalogued one as written (identifiers keep their quoting and
        case), less a provider-id prefix. An AST, so no name is spliced into SQL text."""
        asset = index.lookup(tbl, dialect)[1] if (index := self._index(dialect)) is not None else None
        if asset is not None:
            if asset.provider_id != pid:
                raise AccessRefusal(f"RBAC_ACCESS_DENIED: {asset.asset_fqn} is not a table of {pid}.")
            return to_table(asset.asset_fqn)
        parts = [tbl.args.get(k) for k in ("catalog", "db", "this")]
        parts = [p.copy() for p in parts if p is not None and p.name]
        if len(parts) > 1 and ascii_lower(parts[0].name) == ascii_lower(pid):
            parts = parts[1:]
        return exp.Table(this=parts[-1], db=parts[-2] if len(parts) > 1 else None,
                         catalog=parts[-3] if len(parts) > 2 else None)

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
        sql, ast, resolved = self.prepare(sql, source_dialect)
        table_providers = {name: adapter.provider_id for _, name, adapter in resolved}
        unique_providers = sorted(set(table_providers.values()))

        if len(unique_providers) <= 1:
            adapter = (self._registry.get(unique_providers[0]) if unique_providers
                       else self._engine_for_dialect(source_dialect))
            run_sql = self.deny_unapproved_reads(sql, adapter, table_providers, principal)
            tbl = await adapter.execute_arrow(run_sql, principal=principal, row_limit=final_row_limit)
            return tbl, [adapter.provider_id]

        # Cross-provider execution: extract needed columns per remote table, push down concurrently,
        # register Arrow tables in an ephemeral in-memory DuckDB instance, and rewrite table refs.
        denied = sorted(name for _, name, adapter in resolved
                        if not principal.can_access_asset(name, dialect=adapter.capabilities.sqlglot_dialect,
                                                          known=adapter.known_tables))
        if denied:
            raise AccessRefusal(f"RBAC_ACCESS_DENIED: this SQL reads {denied}.")

        subplans: dict[tuple, FederatedSubqueryPlan] = {}  # (provider, name_key) -> plan
        node_plans: dict[int, FederatedSubqueryPlan] = {}  # id(Table node) -> its pushdown view
        pushed: dict[str, str] = {}  # pushdown view -> the table name it reads
        for tbl, name, adapter in resolved:
            pid, dialect = adapter.provider_id, adapter.capabilities.sqlglot_dialect
            plan_key = (pid, name_key(name, dialect))
            if plan_key not in subplans:
                safe_view = f"_fed_{len(subplans)}_{re.sub(r'[^a-zA-Z0-9_]', '_', name)}"
                table = self._pushdown_table(tbl, pid, source_dialect)
                pushed[safe_view] = table_name(table, dialect)
                subplans[plan_key] = FederatedSubqueryPlan(
                    alias_view_name=safe_view,
                    provider_id=pid,
                    pushdown_sql=exp.select("*").from_(table).sql(dialect=dialect),
                )
            node_plans[id(tbl)] = subplans[plan_key]

        async def _fetch_one(plan: FederatedSubqueryPlan) -> tuple[str, pa.Table]:
            adapter = self._registry.get(plan.provider_id)
            run_sql = self.deny_unapproved_reads(plan.pushdown_sql, adapter, [pushed[plan.alias_view_name]], principal)
            arrow_tbl = await adapter.execute_arrow(run_sql, principal=principal, row_limit=pushdown_row_limit)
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
            if isinstance(node, exp.Table) and (plan := node_plans.get(id(node))) is not None:
                return exp.table_(plan.alias_view_name, alias=node.alias or node.name)
            return node

        rewritten_ast = ast.transform(_rewrite_table_nodes, copy=False)  # keeps node ids
        federated_duck_sql = engine_text(rewritten_ast, "duckdb")
        # The ephemeral DuckDB holds only the pushdown views; anything else it would read (a CTE
        # name DuckDB does not bind as one) was never approved.
        views = {p.alias_view_name.lower() for p in subplans.values()}
        ephemeral_duck.known_tables = {(v,) for v in views}
        join_principal = principal.model_copy(update={"allowed_catalogs": tuple(sorted(views))})
        try:
            # The join may read only the pushdown views, which were fetched as the caller.
            duck_reads = ephemeral_duck.check_engine_sql(federated_duck_sql, join_principal)
        except UnnamedTableError as exc:
            raise UnnamedTableError(f"{exc} The cross-provider join runs this SQL in DuckDB, which does "
                                    "not allow it; rewrite it so each provider's tables are read without it.") from exc
        except AccessRefusal as exc:  # a name the join does not bind, e.g. a CTE DuckDB cannot resolve
            raise AccessRefusal(f"{exc} The cross-provider join reads only each provider's tables; "
                                "rewrite it so every other name is a CTE or alias it defines.") from exc
        stray = sorted({n.lower() for n, _ in duck_reads} - views)
        if stray:
            raise AccessRefusal(f"RBAC_ACCESS_DENIED: the federated join would read {stray}.")
        final_arrow = await ephemeral_duck.execute_arrow(
            federated_duck_sql,
            principal=join_principal,
            row_limit=final_row_limit,
        )
        if partial_inputs:
            final_arrow = mark_truncated(final_arrow, True)
        return final_arrow, unique_providers
