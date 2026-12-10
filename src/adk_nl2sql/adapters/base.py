"""Hexagonal DataPlatformPort and ProviderRegistry for multi-engine NL2SQL."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Hashable, Sequence

import pyarrow as pa
import sqlglot
import sqlglot.expressions as exp

from ..identifiers import (
    Defaults,
    NameIndex,
    ascii_lower,
    name_key,
    table_name,
    table_parts,
)
from ..models import (
    AuthPrincipal,
    CanonicalMetric,
    ColumnValueSketch,
    DryRunDiagnostics,
    HistoricalQueryEvent,
    LineageEdge,
    ProviderCapabilities,
    SyncReport,
    TableMetadata,
)


class DataPlatformPort(ABC):
    """Hexagonal port isolating Google ADK NL2SQL agents from database-specific APIs. Execution
    takes engine text only and enforces the caller's grants itself (`check_engine_sql`)."""

    # The `name_key`s of this provider's known tables (`AuthPrincipal.can_access_asset`'s
    # `known`), set by the engine from its ontology (on shared adapters: the last engine built
    # wins); none known: one-part grants cover nothing.
    known_tables: Collection[tuple[str, ...]] = ()

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        raise NotImplementedError

    @property
    def provider_id(self) -> str:
        return self.capabilities.provider_id

    @property
    def local_backing(self) -> DataPlatformPort | None:
        """The in-process DuckDB that runs this provider's SQL in local mode (None: the real engine)."""
        return None

    def default_qualifiers(self) -> Defaults | None:
        """(catalog or database, schema) this provider's engine completes a short table name
        with, each as the engine stores it, read from its connection or configuration; None (or
        a None part) where it cannot know. A reference qualified past a stored name names it
        only with these (`NameIndex`)."""
        return None

    # --- Plane 1: Auto-Ontology Harvesting, Telemetry & Statistical Profiling ---

    @abstractmethod
    async def harvest_catalog_metadata(
        self, schemas: Sequence[str] | None = None
    ) -> Sequence[TableMetadata]:
        raise NotImplementedError

    @abstractmethod
    async def harvest_query_history(
        self, limit: int = 500
    ) -> Sequence[HistoricalQueryEvent]:
        raise NotImplementedError

    @abstractmethod
    async def harvest_lineage_edges(self) -> Sequence[LineageEdge]:
        raise NotImplementedError

    @abstractmethod
    async def profile_columns(
        self, asset_fqn: str, columns: Sequence[str] | None = None
    ) -> Sequence[ColumnValueSketch]:
        raise NotImplementedError

    @abstractmethod
    async def sync_semantic_layer(
        self,
        metrics: Sequence[CanonicalMetric],
        import_payload: str | None = None,
    ) -> tuple[SyncReport, list[CanonicalMetric]]:
        """Bi-directionally exports CanonicalMetrics to native YAML/Views and imports native specs."""
        raise NotImplementedError

    # --- Plane 2: Dialect Compilation, Cost Guardrails & OBO Arrow Execution ---

    def transpile_sql(self, sql: str, source_dialect: str | None = None) -> str:
        """Transpiles canonical SQLGlot IR (or another dialect) into this provider's native SQL."""
        target = self.capabilities.sqlglot_dialect
        parsed = sqlglot.parse_one(sql, read=source_dialect)
        return parsed.sql(dialect=target)

    @property
    def engine_dialect(self) -> str | None:
        """The dialect of the engine that runs this provider's SQL (a local DuckDB backing: duckdb)."""
        return "duckdb" if self.local_backing is not None else self.capabilities.sqlglot_dialect

    def engine_sql(self, sql: str, source_dialect: str | None = None) -> str:
        """The one text the engine runs for `sql` (read in `source_dialect`, default this
        provider's): rendered once here, settled (`engine_text`). `execute_arrow` and
        `dry_run_and_estimate_cost` take only this text, re-check it (`check_engine_sql`) and run
        it unchanged."""
        from ..ontology.ast_linter import (  # lazy: the ontology package imports this one
            engine_text,
            rendering,
        )

        with rendering(self.engine_dialect):
            native = self.transpile_sql(sql, source_dialect or self.capabilities.sqlglot_dialect)
        return engine_text(native, self.engine_dialect, read=self.capabilities.sqlglot_dialect)

    def check_engine_sql(self, sql: str, principal: AuthPrincipal) -> list[tuple[str, exp.Table]]:
        """The tables engine text `sql` reads, as the engine reads it. Raises AccessRefusal on text
        that is not engine text (not settled: pass it through `engine_sql` first), on a function,
        cast or table source the rules refuse, when the ontology has any table (`known_tables` is
        truthy, even if none is this provider's), on a reference that is not exactly a stored name
        (the engine, not the check, would pick the table), and on a table `principal` is not granted (by the linter's rule, with this provider's
        `known_tables`), so nothing unchecked runs, however the text was built."""
        from ..ontology.ast_linter import AccessRefusal, physical_tables

        tree = sqlglot.parse_one(sql, read=self.engine_dialect)
        if tree.sql(dialect=self.engine_dialect) != sql:  # engine text writes back unchanged
            raise AccessRefusal("NOT_ENGINE_TEXT: not engine text (a caller bug); pass the SQL through "
                                "adapter.engine_sql() first.")
        # Names as this provider's engine resolves them (a local backing stands in for it).
        case = self.capabilities.sqlglot_dialect
        reads = [(table_name(t, case), t) for _, t in physical_tables(tree, self.engine_dialect)]
        # With a catalog, only stored names run (the pin writes them): a name qualified more or
        # less than the stored one would be completed by the engine's session defaults.
        known = self.known_tables
        unstored = sorted({n for n, _ in reads if known and name_key(n, case) not in known})
        if unstored:
            raise AccessRefusal(f"RBAC_ACCESS_DENIED: on {self.provider_id} this SQL names {unstored}, which is not "
                                "a stored table name; name the table exactly as catalogued.")
        denied = sorted({n for n, _ in reads if not principal.can_access_asset(n, dialect=case,
                                                                              known=self.known_tables)})
        if denied:
            raise AccessRefusal(f"RBAC_ACCESS_DENIED: on {self.provider_id} this SQL reads {denied}, "
                                f"which {principal.user_id!r} is not granted.")
        return reads

    # Contract for both methods below. Callers pass engine text: `engine_sql(..)` output, or the
    # gate's (`FederatedQueryExecutor.deny_unapproved_reads`). Implementations call
    # `check_engine_sql(sql, principal)` first and run that text unchanged: no transpile or
    # re-render; a local backing gets the same text (and checks it again). Only fixed wrappers
    # around the one statement (row limit, EXPLAIN) may be added.
    @abstractmethod
    async def dry_run_and_estimate_cost(
        self, sql: str, principal: AuthPrincipal
    ) -> DryRunDiagnostics:
        """Plan engine text `sql` as `principal` (see the contract above); never raises."""
        raise NotImplementedError

    @abstractmethod
    async def execute_arrow(
        self, sql: str, principal: AuthPrincipal, row_limit: int = 500
    ) -> pa.Table:
        """Run engine text `sql` as `principal` (see the contract above)."""
        raise NotImplementedError


class ProviderRegistry:
    """Thread-safe registry mapping provider_ids and physical assets to DataPlatformPort instances."""

    def __init__(self) -> None:
        self._providers: dict[str, DataPlatformPort] = {}
        self._bound: dict[str, str] = {}  # bound asset name -> provider_id
        self._index: NameIndex | None = None
        self._default_provider_id: str | None = None

    def register(self, adapter: DataPlatformPort, *, is_default: bool = False) -> None:
        pid = adapter.provider_id
        self._providers[pid] = adapter
        self._index = None
        if is_default or self._default_provider_id is None:
            self._default_provider_id = pid

    def bind_asset(self, asset_fqn: str, provider_id: str) -> None:
        self._bound[asset_fqn] = provider_id
        self._index = None

    def get(self, provider_id: str | None = None) -> DataPlatformPort:
        target = provider_id or self._default_provider_id
        if not target or target not in self._providers:
            raise KeyError(f"Unknown data platform provider_id={target!r}")
        return self._providers[target]

    def defaults_of(self, provider_id: Hashable) -> Defaults | None:
        """`default_qualifiers` of a registered provider; None for any other."""
        adapter = self._providers.get(provider_id) if isinstance(provider_id, str) else None
        return adapter.default_qualifiers() if adapter else None

    def dialect_of(self, provider_id: str) -> str | None:
        """The dialect whose name rules `provider_id`'s tables follow; KeyError if unknown."""
        return self._providers[provider_id].capabilities.sqlglot_dialect

    def resolve_table(self, tbl: exp.Table, dialect: str | None) -> tuple[str, DataPlatformPort]:
        """The provider that holds the table `tbl` (read in `dialect`) names, and the table's name
        under that provider's rules (`identifiers`): a bound asset's provider, else the provider
        whose id is the name's first part, else the default."""
        if self._index is None:
            self._index = NameIndex(self.defaults_of)
            for name, pid in self._bound.items():
                if pid in self._providers:
                    self._index.add(name, pid, self.dialect_of(pid), pid)
        name, pid, _ = self._index.lookup(tbl, dialect)
        if pid is not None:
            return name, self.get(pid)
        parts = table_parts(tbl)
        first = ascii_lower(parts[0][0]) if len(parts) > 1 else ""
        adapter = self.get(first if first in self._providers else None)
        return table_name(tbl, adapter.capabilities.sqlglot_dialect), adapter

    def all_providers(self) -> list[DataPlatformPort]:
        return list(self._providers.values())
