"""Hexagonal DataPlatformPort and ProviderRegistry for multi-engine NL2SQL."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pyarrow as pa
import sqlglot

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
    """Hexagonal port isolating Google ADK NL2SQL agents from database-specific APIs."""

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        raise NotImplementedError

    @property
    def provider_id(self) -> str:
        return self.capabilities.provider_id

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

    @abstractmethod
    async def dry_run_and_estimate_cost(
        self, sql: str, principal: AuthPrincipal
    ) -> DryRunDiagnostics:
        raise NotImplementedError

    @abstractmethod
    async def execute_arrow(
        self, sql: str, principal: AuthPrincipal, row_limit: int = 500
    ) -> pa.Table:
        raise NotImplementedError


class ProviderRegistry:
    """Thread-safe registry mapping provider_ids and physical assets to DataPlatformPort instances."""

    def __init__(self) -> None:
        self._providers: dict[str, DataPlatformPort] = {}
        self._asset_to_provider: dict[str, str] = {}
        self._default_provider_id: str | None = None

    def register(self, adapter: DataPlatformPort, *, is_default: bool = False) -> None:
        pid = adapter.provider_id
        self._providers[pid] = adapter
        if is_default or self._default_provider_id is None:
            self._default_provider_id = pid

    def bind_asset(self, asset_fqn: str, provider_id: str) -> None:
        self._asset_to_provider[asset_fqn.lower()] = provider_id

    def get(self, provider_id: str | None = None) -> DataPlatformPort:
        target = provider_id or self._default_provider_id
        if not target or target not in self._providers:
            raise KeyError(f"Unknown data platform provider_id={target!r}")
        return self._providers[target]

    def resolve_for_asset(self, asset_fqn: str) -> DataPlatformPort:
        pid = self._asset_to_provider.get(asset_fqn.lower())
        if pid:
            return self.get(pid)
        prefix = asset_fqn.split(".")[0].lower()
        if prefix in self._providers:
            return self.get(prefix)
        return self.get(None)

    def all_providers(self) -> list[DataPlatformPort]:
        return list(self._providers.values())
