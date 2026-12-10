"""Core domain models for the Enterprise Auto-Ontology & Self-Learning NL2SQL platform."""

from __future__ import annotations

import json
from collections.abc import Container, Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from .identifiers import name_key


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


STEWARD_ROLE = "data_steward"

# ---------------------------------------------------------------------------
# Zero-Trust Identity & OBO Governance
# ---------------------------------------------------------------------------


class AuthPrincipal(BaseModel):
    """Caller identity propagated on-behalf-of (OBO) into ontology & warehouse execution. Grants
    nothing unless `allowed_catalogs` says so (`("*",)`: every table; internal jobs use
    `SYSTEM_PRINCIPAL`)."""

    user_id: str
    tenant_id: str = "default_enterprise"
    roles: tuple[str, ...] = ("analyst",)
    allowed_catalogs: tuple[str, ...] = ()
    row_filter_attributes: dict[str, str] = Field(default_factory=dict)
    obo_token: str | None = None

    def can_access_asset(self, asset_fqn: str, *, dialect: str | None,
                         known: Container[tuple[str, ...]] = ()) -> bool:
        """A grant names the table, or its first part, as an engine of `dialect` resolves names
        (`identifiers.name_key`). `dialect` is that of the provider holding the table (None
        follows Postgres): no default, so every caller states it. So on Postgres a quoted part
        (`r23sec."Docs"`) must match exactly, and a part holding a `.` (`"s.h".docs`) is one part.
        `known`: the keys of the provider's known tables (`NameIndex.known`). A grant that is
        itself a known table's full name covers only that table, not a schema of the same name
        (DuckDB `docs` vs `docs.payroll`); a one-part grant covers a one-part name only when a
        known table has that name (else the engine would fill the qualifiers from its session
        defaults), or when no table is known at all (no catalog: names are judged as written, as
        the linter does). An empty or malformed name is never granted."""
        name = name_key(asset_fqn, dialect)
        if not name or not all(name):
            return False
        if "*" in self.allowed_catalogs:
            return True
        for g in self.allowed_catalogs:
            key = name_key(g, dialect)
            if key == name and (len(name) > 1 or not known or name in known):
                return True
            if len(name) > 1 and key == name[:1] and key not in known:
                return True
        return False

    @property
    def key(self) -> str:
        """The one tenant+user key (chat and /v1/ask sessions, ADK memory, feedback votes). JSON, so
        ids that contain ':' never collide (`acme` + `eu:ana` vs `acme:eu` + `ana`)."""
        # Unescaped non-ASCII: ADK's session user_id column is varchar(128).
        return json.dumps([self.tenant_id, self.user_id], ensure_ascii=False)

    def can_see(self, tables: Iterable[tuple[str, str | None]], *, values: bool = False,
                known: Container[tuple[str, ...]] = ()) -> bool:
        """The one rule for showing anything derived from tables (joins, terms, learnings, value
        hints): every table, given as (name, its provider's dialect), is granted
        (`can_access_asset`), and stored values (literals, samples, value synonyms) never go to
        row-filtered callers, since they are profiled or learned without row filters. Stored
        table names: `EnterpriseOntologyGraph.visible`."""
        if values and self.row_filter_attributes:
            return False
        return all(self.can_access_asset(t, dialect=d, known=known) for t, d in tables)


# Internal jobs only (harvest, ontology induction, flywheel healing): never a request's caller.
SYSTEM_PRINCIPAL = AuthPrincipal(user_id="system", allowed_catalogs=("*",))


# ---------------------------------------------------------------------------
# Hexagonal Provider Metadata, Telemetry & Execution Diagnostics
# ---------------------------------------------------------------------------


def split_principal_key(key: str) -> tuple[str | None, str] | None:
    """(tenant, user) of an `AuthPrincipal.key`. Also reads the legacy "tenant:user" form when it
    is unambiguous (one ':'); a bare id has tenant None (unknown). None when ambiguous: fail closed."""
    try:
        parsed = json.loads(key)
    except ValueError:
        parsed = None
    if isinstance(parsed, list):  # other JSON (a numeric bare id "42") reads as legacy below
        ok = len(parsed) == 2 and all(isinstance(p, str) for p in parsed)
        return (parsed[0], parsed[1]) if ok else None
    if key.count(":") > 1:
        return None
    if ":" not in key:
        return None, key
    tenant, _, user = key.rpartition(":")
    return tenant, user


class AssetTier(StrEnum):
    METRIC_VIEW = "metric_view"
    GOLD = "gold"
    SILVER = "silver"
    BRONZE = "bronze"
    UNKNOWN = "unknown"


class JoinCardinality(StrEnum):
    ONE_TO_ONE = "1:1"
    ONE_TO_MANY = "1:N"
    MANY_TO_ONE = "N:1"
    MANY_TO_MANY = "M:N"


class OntologyCertStatus(StrEnum):
    """NVIDIA Auto-Ontology lifecycle states: Discover (draft) -> Ground (verified) -> Certify."""

    DRAFT = "draft"
    VERIFIED = "verified"
    CERTIFIED = "certified"
    DEPRECATED = "deprecated"


class ColumnMetadata(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    comment: str = ""
    is_primary_key: bool = False
    is_partition_col: bool = False
    foreign_key_target: str | None = None  # e.g., "dim_customer.customer_id"
    tags: dict[str, str] = Field(default_factory=dict)


class TableMetadata(BaseModel):
    provider_id: str
    asset_fqn: str  # e.g., "main.finance.fact_orders" or "fin_db.public.fact_orders"
    asset_type: Literal["table", "view", "metric_view"] = "table"
    tier: AssetTier = AssetTier.UNKNOWN
    comment: str = ""
    columns: list[ColumnMetadata] = Field(default_factory=list)
    row_count_estimate: int = 0
    tags: dict[str, str] = Field(default_factory=dict)


class ColumnValueSketch(BaseModel):
    asset_fqn: str
    column_name: str
    approx_distinct: int = 0
    total_rows: int = 0
    null_ratio: float = 0.0
    top_values: list[str] = Field(default_factory=list)
    min_value: str | None = None
    max_value: str | None = None
    is_unique_key_candidate: bool = False


class LineageEdge(BaseModel):
    upstream_fqn: str
    downstream_fqn: str
    column_mapping: dict[str, str] = Field(default_factory=dict)


class HistoricalQueryEvent(BaseModel):
    query_id: str
    provider_id: str
    sql: str
    executed_by: str = "analyst"
    is_certified_bi: bool = False
    execution_count: int = 1
    duration_ms: float = 0.0


class ProviderCapabilities(BaseModel):
    provider_id: str
    engine_kind: Literal["databricks", "snowflake", "bigquery", "postgres", "duckdb"]
    sqlglot_dialect: str
    supports_qualify: bool = True
    supports_metric_views: bool = False
    supports_dry_run_bytes: bool = True
    semi_structured_style: Literal["dot_explode", "colon_flatten", "unnest", "jsonb"] = "dot_explode"
    max_dry_run_bytes: int = 50 * 1024**3
    dialect_idioms_prompt: str = ""


class DryRunDiagnostics(BaseModel):
    valid: bool
    provider_id: str
    estimated_bytes: int = 0
    estimated_rows: int = 0
    partition_pruned: bool = True
    pruning_ratio: float = 1.0  # 1.0 = optimal pruning, 0.0 = full table scan
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None


class SyncReport(BaseModel):
    provider_id: str
    exported_definitions: dict[str, str] = Field(default_factory=dict)
    imported_metrics: int = 0


# ---------------------------------------------------------------------------
# 4-Tier Semantic Ontology Graph Models
# ---------------------------------------------------------------------------


class PhysicalAssetNode(BaseModel):
    asset_fqn: str
    provider_id: str
    asset_type: Literal["table", "view", "metric_view"] = "table"
    tier: AssetTier = AssetTier.GOLD
    authority_score: float = 0.8  # Gold/MetricView > Silver > Bronze
    description: str = ""
    primary_keys: list[str] = Field(default_factory=list)
    partition_columns: list[str] = Field(default_factory=list)
    columns: dict[str, ColumnMetadata] = Field(default_factory=dict)
    mandatory_filters: list[str] = Field(default_factory=list)  # Mined e.g. "is_deleted = FALSE"
    # sqlglot dialect `mandatory_filters` are written in (`canonical_sql`); None = sqlglot default.
    mandatory_filters_dialect: str | None = None
    row_count_estimate: int = 0


class JoinEdge(BaseModel):
    left_asset: str
    left_col: str
    right_asset: str
    right_col: str
    cardinality: JoinCardinality = JoinCardinality.MANY_TO_ONE
    confidence: float = 0.9
    provenance: Literal[
        "declared_fk",
        "query_history_ast",
        "sketch_inclusion",
        "sql_join_probed",
        "cross_provider_entity",
        "nvidia_auto_ontology",
    ] = "query_history_ast"
    cert_status: OntologyCertStatus = OntologyCertStatus.VERIFIED
    alpha_successes: int = 5
    beta_failures: int = 0

    @property
    def reliability(self) -> float:
        return self.alpha_successes / max(1, self.alpha_successes + self.beta_failures)


class CanonicalMetric(BaseModel):
    metric_id: str
    display_name: str
    synonyms: list[str] = Field(default_factory=list)
    description: str = ""
    canonical_sql_expr: str  # `canonical_sql` in `sql_dialect`, e.g. "SUM(CASE WHEN status = 'COMPLETED' THEN net_amount ELSE 0 END)"
    source_assets: list[str] = Field(default_factory=list)
    required_filters: list[str] = Field(default_factory=list)
    sql_dialect: str | None = None  # dialect of canonical_sql_expr and required_filters; None = default
    default_grain: list[str] = Field(default_factory=list)
    confidence: float = 0.95
    cert_status: OntologyCertStatus = OntologyCertStatus.CERTIFIED
    valid_from: str = Field(default_factory=utc_now_iso)
    valid_until: str | None = None


class BusinessConcept(BaseModel):
    concept_id: str
    name: str
    synonyms: list[str] = Field(default_factory=list)
    description: str = ""
    mapped_assets: list[str] = Field(default_factory=list)
    mapped_columns: list[str] = Field(default_factory=list)  # "asset_fqn.col"
    cert_status: OntologyCertStatus = OntologyCertStatus.DRAFT

    def tables(self) -> list[str]:
        """Every table the term reads: its mapped assets and the tables of its mapped columns.
        The one visibility rule for terms (prompt, glossary listing, restore, writes)."""
        return [*self.mapped_assets, *(col.rpartition(".")[0] for col in self.mapped_columns)]


class ValueAliasMatch(BaseModel):
    user_term: str
    asset_fqn: str
    column_name: str
    canonical_value: str
    score: float


# ---------------------------------------------------------------------------
# Self-Learning, Memory Scopes & Generalizable Playbooks
# ---------------------------------------------------------------------------


class ShareScope(StrEnum):
    """Controls how learned insights propagate across users, tenants, and DB engines."""

    PRIVATE_USER = "private_user"           # user:{tenant}:{user_id} (personal slice/preference)
    TENANT_CANDIDATE = "tenant_candidate"   # Bucket-2 quarantine awaiting consensus or eval gate
    TENANT_SHARED = "tenant_shared"         # domain:{tenant}:shared (verified schema/join/metric facts)
    PORTABLE_PLAYBOOK = "portable_playbook" # global:portable_playbooks (de-identified cross-DB AST pattern)


class ArtifactKind(StrEnum):
    USER_PREFERENCE = "user_preference"
    VALUE_MAPPING = "value_mapping"
    GRAIN_JOIN_RULE = "grain_join_rule"
    METRIC_FILTER_RULE = "metric_filter_rule"
    VERIFIED_TEMPLATE = "verified_template"
    PORTABLE_AST_PLAYBOOK = "portable_ast_playbook"


class LearnedArtifact(BaseModel):
    artifact_id: str
    kind: ArtifactKind
    scope: ShareScope
    tenant_id: str
    author_user_id: str
    title: str
    trigger_skeleton: str  # Masked question skeleton for sub-5ms template & playbook lookup
    rule_instruction: str  # Compact natural-language/AST rule for prompt injection
    canonical_sql_ast: str | None = None  # Dialect-neutral SQLGlot SQL
    sql_dialect: str | None = None  # dialect the SQL was checked in (its CTE rules)
    slot_bindings: dict[str, str] = Field(default_factory=dict)
    referenced_columns: list[str] = Field(default_factory=list)
    corroborating_users: list[str] = Field(default_factory=list)
    verified_by_execution: bool = False
    passed_regression_gate: bool = False
    schema_version_hash: str = ""
    alpha_hits: int = 2
    beta_misses: int = 0
    feedback_by: list[str] = Field(default_factory=list)  # AuthPrincipal.key (legacy "tenant:user"): one vote each
    created_at: str = Field(default_factory=utc_now_iso)
    invalidated_at: str | None = None

    @property
    def reliability(self) -> float:
        return self.alpha_hits / max(1, self.alpha_hits + self.beta_misses)


class LinterIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str
    repair_hint: str


class CriticVerdict(BaseModel):
    passed: bool
    row_count: int = 0
    issues: list[str] = Field(default_factory=list)
    repair_instructions: str = ""
    latency_ms: float = 0.0


class NL2SQLResponse(BaseModel):
    question: str
    sql: str
    provider_ids: list[str]
    rows: list[dict[str, Any]]
    columns: list[str]
    execution_path: Literal[
        "tier0_template_cache",
        "tier1_single_pass",
        "tier2_self_repaired",
        "federated_multi_db",
        "unanswerable_abstained",
    ]
    iterations_used: int = 1
    confidence: float = 0.95
    latency_ms: float = 0.0
    provenance_assets: list[str] = Field(default_factory=list)
    applied_shared_learnings: list[str] = Field(default_factory=list)
    newly_shared_learnings: list[str] = Field(default_factory=list)
    # Learned from this answer but quarantined: confirming the answer (answer_feedback) shares it.
    pending_learnings: list[str] = Field(default_factory=list)
    # True only when the SQL is a shared template a steward taught or users confirmed (like
    # Genie "trusted assets" / Cortex "verified queries"); trusted_source names that template.
    trusted: bool = False
    trusted_source: str = ""
    summary: str = ""
