"""Core domain models for the Enterprise Auto-Ontology & Self-Learning NL2SQL platform."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# Zero-Trust Identity & OBO Governance
# ---------------------------------------------------------------------------


class AuthPrincipal(BaseModel):
    """Caller identity propagated on-behalf-of (OBO) into ontology & warehouse execution."""

    user_id: str
    tenant_id: str = "default_enterprise"
    roles: tuple[str, ...] = ("analyst",)
    allowed_catalogs: tuple[str, ...] = ("*",)
    row_filter_attributes: dict[str, str] = Field(default_factory=dict)
    obo_token: str | None = None

    def can_access_asset(self, asset_fqn: str) -> bool:
        if "*" in self.allowed_catalogs:
            return True
        parts = asset_fqn.split(".")
        catalog_prefix = parts[0].lower()
        return any(
            allowed.lower() in (catalog_prefix, asset_fqn.lower())
            for allowed in self.allowed_catalogs
        )


# ---------------------------------------------------------------------------
# Hexagonal Provider Metadata, Telemetry & Execution Diagnostics
# ---------------------------------------------------------------------------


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
    canonical_sql_expr: str  # Dialect-neutral SQLGlot expression e.g. "SUM(CASE WHEN status = 'COMPLETED' THEN net_amount ELSE 0 END)"
    source_assets: list[str] = Field(default_factory=list)
    required_filters: list[str] = Field(default_factory=list)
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
    slot_bindings: dict[str, str] = Field(default_factory=dict)
    referenced_columns: list[str] = Field(default_factory=list)
    corroborating_users: list[str] = Field(default_factory=list)
    verified_by_execution: bool = False
    passed_regression_gate: bool = False
    schema_version_hash: str = ""
    alpha_hits: int = 2
    beta_misses: int = 0
    feedback_by: list[str] = Field(default_factory=list)  # "tenant:user" — one vote each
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
    summary: str = ""
