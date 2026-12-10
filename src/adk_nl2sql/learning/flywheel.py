"""Sleep-Time Consolidation, Shadow Eval Gate, Schema-Drift Auto-Healer & DPO/Retriever Flywheel."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

import sqlglot
import sqlglot.expressions as exp

from ..adapters.base import ProviderRegistry
from ..adapters.federated import FederatedQueryExecutor
from ..identifiers import asset_key, to_table
from ..models import (
    SYSTEM_PRINCIPAL,
    ArtifactKind,
    AuthPrincipal,
    OntologyCertStatus,
    ShareScope,
    utc_now_iso,
)
from ..ontology.graph import EnterpriseOntologyGraph
from .memory_service import SharedLearningMemoryService


@dataclass(frozen=True)
class GoldenEvalCase:
    case_id: str
    question: str
    principal: AuthPrincipal
    validator: Callable[[list[dict]], bool]


@dataclass
class DpoPreferenceSample:
    question: str
    subgraph_prompt: str
    rejected_sql: str
    rejection_reason: str
    chosen_sql: str
    provider_id: str


@dataclass
class RetrieverContrastiveSample:
    question: str
    positive_assets: list[str]
    hard_negative_assets: list[str]


@dataclass
class ConsolidationReport:
    promoted_ids: list[str] = field(default_factory=list)
    rejected_ids: list[str] = field(default_factory=list)
    healed_ids: list[str] = field(default_factory=list)
    invalidated_ids: list[str] = field(default_factory=list)


class SleepTimeFlywheel:
    """
    Asynchronous self-improvement loop modeled on NVIDIA NeMo Data Flywheel + Sleep-Time Consolidation:
      1. Counterfactual Shadow Regression Gate: replays `GoldenEvalCase` suite before promoting
         quarantined `TENANT_CANDIDATE` rules to `TENANT_SHARED`.
      2. Lineage-Guided Schema Drift Self-Healer: rewrites `LearnedArtifact` SQL ASTs when upstream
         tables rename columns (or invalidates stale templates cleanly if dropped).
      3. Zero-Label Parametric Flywheel: harvests DPO SQL preference pairs and Contrastive
         Retriever hard-negative pairs from production `LoopAgent` traces.
    """

    def __init__(
        self,
        ontology: EnterpriseOntologyGraph,
        memory: SharedLearningMemoryService,
        registry: ProviderRegistry,
    ) -> None:
        self._ontology = ontology
        self._memory = memory
        self._registry = registry
        self._dpo_samples: list[DpoPreferenceSample] = []
        self._retriever_samples: list[RetrieverContrastiveSample] = []

    def record_self_repair_trace(
        self,
        *,
        question: str,
        subgraph_prompt: str,
        rejected_sql: str,
        rejection_reason: str,
        chosen_sql: str,
        provider_id: str,
    ) -> None:
        self._dpo_samples.append(
            DpoPreferenceSample(
                question=question,
                subgraph_prompt=subgraph_prompt,
                rejected_sql=rejected_sql,
                rejection_reason=rejection_reason,
                chosen_sql=chosen_sql,
                provider_id=provider_id,
            )
        )

    def record_retriever_trace(
        self,
        *,
        question: str,
        retrieved_assets: Sequence[str],
        verified_sql: str,
        dialect: str,
    ) -> None:
        try:
            ast = sqlglot.parse_one(verified_sql, read=dialect)
            used_short = {t.name.lower() for t in ast.find_all(exp.Table)}
        except Exception:
            return
        positives = [a for a in retrieved_assets if a.split(".")[-1].lower() in used_short]
        hard_negatives = [a for a in retrieved_assets if a.split(".")[-1].lower() not in used_short]
        if positives and hard_negatives:
            self._retriever_samples.append(
                RetrieverContrastiveSample(
                    question=question,
                    positive_assets=positives,
                    hard_negative_assets=hard_negatives,
                )
            )

    @property
    def dpo_dataset(self) -> list[DpoPreferenceSample]:
        return list(self._dpo_samples)

    @property
    def retriever_dataset(self) -> list[RetrieverContrastiveSample]:
        return list(self._retriever_samples)

    async def run_shadow_gated_consolidation(
        self,
        eval_cases: Sequence[GoldenEvalCase],
        query_runner: Callable[[str, AuthPrincipal], Awaitable[list[dict]]],
    ) -> ConsolidationReport:
        """
        Evaluates quarantined `TENANT_CANDIDATE` rules against `eval_cases`.
        Promotes a candidate to `TENANT_SHARED` ONLY if all golden cases continue to pass!
        """
        report = ConsolidationReport()
        if not eval_cases:
            return report  # no eval evidence -> nothing can be shown safe to promote
        candidates = [
            a
            for a in self._memory.all_artifacts()
            if a.scope == ShareScope.TENANT_CANDIDATE
        ]

        for cand in candidates:
            # Temporarily promote to TENANT_SHARED in shadow test
            cand.scope = ShareScope.TENANT_SHARED
            all_passed = True
            for case in eval_cases:
                try:
                    rows = await query_runner(case.question, case.principal)
                    if not case.validator(rows):
                        all_passed = False
                        break
                except Exception:
                    all_passed = False
                    break

            if all_passed:
                cand.passed_regression_gate = True
                report.promoted_ids.append(cand.artifact_id)
                # Upgrade DRAFT concepts mapped to corroborated assets -> VERIFIED!
                touched_assets = {asset_key(rc.rpartition(".")[0]) for rc in cand.referenced_columns}
                for concept in self._ontology.concepts:
                    if concept.cert_status == OntologyCertStatus.DRAFT and any(
                        asset_key(ma) in touched_assets for ma in concept.mapped_assets
                    ):
                        concept.cert_status = OntologyCertStatus.VERIFIED
            else:
                # Roll back promotion on regression!
                cand.scope = ShareScope.TENANT_CANDIDATE
                cand.beta_misses += 2
                report.rejected_ids.append(cand.artifact_id)
            await self._memory.save_artifact(cand)

        return report

    async def handle_schema_drift(
        self,
        *,
        asset_fqn: str,
        old_column: str,
        new_column: str | None = None,
    ) -> ConsolidationReport:
        """
        Lineage-guided schema drift auto-healer:
          - If `new_column` is provided (column rename / migration), updates the Ontology Graph,
            rewrites affected `LearnedArtifact` canonical SQL ASTs via `sqlglot`, dry-runs them
            against the provider adapter, and refreshes `schema_version_hash` with zero downtime!
          - If `new_column is None` (column dropped with no replacement), marks dependent templates
            `invalidated_at = utc_now_iso()` so stale SQL is never served.
        """
        report = ConsolidationReport()
        target_ref = f"{asset_fqn}.{old_column}".lower()

        if new_column:
            self._ontology.rename_column(asset_fqn, old_column, new_column)
        else:
            self._ontology.remove_column(asset_fqn, old_column)

        new_hash = self._ontology.schema_version_hash()
        fed = FederatedQueryExecutor(self._registry, self._ontology)
        adapter = fed.route(to_table(asset_fqn), None)[1]  # its owner, as execution routes it

        for art in self._memory.all_artifacts():
            refs_lower = [r.lower() for r in art.referenced_columns]
            if target_ref not in refs_lower:
                if art.kind == ArtifactKind.VERIFIED_TEMPLATE and art.schema_version_hash != "*":
                    art.schema_version_hash = new_hash
                continue

            if new_column is None or not art.canonical_sql_ast:
                art.invalidated_at = utc_now_iso()
                report.invalidated_ids.append(art.artifact_id)
                continue

            # AST-level column rename healing!
            try:
                healed_sql = self._rename_column_in_table(
                    art.canonical_sql_ast, asset_fqn, old_column, new_column
                )

                # Verify healed SQL compiles (if non-parameterized) or parses cleanly
                if "__SLOT_" not in healed_sql:
                    # Pinned as execution pins it: the gate runs only exact stored names.
                    pinned, _ = fed.pin_sql(healed_sql, adapter.capabilities.sqlglot_dialect)
                    diag = await adapter.dry_run_and_estimate_cost(
                        adapter.engine_sql(pinned), SYSTEM_PRINCIPAL
                    )
                    if not diag.valid:
                        art.invalidated_at = utc_now_iso()
                        report.invalidated_ids.append(art.artifact_id)
                        continue

                art.canonical_sql_ast = healed_sql
                art.rule_instruction = art.rule_instruction.replace(old_column, new_column)
                art.referenced_columns = [
                    f"{asset_fqn}.{new_column}" if r.lower() == target_ref else r
                    for r in art.referenced_columns
                ]
                art.schema_version_hash = new_hash
                report.healed_ids.append(art.artifact_id)
            except Exception:
                art.invalidated_at = utc_now_iso()
                report.invalidated_ids.append(art.artifact_id)

        for art in self._memory.all_artifacts(include_invalidated=True):
            await self._memory.save_artifact(art)
        return report

    def _rename_column_in_table(
        self, sql: str, asset_fqn: str, old_column: str, new_column: str
    ) -> str:
        """Renames `old_column` only where it belongs to the drifted table, not every table."""
        target = asset_fqn.split(".")[-1].lower()
        old = old_column.lower()
        short_to_asset = {fqn.split(".")[-1].lower(): a for fqn, a in self._ontology.assets.items()}
        ast = sqlglot.parse_one(sql)
        # Not an access rule; access checks must use ast_linter.physical_tables.
        cte_names = {c.alias_or_name.lower() for c in ast.find_all(exp.CTE) if c.alias_or_name}

        def _has_old(table: str) -> bool:
            asset = short_to_asset.get(table)
            return asset is not None and old in {c.lower() for c in asset.columns}

        for col in list(ast.find_all(exp.Column)):
            if col.name.lower() != old:
                continue
            scope = col.find_ancestor(exp.Select)
            tables = [
                t
                for t in (scope.find_all(exp.Table) if scope else [])
                if t.find_ancestor(exp.Select) is scope and t.name.lower() not in cte_names
            ]
            if col.table:
                owner = next(
                    (t.name.lower() for t in tables if (t.alias_or_name or "").lower() == col.table.lower()),
                    None,
                )
                rename = owner == target
            else:
                names = {t.name.lower() for t in tables}
                # Unqualified: only if the drifted table is in scope and no sibling still has it
                rename = target in names and not any(_has_old(n) for n in names - {target})
            if rename:
                col.set("this", exp.Identifier(this=new_column, quoted=False))
        return ast.sql()
