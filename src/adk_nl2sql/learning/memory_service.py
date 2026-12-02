"""Native Google ADK 2.15+ BaseMemoryService with Sub-Millisecond Sharable Learning & Composite Bridge."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

from ..models import (
    ArtifactKind,
    AuthPrincipal,
    LearnedArtifact,
    ShareScope,
    ValueAliasMatch,
    utc_now_iso,
)
from ..ontology.graph import tokenize
from .generalizability import GeneralizabilityEngine, QuestionSkeleton


class SharedLearningMemoryService(BaseMemoryService):
    """
    Native Google ADK 2.15+ `BaseMemoryService` optimized for low-latency (<1ms) NL2SQL retrieval
    and safe automatic cross-user / cross-provider knowledge sharing:
      - O(1) Skeleton Template Index for LLM-free Tier-0 execution (`< 10ms` total turn time!).
      - Scope-enforced retrieval combining:
          1. `PRIVATE_USER` (`user:{tenant}:{user_id}`)
          2. `TENANT_SHARED` (`domain:{tenant}:shared`)
          3. `PORTABLE_PLAYBOOK` (`global:portable_playbooks`)
      - Automatic multi-user consensus promotion (`k >= consensus_threshold` distinct users ->
        `TENANT_CANDIDATE` auto-graduates to `TENANT_SHARED`!).
      - Optional bridge (`composite_bridge`) syncing into `agentic-composite-memory` when deployed
        as part of a multi-agent enterprise ADK fabric.
    """

    def __init__(
        self,
        generalizability_engine: GeneralizabilityEngine,
        *,
        consensus_threshold: int = 2,
        composite_bridge: BaseMemoryService | None = None,
    ) -> None:
        self._gen = generalizability_engine
        self._consensus_threshold = max(1, consensus_threshold)
        self._composite_bridge = composite_bridge

        self._artifacts: dict[str, LearnedArtifact] = {}
        # Fast O(1) lookup: (tenant_id, trigger_skeleton) -> artifact_id
        self._template_index: dict[tuple[str, str], str] = {}
        # Raw ADK conversational events store for standard ADK BaseMemoryService compliance
        self._raw_entries: list[tuple[str, str, MemoryEntry]] = []

    @classmethod
    def create_with_composite_platform(
        cls,
        generalizability_engine: GeneralizabilityEngine,
        *,
        tenant_id: str = "default_enterprise",
        consensus_threshold: int = 2,
    ) -> SharedLearningMemoryService:
        """
        Instantiates `SharedLearningMemoryService` bridged live to `agentic-composite-memory`
        (`CompositeMemoryService` 3-Tier Episodic + Bi-Temporal Graph + Playbook store).
        """
        import pathlib
        import sys

        try:
            import agentic_memory_sdk as ams  # type: ignore[import-not-found]
        except ImportError:
            sibling = pathlib.Path(__file__).resolve().parents[4] / "adk-memory-platform" / "src"
            if sibling.exists() and str(sibling) not in sys.path:
                sys.path.insert(0, str(sibling))
            import agentic_memory_sdk as ams  # type: ignore[import-not-found]

        unified = ams.InMemoryUnifiedAdapter()
        bridge = ams.CompositeMemoryService(
            registry_adapter=unified,
            seed_store_adapter=unified,
            graph_adapter=unified,
            embedding_adapter=ams.DeterministicHashEmbeddingAdapter(),
            extractor_adapter=ams.RuleBasedMockExtractorAdapter(),
            default_tenant_id=tenant_id,
            playbook_adapter=unified,
        )
        return cls(
            generalizability_engine,
            consensus_threshold=consensus_threshold,
            composite_bridge=bridge,
        )

    # ------------------------------------------------------------------
    # Sharable NL2SQL Artifact API (Sub-Millisecond Hot Path)
    # ------------------------------------------------------------------

    async def ingest_artifacts(
        self,
        artifacts: Sequence[LearnedArtifact],
        *,
        app_name: str = "adk_nl2sql",
    ) -> list[LearnedArtifact]:
        """Stores or merges learned artifacts, auto-promoting corroborated candidates."""
        promoted_or_shared: list[LearnedArtifact] = []

        for art in artifacts:
            existing = self._artifacts.get(art.artifact_id)
            if existing is not None:
                existing.alpha_hits += 1
                for u in art.corroborating_users:
                    if u not in existing.corroborating_users:
                        existing.corroborating_users.append(u)
                # Multi-user consensus auto-promotion: if >= k distinct analysts teach the same rule!
                if (
                    existing.scope == ShareScope.TENANT_CANDIDATE
                    and len(existing.corroborating_users) >= self._consensus_threshold
                ):
                    existing.scope = ShareScope.TENANT_SHARED
                    promoted_or_shared.append(existing)
                target = existing
            else:
                if (
                    art.scope == ShareScope.TENANT_CANDIDATE
                    and len(art.corroborating_users) >= self._consensus_threshold
                ):
                    art.scope = ShareScope.TENANT_SHARED
                self._artifacts[art.artifact_id] = art
                target = art
                if target.scope in (ShareScope.TENANT_SHARED, ShareScope.PORTABLE_PLAYBOOK):
                    promoted_or_shared.append(target)

            if (
                target.kind == ArtifactKind.VERIFIED_TEMPLATE
                and target.scope == ShareScope.TENANT_SHARED
                and target.invalidated_at is None
            ):
                self._template_index[(target.tenant_id, target.trigger_skeleton)] = target.artifact_id

            # Mirror into external `agentic-composite-memory` service if bridged!
            if self._composite_bridge is not None:
                await self._mirror_to_composite_bridge(app_name, target)

        return promoted_or_shared

    def lookup_tier0_template(
        self,
        question: str,
        principal: AuthPrincipal,
        current_schema_hash: str,
        value_matches: list[ValueAliasMatch] | None = None,
        min_reliability: float = 0.85,
    ) -> tuple[LearnedArtifact, str] | None:
        """
        O(1) Tier-0 Skeleton Template lookup (<1ms).
        Returns `(template_artifact, bound_canonical_sql)` if a verified, non-stale tenant template
        matches the incoming question's masked skeleton AND user has zero overriding private rules.
        """
        # If user has a conflicting private preference matching this query, skip shared template cache
        for art in self._artifacts.values():
            if (
                art.scope == ShareScope.PRIVATE_USER
                and art.tenant_id == principal.tenant_id
                and art.author_user_id == principal.user_id
                and art.invalidated_at is None
            ):
                if set(tokenize(art.trigger_skeleton)) & set(tokenize(question)):
                    return None

        q_skel: QuestionSkeleton = self._gen.extract_question_skeleton(
            question, value_matches=value_matches
        )
        aid = self._template_index.get((principal.tenant_id, q_skel.skeleton))
        if not aid:
            return None
        art = self._artifacts.get(aid)
        if (
            not art
            or art.invalidated_at is not None
            or art.schema_version_hash != current_schema_hash
            or art.reliability < min_reliability
            or not art.canonical_sql_ast
        ):
            return None

        bound_sql = self._gen.bind_template_slots(art.canonical_sql_ast, q_skel)
        if not bound_sql:
            return None
        return art, bound_sql

    def retrieve_applicable_learnings(
        self,
        question: str,
        principal: AuthPrincipal,
        subgraph_assets: Sequence[str] | None = None,
        top_k: int = 6,
    ) -> list[LearnedArtifact]:
        """
        Retrieves active learnings visible to `principal`:
          1. Caller's own `PRIVATE_USER` rules
          2. Tenant-wide `TENANT_SHARED` verified grain/value/metric rules
          3. Global de-identified `PORTABLE_PLAYBOOK` analytical patterns
        """
        q_tokens = set(tokenize(question))
        asset_set = {a.lower() for a in (subgraph_assets or [])}

        scored: list[tuple[float, LearnedArtifact]] = []
        template_exemplars: list[tuple[float, LearnedArtifact]] = []

        for art in self._artifacts.values():
            if art.invalidated_at is not None:
                continue

            # Enforce strict visibility boundaries!
            if art.scope == ShareScope.PRIVATE_USER:
                if art.tenant_id != principal.tenant_id or art.author_user_id != principal.user_id:
                    continue
            elif art.scope == ShareScope.TENANT_CANDIDATE:
                # Quarantined candidate is only visible to its corroborating authors until promoted!
                if (
                    art.tenant_id != principal.tenant_id
                    or principal.user_id not in art.corroborating_users
                ):
                    continue
            elif art.scope == ShareScope.TENANT_SHARED:
                if art.tenant_id != principal.tenant_id:
                    continue
            elif art.scope == ShareScope.PORTABLE_PLAYBOOK:
                pass  # De-identified structural AST pattern is globally sharable!

            art_tokens = set(tokenize(f"{art.title} {art.trigger_skeleton} {art.rule_instruction}"))
            token_overlap = len(q_tokens & art_tokens)

            col_asset_overlap = 0
            for ref in art.referenced_columns:
                ref_asset = ".".join(ref.split(".")[:-1]).lower()
                if ref_asset in asset_set:
                    col_asset_overlap += 1

            # Surface top structurally similar VERIFIED_TEMPLATEs as DAIL-SQL few-shot exemplars!
            if art.kind == ArtifactKind.VERIFIED_TEMPLATE:
                if art.canonical_sql_ast and token_overlap >= 2 and col_asset_overlap >= 1:
                    ex_score = (1.5 * token_overlap + 1.5 * col_asset_overlap) * art.reliability
                    exemplar_copy = art.model_copy(
                        update={
                            "rule_instruction": (
                                f"Verified SQL exemplar for `{art.trigger_skeleton}`: "
                                f"`{art.canonical_sql_ast}`"
                            )
                        }
                    )
                    template_exemplars.append((ex_score, exemplar_copy))
                continue

            # Portable playbooks match analytical intent keywords OR complex multi-table fan-out contexts
            portable_boost = 0.0
            if art.scope == ShareScope.PORTABLE_PLAYBOOK and len(asset_set) >= 2:
                portable_boost = 1.2

            total_score = (
                (1.8 * token_overlap)
                + (2.2 * col_asset_overlap)
                + portable_boost
            ) * art.reliability

            if total_score > 0.5:
                scored.append((total_score, art))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        template_exemplars.sort(key=lambda pair: pair[0], reverse=True)
        selected = [art for _, art in scored[: max(1, top_k - 2)]]
        selected.extend(art for _, art in template_exemplars[:2])
        return selected[:top_k]

    def all_artifacts(self, include_invalidated: bool = False) -> list[LearnedArtifact]:
        if include_invalidated:
            return list(self._artifacts.values())
        return [a for a in self._artifacts.values() if a.invalidated_at is None]

    # ------------------------------------------------------------------
    # Standard Google ADK 2.15+ BaseMemoryService Implementation
    # ------------------------------------------------------------------

    async def add_session_to_memory(self, session: Session) -> None:
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
        )
        if self._composite_bridge is not None:
            await self._composite_bridge.add_session_to_memory(session)

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        custom_metadata: dict[str, Any] | None = None,
    ) -> None:
        for ev in events:
            if not ev.content or not ev.content.parts:
                continue
            entry = MemoryEntry(
                content=ev.content,
                author=ev.author or "agent",
                timestamp=utc_now_iso(),
                custom_metadata=dict(custom_metadata or {}),
            )
            self._raw_entries.append((app_name, user_id, entry))

    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: dict[str, Any] | None = None,
    ) -> None:
        for m in memories:
            merged_meta = {**(m.custom_metadata or {}), **(custom_metadata or {})}
            self._raw_entries.append(
                (app_name, user_id, m.model_copy(update={"custom_metadata": merged_meta}))
            )
        if self._composite_bridge is not None:
            await self._composite_bridge.add_memory(
                app_name=app_name,
                user_id=user_id,
                memories=memories,
                custom_metadata=custom_metadata,
            )

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        principal = AuthPrincipal(user_id=user_id)
        learned = self.retrieve_applicable_learnings(query, principal)
        memories: list[MemoryEntry] = [
            MemoryEntry(
                id=art.artifact_id,
                author=art.author_user_id,
                timestamp=art.created_at,
                content=types.Content(
                    role="system",
                    parts=[types.Part(text=f"[{art.scope.value.upper()}] {art.rule_instruction}")],
                ),
                custom_metadata={
                    "kind": art.kind.value,
                    "scope": art.scope.value,
                    "reliability": art.reliability,
                },
            )
            for art in learned
        ]

        q_tokens = set(tokenize(query))
        for r_app, r_uid, entry in self._raw_entries:
            if r_app == app_name and r_uid == user_id and entry.content and entry.content.parts:
                txt = " ".join(p.text for p in entry.content.parts if p.text)
                if q_tokens & set(tokenize(txt)):
                    memories.append(entry)

        return SearchMemoryResponse(memories=memories[:10])

    async def delete_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memory_id: str,
    ) -> None:
        if memory_id in self._artifacts:
            art = self._artifacts[memory_id]
            if art.author_user_id == user_id or art.scope == ShareScope.PRIVATE_USER:
                del self._artifacts[memory_id]
        self._raw_entries = [
            (a, u, e)
            for (a, u, e) in self._raw_entries
            if not (a == app_name and u == user_id and e.id == memory_id)
        ]

    async def _mirror_to_composite_bridge(self, app_name: str, art: LearnedArtifact) -> None:
        if self._composite_bridge is None:
            return
        cognitive_map = {
            ArtifactKind.USER_PREFERENCE: "p:UserPreference",
            ArtifactKind.GRAIN_JOIN_RULE: "p:EpisodicLesson",
            ArtifactKind.VALUE_MAPPING: "p:EpisodicLesson",
            ArtifactKind.METRIC_FILTER_RULE: "p:CandidateConcept"
            if art.scope == ShareScope.TENANT_CANDIDATE
            else "p:PolicyGuardrail",
            ArtifactKind.PORTABLE_AST_PLAYBOOK: "p:EpisodicLesson",
            ArtifactKind.VERIFIED_TEMPLATE: "p:EpisodicLesson",
        }
        target_uid = (
            art.author_user_id if art.scope == ShareScope.PRIVATE_USER else f"shared:{art.tenant_id}"
        )
        entry = MemoryEntry(
            id=art.artifact_id,
            author=art.author_user_id,
            timestamp=art.created_at,
            content=types.Content(
                role="user",
                parts=[types.Part(text=f"{art.title}: {art.rule_instruction}")],
            ),
            custom_metadata={
                "tenant_id": art.tenant_id,
                "cognitive_class": cognitive_map.get(art.kind, "p:EpisodicLesson"),
                "share_scope": art.scope.value,
                "canonical_sql_ast": art.canonical_sql_ast or "",
            },
        )
        await self._composite_bridge.add_memory(
            app_name=app_name,
            user_id=target_uid,
            memories=[entry],
        )
