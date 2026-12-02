"""Native Google ADK 2.15+ BaseMemoryService with Sub-Millisecond Sharable Learning & Composite Bridge."""

from __future__ import annotations

import json
import os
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

MEMORY_DSN_ENV = "NL2SQL_MEMORY_DSN"
# Matches the platform's pgvector columns (adk-memory-platform docs/sql/001_*.sql).
EMBEDDING_DIM = 1536
TENANT_ADMIN_ROLES = frozenset({"tenant_admin", "admin"})
PLATFORM_ADMIN_ROLE = "platform_admin"
# Roles whose single "wrong" vote retires a template (others need a second distinct user).
FEEDBACK_AUTHORITY_ROLES = {"data_steward", "tenant_admin", "admin", PLATFORM_ADMIN_ROLE}


def _import_platform() -> Any:
    import pathlib
    import sys

    try:
        import agentic_memory_sdk as ams  # type: ignore[import-not-found]
    except ImportError:
        sibling = pathlib.Path(__file__).resolve().parents[4] / "adk-memory-platform" / "src"
        if sibling.exists() and str(sibling) not in sys.path:
            sys.path.insert(0, str(sibling))
        import agentic_memory_sdk as ams  # type: ignore[import-not-found]
    return ams


def default_embedding_adapter(dim: int = EMBEDDING_DIM) -> Any:
    """Local sentence-transformers if installed, else the platform's deterministic hash embedder."""
    ams = _import_platform()
    try:
        import sentence_transformers  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return ams.DeterministicHashEmbeddingAdapter(dim=dim)
    return ams.LocalSentenceTransformerEmbeddingAdapter(target_dim=dim)


class PlaybookArtifactStore:
    """
    Write-through persistence of `LearnedArtifact`s as adk-memory-platform Tier-3 playbooks.

    One playbook row per artifact: `playbook_id = artifact_id`, `tenant_id = artifact.tenant_id`
    (`"*"` for portable playbooks), `namespace = "nl2sql:{tenant_id}"` (outside the platform's
    default read namespaces, so platform `search_memory` never surfaces private artifacts), and
    the full artifact JSON in `workflow_steps[0]` (the source of truth on hydration).
    """

    def __init__(self, playbook_adapter: Any, embedder: Any, app_name: str = "adk_nl2sql_learning"):
        self._playbooks = playbook_adapter
        self._embedder = embedder
        self.app_name = app_name

    async def init_schema(self) -> None:
        from agentic_memory_sdk.adapters.postgres_unified import (  # type: ignore[import-not-found]
            PostgresPlaybookAdapter,
        )

        await PostgresPlaybookAdapter.init_schema(self._playbooks, embedding_dim=EMBEDDING_DIM)

    async def save(self, art: LearnedArtifact) -> None:
        ams = _import_platform()
        await self._playbooks.upsert_playbook(
            ams.PlaybookRecord(
                playbook_id=art.artifact_id,
                tenant_id=art.tenant_id,
                namespace=f"nl2sql:{art.tenant_id}",
                app_name=self.app_name,
                # Unique intent: the platform merges rows that share a trigger_intent.
                trigger_intent=art.artifact_id,
                workflow_steps=[art.model_dump_json()],
                resolution_summary=f"{art.title}: {art.rule_instruction}",
                embedding=await self._embedder.embed(f"{art.trigger_skeleton} {art.rule_instruction}"),
            )
        )

    # shortcut: the platform's PlaybookStoreAdapter port has no delete/list, so these two use
    # its pool directly; move them into the platform port when it grows those methods.
    async def delete(self, art: LearnedArtifact) -> None:
        pool = await self._playbooks._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM platform_playbooks"
                " WHERE tenant_id = $1 AND playbook_id = $2 AND app_name = $3",
                art.tenant_id,
                art.artifact_id,
                self.app_name,
            )

    async def load_all(self) -> list[LearnedArtifact]:
        pool = await self._playbooks._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT workflow_steps FROM platform_playbooks WHERE app_name = $1", self.app_name
            )
        out: list[LearnedArtifact] = []
        for r in rows:
            steps = json.loads(r["workflow_steps"])
            if steps:
                out.append(LearnedArtifact.model_validate_json(steps[0]))
        return out

    async def close(self) -> None:
        await self._playbooks.close()


class SharedLearningMemoryService(BaseMemoryService):
    """
    Native Google ADK 2.15+ `BaseMemoryService` optimized for low-latency NL2SQL retrieval
    and safe cross-user / cross-provider knowledge sharing:
      - Skeleton-keyed template index for LLM-free Tier-0 execution.
      - Scope-enforced retrieval combining:
          1. `PRIVATE_USER` (`user:{tenant}:{user_id}`)
          2. `TENANT_SHARED` (`domain:{tenant}:shared`)
          3. `PORTABLE_PLAYBOOK` (`global:portable_playbooks`)
      - Multi-user consensus promotion: `TENANT_CANDIDATE` graduates to `TENANT_SHARED` once
        `consensus_threshold` distinct authoring principals ingested it.
      - Hit/miss feedback (`record_feedback`) demotes and invalidates wrong artifacts.
      - Optional Postgres persistence (`artifact_store`) through adk-memory-platform playbooks:
        the in-process indexes are a cache hydrated on startup and written through on change.
      - Optional `composite_bridge` (`CompositeMemoryService`) for ADK session memory.
    """

    def __init__(
        self,
        generalizability_engine: GeneralizabilityEngine,
        *,
        consensus_threshold: int = 2,
        composite_bridge: BaseMemoryService | None = None,
        artifact_store: PlaybookArtifactStore | None = None,
    ) -> None:
        self._gen = generalizability_engine
        self._consensus_threshold = max(1, consensus_threshold)
        self._composite_bridge = composite_bridge
        self._store = artifact_store
        self._hydrated = artifact_store is None

        self._artifacts: dict[str, LearnedArtifact] = {}
        # (tenant_id, trigger_skeleton) -> artifact_id of the active shared template
        self._template_index: dict[tuple[str, str], str] = {}
        # (tenant_id, user_id) -> active PRIVATE_USER artifact ids
        self._private_index: dict[tuple[str, str], set[str]] = {}
        # Raw ADK conversational events store for standard ADK BaseMemoryService compliance
        self._raw_entries: list[tuple[str, str, MemoryEntry]] = []

    @classmethod
    def create_with_composite_platform(
        cls,
        generalizability_engine: GeneralizabilityEngine,
        *,
        tenant_id: str = "default_enterprise",
        consensus_threshold: int = 2,
        dsn: str | None = None,
    ) -> SharedLearningMemoryService:
        """
        Bridges to adk-memory-platform's `CompositeMemoryService`. With a DSN (argument or env
        `NL2SQL_MEMORY_DSN`) it uses the Postgres + pgvector stack and persists learned artifacts
        as playbooks (hydrated lazily on the first async call; use `create()` to hydrate eagerly).
        Without a DSN it bridges to the platform's in-memory adapter and persists nothing.
        """
        ams = _import_platform()
        dsn = dsn or os.environ.get(MEMORY_DSN_ENV)
        if not dsn:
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

        bridge = ams.CompositeMemoryService.from_postgres_stack(
            dsn,
            embedding_adapter=default_embedding_adapter(),
            extractor_adapter=ams.RuleBasedMockExtractorAdapter(),
            default_tenant_id=tenant_id,
        )
        return cls(
            generalizability_engine,
            consensus_threshold=consensus_threshold,
            composite_bridge=bridge,
            artifact_store=PlaybookArtifactStore(bridge.playbook_adapter, bridge.embedder),
        )

    @classmethod
    async def create(
        cls,
        generalizability_engine: GeneralizabilityEngine,
        *,
        dsn: str | None = None,
        tenant_id: str = "default_enterprise",
        consensus_threshold: int = 2,
    ) -> SharedLearningMemoryService:
        """Startup factory: Postgres-backed and hydrated when a DSN (or env) is set, else in-memory."""
        if not (dsn or os.environ.get(MEMORY_DSN_ENV)):
            return cls(generalizability_engine, consensus_threshold=consensus_threshold)
        svc = cls.create_with_composite_platform(
            generalizability_engine,
            tenant_id=tenant_id,
            consensus_threshold=consensus_threshold,
            dsn=dsn,
        )
        await svc.hydrate()
        return svc

    async def hydrate(self) -> None:
        """Loads every persisted artifact into the in-process cache (call once at startup)."""
        if self._store is None:
            return
        await self._store.init_schema()
        for art in await self._store.load_all():
            self._artifacts[art.artifact_id] = art
            self._reindex(art)
        self._hydrated = True

    async def close(self) -> None:
        if self._store is not None:
            await self._store.close()

    async def _ensure_hydrated(self) -> None:
        if not self._hydrated:
            await self.hydrate()

    # ------------------------------------------------------------------
    # Index + persistence helpers
    # ------------------------------------------------------------------

    def _reindex(self, art: LearnedArtifact) -> None:
        active = art.invalidated_at is None
        key = (art.tenant_id, art.trigger_skeleton)
        if art.kind == ArtifactKind.VERIFIED_TEMPLATE:
            if active and art.scope == ShareScope.TENANT_SHARED:
                self._template_index[key] = art.artifact_id
            elif self._template_index.get(key) == art.artifact_id:
                del self._template_index[key]
        private = self._private_index.setdefault((art.tenant_id, art.author_user_id), set())
        if active and art.scope == ShareScope.PRIVATE_USER:
            private.add(art.artifact_id)
        else:
            private.discard(art.artifact_id)

    async def save_artifact(self, art: LearnedArtifact) -> None:
        """Re-indexes a (possibly mutated) artifact and writes it through to the store."""
        self._reindex(art)
        if self._store is not None:
            await self._store.save(art)

    @staticmethod
    def _visible(art: LearnedArtifact, principal: AuthPrincipal) -> bool:
        if art.scope == ShareScope.PRIVATE_USER:
            return art.tenant_id == principal.tenant_id and art.author_user_id == principal.user_id
        if art.scope == ShareScope.TENANT_CANDIDATE:
            # Quarantined candidate is only visible to its corroborating authors until promoted
            return (
                art.tenant_id == principal.tenant_id
                and principal.user_id in art.corroborating_users
            )
        if art.scope == ShareScope.TENANT_SHARED:
            return art.tenant_id == principal.tenant_id
        return True  # PORTABLE_PLAYBOOK: de-identified structural pattern

    # ------------------------------------------------------------------
    # Sharable NL2SQL Artifact API
    # ------------------------------------------------------------------

    async def ingest_artifacts(
        self,
        artifacts: Sequence[LearnedArtifact],
        *,
        app_name: str = "adk_nl2sql",
        may_replace_shared: bool = False,
    ) -> list[LearnedArtifact]:
        """
        Stores or merges learned artifacts, auto-promoting corroborated candidates.

        Corroboration counts distinct `author_user_id`s across ingestions (one per artifact);
        an artifact's own `corroborating_users` list is not trusted. Callers must set the
        author from an authenticated principal. A shared template's SQL is only replaced
        (and un-invalidated) when `may_replace_shared` is set (a steward) or it was retired.
        """
        await self._ensure_hydrated()
        promoted_or_shared: list[LearnedArtifact] = []

        for incoming in artifacts:
            existing = self._artifacts.get(incoming.artifact_id)
            if existing is None:
                target = incoming.model_copy(
                    update={"corroborating_users": [incoming.author_user_id]}
                )
                self._artifacts[target.artifact_id] = target
                if target.scope in (ShareScope.TENANT_SHARED, ShareScope.PORTABLE_PLAYBOOK):
                    promoted_or_shared.append(target)
            else:
                target = existing
                if incoming.author_user_id not in target.corroborating_users:
                    target.corroborating_users.append(incoming.author_user_id)
                newer_verified_sql = (
                    incoming.verified_by_execution
                    and incoming.canonical_sql_ast
                    and incoming.canonical_sql_ast != target.canonical_sql_ast
                )
                shared = target.scope in (ShareScope.TENANT_SHARED, ShareScope.PORTABLE_PLAYBOOK)
                if (target.kind == ArtifactKind.VERIFIED_TEMPLATE and newer_verified_sql
                        and (may_replace_shared or not shared or target.invalidated_at)):
                    # A newer verified SQL supersedes the old template; its track record restarts.
                    target.canonical_sql_ast = incoming.canonical_sql_ast
                    target.slot_bindings = dict(incoming.slot_bindings)
                    target.referenced_columns = list(incoming.referenced_columns)
                    target.schema_version_hash = incoming.schema_version_hash
                    target.alpha_hits = incoming.alpha_hits
                    target.beta_misses = 0
                    target.invalidated_at = None
                else:
                    target.alpha_hits += 1
                if incoming.verified_by_execution:
                    target.verified_by_execution = True

            if (
                target.scope == ShareScope.TENANT_CANDIDATE
                and len(target.corroborating_users) >= self._consensus_threshold
            ):
                target.scope = ShareScope.TENANT_SHARED
                promoted_or_shared.append(target)

            await self.save_artifact(target)

        return promoted_or_shared

    async def record_feedback(
        self,
        artifact_id: str,
        principal: AuthPrincipal,
        *,
        correct: bool,
        invalidate_at_or_below: float = 0.5,
    ) -> LearnedArtifact | None:
        """
        Records a hit (`correct=True`) or miss (user marked the answer wrong, critic rejected a
        served template). A single miss drops a fresh template below the Tier-0 reliability
        floor (demotion); once misses reach hits it is invalidated and never served again.
        Returns the updated artifact, or `None` if it does not exist / is not visible.
        """
        await self._ensure_hydrated()
        art = self._artifacts.get(artifact_id)
        if art is None or not self._visible(art, principal):
            return None
        # Playbooks are shared across tenants: one tenant's users may not demote them.
        if (
            not correct
            and art.scope == ShareScope.PORTABLE_PLAYBOOK
            and PLATFORM_ADMIN_ROLE not in principal.roles
        ):
            raise PermissionError("only a platform admin can mark a portable playbook wrong")
        voter = f"{principal.tenant_id}:{principal.user_id}"
        if voter in art.feedback_by:
            return art  # one vote per user, so one user can't retire a shared template alone
        art.feedback_by.append(voter)
        if correct:
            art.alpha_hits += 1
        else:
            art.beta_misses += 1
            authority = bool(set(principal.roles) & FEEDBACK_AUTHORITY_ROLES)
            if (
                art.reliability <= invalidate_at_or_below
                and art.invalidated_at is None
                and (art.beta_misses >= 2 or authority)
            ):
                art.invalidated_at = utc_now_iso()
        await self.save_artifact(art)
        return art

    def list_visible(self, principal: AuthPrincipal) -> list[LearnedArtifact]:
        """Artifacts this caller may see (same rule as retrieval and feedback)."""
        return [a for a in self._artifacts.values() if self._visible(a, principal)]

    async def delete_artifact(self, artifact_id: str, principal: AuthPrincipal) -> bool:
        """
        Deletes an artifact. Only its author (same tenant) or a tenant admin may delete;
        portable playbooks only by a platform admin. Raises `PermissionError` otherwise.
        """
        await self._ensure_hydrated()
        art = self._artifacts.get(artifact_id)
        if art is None:
            return False
        roles = set(principal.roles)
        if art.scope == ShareScope.PORTABLE_PLAYBOOK:
            allowed = PLATFORM_ADMIN_ROLE in roles
        else:
            allowed = art.tenant_id == principal.tenant_id and (
                art.author_user_id == principal.user_id or bool(roles & TENANT_ADMIN_ROLES)
            )
        if not allowed:
            raise PermissionError(f"{principal.user_id} may not delete artifact {artifact_id}")
        del self._artifacts[artifact_id]
        art.invalidated_at = art.invalidated_at or utc_now_iso()
        self._reindex(art)  # inactive -> drops it from both indexes
        if self._store is not None:
            await self._store.delete(art)
        return True

    def lookup_tier0_template(
        self,
        question: str,
        principal: AuthPrincipal,
        current_schema_hash: str,
        value_matches: list[ValueAliasMatch] | None = None,
        min_reliability: float = 0.85,
    ) -> tuple[LearnedArtifact, str] | None:
        """
        Tier-0 skeleton template lookup: dict lookups keyed by skeleton and by the caller's
        private rules (no scan over all artifacts).
        Returns `(template_artifact, bound_canonical_sql)` if a verified, non-stale tenant template
        matches the incoming question's masked skeleton AND user has zero overriding private rules.
        """
        # If user has a conflicting private preference matching this query, skip shared template cache
        q_tokens = set(tokenize(question))
        for pid in self._private_index.get((principal.tenant_id, principal.user_id), ()):
            if set(tokenize(self._artifacts[pid].trigger_skeleton)) & q_tokens:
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
            if art.invalidated_at is not None or not self._visible(art, principal):
                continue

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
        await self._ensure_hydrated()
        # The assistant keys ADK users as "tenant:user" so memory stays tenant-scoped.
        tenant, _, uid = user_id.rpartition(":")
        principal = (
            AuthPrincipal(user_id=uid, tenant_id=tenant) if tenant else AuthPrincipal(user_id=user_id)
        )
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

        if self._composite_bridge is not None:
            # The platform holds the session memory when bridged (Postgres when configured)
            bridged = await self._composite_bridge.search_memory(
                app_name=app_name, user_id=user_id, query=query
            )
            memories.extend(bridged.memories)
            return SearchMemoryResponse(memories=memories[:10])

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
            # ADK passes a bare user_id: treated as a default-tenant principal (no admin roles),
            # so only the artifact's own author can delete through this path.
            await self.delete_artifact(memory_id, AuthPrincipal(user_id=user_id))
        self._raw_entries = [
            (a, u, e)
            for (a, u, e) in self._raw_entries
            if not (a == app_name and u == user_id and e.id == memory_id)
        ]
