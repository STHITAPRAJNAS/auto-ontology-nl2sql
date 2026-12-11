"""Native Google ADK 2.15+ BaseMemoryService with Sub-Millisecond Sharable Learning & Composite Bridge."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from itertools import islice
from typing import Any

import sqlglot
from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

from ..identifiers import asset_key
from ..models import (
    STEWARD_ROLE,
    ArtifactKind,
    AuthPrincipal,
    LearnedArtifact,
    ShareScope,
    ValueAliasMatch,
    split_principal_key,
    utc_now_iso,
)
from ..ontology.ast_linter import parse_statements, render_sql, tables_as_run
from ..ontology.graph import EnterpriseOntologyGraph, tokenize
from .generalizability import QUOTED_VALUE_NODES, GeneralizabilityEngine, QuestionSkeleton

MEMORY_DSN_ENV = "NL2SQL_MEMORY_DSN"
# Matches the platform's pgvector columns (adk-memory-platform docs/sql/001_*.sql).
EMBEDDING_DIM = 1536
TENANT_ADMIN_ROLES = frozenset({"tenant_admin", "admin"})
PLATFORM_ADMIN_ROLE = "platform_admin"
# Roles whose single "wrong" vote retires a template (others need a second distinct user).
FEEDBACK_AUTHORITY_ROLES = {STEWARD_ROLE, "tenant_admin", "admin", PLATFORM_ADMIN_ROLE}


def parse_sql(sql: str, dialect: str | None) -> sqlglot.exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read=dialect)
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError):
        return None


def _parse_first(sql: str, dialect: str | None) -> sqlglot.exp.Expression | None:
    # The linter's parse (backtick fallback): a learning parses wherever its SQL linted.
    try:
        return parse_statements(sql, dialect)[0]
    except Exception:
        return None


def carries_stored_values(tree: sqlglot.exp.Expression) -> bool:
    """The one "carries stored values" test on someone else's parsed SQL (learnings, Tier-0,
    benchmarks, harvested candidates): any quoted value literal. Parsed in the SQL's dialect, so
    a Databricks double-quoted string counts and a quote inside a comment does not. A quoted slot
    placeholder ('__SLOT_REGION_1__') counts too, which fails closed. Numbers do not count
    (known limit: hiding every SQL with a number would hide nearly all SQL)."""
    return any(isinstance(n, QUOTED_VALUE_NODES) or (isinstance(n, sqlglot.exp.Literal) and n.is_string)
               for n in tree.walk())


def normalize_tree(parsed: sqlglot.exp.Expression) -> str:
    """The one SQL normalizer (templates, trusted matching, benchmark dedup): AST round-trip with
    case-folded identifiers."""
    return parsed.sql(normalize=True)


def normalized_sql(sql: str, dialect: str | None) -> str | None:
    parsed = parse_sql(sql, dialect)
    return None if parsed is None else normalize_tree(parsed)


def _flatten_and(expr: sqlglot.exp.Expression) -> list[sqlglot.exp.Expression]:
    if isinstance(expr, sqlglot.exp.Paren) and isinstance(expr.this, sqlglot.exp.And):
        return _flatten_and(expr.this)
    if isinstance(expr, sqlglot.exp.And):
        return _flatten_and(expr.this) + _flatten_and(expr.expression)
    return [expr]


def _canonicalize_predicates(ast: sqlglot.exp.Expression) -> None:
    """Canonicalize commutative `=` operands and associative/commutative `AND` chains in place."""
    for eq in list(ast.find_all(sqlglot.exp.EQ)):
        left_s = normalize_tree(eq.this)
        right_s = normalize_tree(eq.expression)
        if right_s < left_s:
            left_copy = eq.this.copy()
            eq.set("this", eq.expression.copy())
            eq.set("expression", left_copy)

    for node in list(ast.walk()):
        if isinstance(node, sqlglot.exp.And) and not isinstance(
            node.parent, (sqlglot.exp.And, sqlglot.exp.Paren)
        ):
            parts = sorted(_flatten_and(node), key=normalize_tree)
            rebuilt = parts[0].copy()
            for p in parts[1:]:
                rebuilt = sqlglot.exp.and_(rebuilt, p.copy(), copy=False)
            node.replace(rebuilt)


def _canonical_template_fingerprint(sql: str | None, dialect: str | None = None) -> str | None:
    """AST-scoped structural fingerprint for template corroboration across independent LLM runs.

    Two SQL templates compute the same relational result when they differ only by unreferenced
    top-level SELECT output aliases, single-instance table aliases (excluding self-joins and
    nested subqueries/CTEs), commutative `=` / `AND` ordering, or plain INNER JOIN table order.
    """
    if not sql:
        return None
    tree = parse_sql(sql, None) or (parse_sql(sql, dialect) if dialect else None)
    if tree is None:
        return None
    ast = tree.copy()
    if isinstance(ast, sqlglot.exp.Select):
        referenced_idents: set[str] = set()
        for clause_key in ("group", "having", "order"):
            clause = ast.args.get(clause_key)
            if clause is not None:
                for col in clause.find_all(sqlglot.exp.Column):
                    if not col.table:
                        referenced_idents.add(col.name.lower())
        ast.set(
            "expressions",
            [
                proj.this.copy()
                if isinstance(proj, sqlglot.exp.Alias)
                and proj.alias
                and proj.alias.lower() not in referenced_idents
                else proj
                for proj in ast.expressions
            ],
        )

        has_nested_query = any(
            isinstance(n, (sqlglot.exp.Select, sqlglot.exp.Union, sqlglot.exp.CTE)) and n is not ast
            for n in ast.walk()
        )
        from_clause = ast.args.get("from_") or ast.args.get("from")
        joins = list(ast.args.get("joins") or [])
        if (
            not has_nested_query
            and not ast.args.get("with_")
            and from_clause is not None
            and isinstance(from_clause.this, sqlglot.exp.Table)
            and all(isinstance(j.this, sqlglot.exp.Table) for j in joins)
        ):
            tbl_nodes: list[sqlglot.exp.Table] = [from_clause.this, *(j.this for j in joins)]
            phys_names = [
                ".".join(p.lower() for p in (t.catalog, t.db, t.name) if p) for t in tbl_nodes
            ]
            short_names = [t.name.lower() for t in tbl_nodes]
            if len(set(phys_names)) == len(phys_names) and len(set(short_names)) == len(short_names):
                alias_to_short: dict[str, str] = {}
                for t in tbl_nodes:
                    alias_to_short[(t.alias or t.name).lower()] = t.name.lower()
                    alias_to_short[t.name.lower()] = t.name.lower()
                    t.set("alias", None)
                for col in ast.find_all(sqlglot.exp.Column):
                    if col.table and col.table.lower() in alias_to_short:
                        col.set(
                            "table",
                            sqlglot.exp.Identifier(
                                this=alias_to_short[col.table.lower()], quoted=False
                            ),
                        )
                    elif (
                        not col.table
                        and len(tbl_nodes) == 1
                        and not col.name.startswith("__SLOT_")
                    ):
                        col.set(
                            "table",
                            sqlglot.exp.Identifier(this=short_names[0], quoted=False),
                        )
                if joins and all(
                    not j.side and not j.kind and not j.args.get("using") for j in joins
                ):
                    predicates: list[sqlglot.exp.Expression] = [
                        j.args["on"].copy() for j in joins if j.args.get("on") is not None
                    ]
                    if ast.args.get("where") is not None:
                        predicates.append(ast.args["where"].this.copy())
                    sorted_tables = sorted(tbl_nodes, key=normalize_tree)
                    from_clause.set("this", sorted_tables[0].copy())
                    ast.set("joins", [sqlglot.exp.Join(this=t.copy()) for t in sorted_tables[1:]])
                    if predicates:
                        combined = predicates[0]
                        for p in predicates[1:]:
                            combined = sqlglot.exp.and_(combined, p, copy=False)
                        ast.set("where", sqlglot.exp.Where(this=combined))

    _canonicalize_predicates(ast)
    return normalize_tree(ast)


def equivalent_template_sql(
    sql_a: str | None, sql_b: str | None, dialect: str | None = None
) -> bool:
    if not sql_a or not sql_b:
        return False
    if sql_a == sql_b:
        return True
    fp_a = _canonical_template_fingerprint(sql_a, dialect)
    fp_b = _canonical_template_fingerprint(sql_b, dialect)
    return fp_a is not None and fp_a == fp_b


def _table_names(parsed: sqlglot.exp.Expression) -> frozenset[str]:
    # Cheap template-match pre-check only (CTE names included); never an access rule; use
    # shows_only_visible_tables / physical_tables for visibility.
    return frozenset(t.name.lower() for t in parsed.find_all(sqlglot.exp.Table))


def shows_only_visible_tables(onto: EnterpriseOntologyGraph, art: LearnedArtifact, principal: AuthPrincipal) -> bool:
    """True when the learning names at least one table, and every table its SQL reads (linter
    RBAC rule: the name as written) and every table of its referenced columns is visible to
    `principal`, so it may be shown, each table under its own provider's name rules (`onto`). A learning with no table evidence fails closed; a `*`
    principal skips the table check (row-filtered ones still get no stored values). Another
    user's learning that carries stored values (a value mapping, slot values, or
    `carries_stored_values` SQL in either parse) is hidden from row-filtered callers
    (`AuthPrincipal.can_see`). Portable playbooks are exempt: their SQL is rebuilt from
    placeholders only (`deidentify_to_portable_playbook`)."""
    if art.scope == ShareScope.PORTABLE_PLAYBOOK:
        return True
    if "*" in principal.allowed_catalogs and not principal.row_filter_attributes:
        return True
    own = art.tenant_id == principal.tenant_id and art.author_user_id == principal.user_id
    filtered_other = not own and bool(principal.row_filter_attributes)
    if filtered_other and (art.kind == ArtifactKind.VALUE_MAPPING or art.slot_bindings):
        # Not a speed-up: the ONLY rule hiding these from row-filtered callers. A value mapping or
        # slot binding holds its values outside the SQL, which may itself be plain. Keep it.
        return False
    parsed = native = None
    if art.canonical_sql_ast:
        # Canonical SQL is dialect-neutral text, but its CTE rules are those of the dialect it was
        # checked in (None, the strictest, when unknown). Raw fallback text needs that dialect.
        parsed = _parse_first(art.canonical_sql_ast, None)
        if art.sql_dialect and (parsed is None or filtered_other):
            native = _parse_first(art.canonical_sql_ast, art.sql_dialect)
        parsed = parsed or native
        if parsed is None or (not own and any(n.comments for n in parsed.walk())):
            return False  # a comment (raw fallback text) may hold a value or table no check sees
    # Values in either parse: raw (untranspiled) fallback text may show its values only in its
    # own dialect ($$x$$), and a failed own-dialect parse fails closed.
    values = filtered_other and parsed is not None and (
        carries_stored_values(parsed)
        or (bool(art.sql_dialect) and (native is None or carries_stored_values(native))))
    if "*" in principal.allowed_catalogs:
        return principal.can_see((), values=values)
    tables = [ref.rpartition(".")[0] for ref in art.referenced_columns]
    read = []
    if parsed is not None:
        try:
            read = tables_as_run(parsed, art.sql_dialect)
        except Exception:
            return False
    return (bool(tables or read) and onto.sql_tables_visible(principal, read, art.sql_dialect)
            and onto.visible(principal, tables, values=values))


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


EMBEDDING_PROVIDER_ENV = "NL2SQL_EMBEDDING_PROVIDER"
EMBEDDING_MODEL_ENV = "NL2SQL_EMBEDDING_MODEL"


class GenaiMatryoshkaEmbeddingAdapter:
    """Google GenAI neural embedding adapter requesting exact `output_dimensionality` (e.g. 1536)."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = EMBEDDING_DIM,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not self._api_key:
            raise RuntimeError(
                "NL2SQL_EMBEDDING_PROVIDER=gemini requires GOOGLE_API_KEY or GEMINI_API_KEY."
            )
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def embed(self, text: str) -> list[float]:
        import asyncio
        import math

        client = self._get_client()
        resp = await asyncio.to_thread(
            client.models.embed_content,
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=self.output_dimensionality),
        )
        values = list(resp.embeddings[0].values)
        if len(values) != self.output_dimensionality:
            raise RuntimeError(
                f"Expected {self.output_dimensionality}-d embedding from {self.model}, got {len(values)}"
            )
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values] if norm > 0 else values


class OllamaNeuralEmbeddingAdapter:
    """Local Ollama neural embedding adapter (`/api/embed`, e.g. `nomic-embed-text`), L2-normalized
    and zero-padded to `output_dimensionality` (preserving exact cosine similarity in pgvector)."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        output_dimensionality: int = EMBEDDING_DIM,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ).rstrip("/")

    async def embed(self, text: str) -> list[float]:
        import math

        import httpx

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": text,
                    "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "30m"),
                },
            )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Ollama /api/embed failed for model={self.model!r} "
                f"(HTTP {resp.status_code}): {resp.text[:300]}"
            )
        embeddings = resp.json().get("embeddings") or []
        if not embeddings or not embeddings[0]:
            raise RuntimeError(f"Ollama /api/embed returned empty embedding for model={self.model!r}")
        values = [float(v) for v in embeddings[0]]
        if len(values) > self.output_dimensionality:
            raise RuntimeError(
                f"Ollama model {self.model!r} dim {len(values)} exceeds pgvector column dim {self.output_dimensionality}"
            )
        norm = math.sqrt(sum(v * v for v in values))
        normed = [v / norm for v in values] if norm > 0 else values
        if len(normed) < self.output_dimensionality:
            normed.extend([0.0] * (self.output_dimensionality - len(normed)))
        return normed


def default_embedding_adapter(dim: int = EMBEDDING_DIM, provider: str | None = None) -> Any:
    """Resolve the embedding adapter for pgvector persistence.

    Explicit `provider` or `NL2SQL_EMBEDDING_PROVIDER` (`gemini` | `ollama` | `sentence-transformers` | `hash`)
    fails loudly if its dependency or API key is missing. When unset, uses local
    `sentence-transformers` if installed, else deterministic hash embeddings for offline execution.
    """
    ams = _import_platform()
    chosen = (provider or os.environ.get(EMBEDDING_PROVIDER_ENV) or "").strip().lower()
    model = (os.environ.get(EMBEDDING_MODEL_ENV) or "").strip()
    if chosen == "gemini":
        return GenaiMatryoshkaEmbeddingAdapter(
            model=model or "gemini-embedding-001",
            output_dimensionality=dim,
        )
    if chosen == "ollama":
        return OllamaNeuralEmbeddingAdapter(
            model=model or "nomic-embed-text",
            output_dimensionality=dim,
        )
    if chosen in ("sentence-transformers", "sentence_transformers", "st"):
        import sentence_transformers  # type: ignore[import-not-found]  # noqa: F401

        return ams.LocalSentenceTransformerEmbeddingAdapter(
            model_name=model or "all-MiniLM-L6-v2",
            target_dim=dim,
        )
    if chosen == "hash":
        return ams.DeterministicHashEmbeddingAdapter(dim=dim)
    if chosen:
        raise ValueError(
            f"Unknown {EMBEDDING_PROVIDER_ENV}={chosen!r}; expected 'gemini', 'ollama', 'sentence-transformers', or 'hash'."
        )
    try:
        import sentence_transformers  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return ams.DeterministicHashEmbeddingAdapter(dim=dim)
    return ams.LocalSentenceTransformerEmbeddingAdapter(target_dim=dim)


def _key_principal(key: str) -> AuthPrincipal | None:
    """The ADK user key (`AuthPrincipal.key`, or a legacy/bare id) as a principal with no table
    grants and no roles (the caller's real grants are unknown here). None when ambiguous."""
    parts = split_principal_key(key)
    if parts is None:
        return None
    tenant, uid = parts
    return AuthPrincipal(user_id=uid, allowed_catalogs=(), **({"tenant_id": tenant} if tenant is not None else {}))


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
        # tenant_id -> {trigger_skeleton -> artifact_id} of the active shared templates
        self._template_index: dict[str, dict[str, str]] = {}
        # artifact_id -> (sql key, table names, SQL bound with its own slots, normalized); see
        # _template_match_info. Lets find_trusted_template skip a parse per template.
        self._template_sql_cache: dict[
            str, tuple[tuple[Any, ...], frozenset[str] | None, str | None]
        ] = {}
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
        if art.kind == ArtifactKind.VERIFIED_TEMPLATE:
            tenant_templates = self._template_index.setdefault(art.tenant_id, {})
            if active and art.scope == ShareScope.TENANT_SHARED:
                displaced = tenant_templates.get(art.trigger_skeleton)
                if displaced and displaced != art.artifact_id:  # a takeover: old owner's cache is dead
                    self._template_sql_cache.pop(displaced, None)
                tenant_templates[art.trigger_skeleton] = art.artifact_id
                self._template_match_info(art)
            elif tenant_templates.get(art.trigger_skeleton) == art.artifact_id:
                del tenant_templates[art.trigger_skeleton]
                self._template_sql_cache.pop(art.artifact_id, None)
        private = self._private_index.setdefault((art.tenant_id, art.author_user_id), set())
        if active and art.scope == ShareScope.PRIVATE_USER:
            private.add(art.artifact_id)
        else:
            private.discard(art.artifact_id)

    def _template_match_info(
        self, art: LearnedArtifact
    ) -> tuple[frozenset[str] | None, str | None]:
        """(table names, normalized SQL bound with the template's own slots), recomputed only
        when the template's SQL or slot bindings change."""
        key = (art.canonical_sql_ast, art.trigger_skeleton, tuple(sorted(art.slot_bindings.items())))
        cached = self._template_sql_cache.get(art.artifact_id)
        if cached is None or cached[0] != key:
            sql = art.canonical_sql_ast
            raw = parse_sql(sql, None) if sql else None
            # Slot binding swaps literals only, so the table set holds for every binding.
            tables = None if raw is None else _table_names(raw)
            own = QuestionSkeleton(art.trigger_skeleton, dict(art.slot_bindings))
            bound = self._gen.bind_template_slots(sql, own) if sql and raw else None
            cached = (key, tables, normalized_sql(bound, None) if bound else None)
            self._template_sql_cache[art.artifact_id] = cached
        return cached[1], cached[2]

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
        A steward's (`may_replace_shared`) verified template is shared and trusted at once.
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
                # A steward re-teaching a retired template's exact SQL revives it like new SQL.
                same_sql = incoming.canonical_sql_ast == target.canonical_sql_ast or (
                    target.kind == ArtifactKind.VERIFIED_TEMPLATE
                    and equivalent_template_sql(
                        incoming.canonical_sql_ast,
                        target.canonical_sql_ast,
                        incoming.sql_dialect or target.sql_dialect,
                    )
                )
                newer_verified_sql = (
                    incoming.verified_by_execution
                    and incoming.canonical_sql_ast
                    and (not same_sql or (may_replace_shared and target.invalidated_at))
                )
                shared = target.scope in (ShareScope.TENANT_SHARED, ShareScope.PORTABLE_PLAYBOOK)
                if (target.kind == ArtifactKind.VERIFIED_TEMPLATE and newer_verified_sql
                        and (may_replace_shared or not shared or target.invalidated_at)):
                    # A newer verified SQL supersedes the old template; its track record restarts,
                    # and so does consensus: only users who produced this SQL corroborate it.
                    target.corroborating_users = [incoming.author_user_id]
                    target.canonical_sql_ast = incoming.canonical_sql_ast
                    target.sql_dialect = incoming.sql_dialect  # visibility judges the SQL in its own dialect
                    target.slot_bindings = dict(incoming.slot_bindings)
                    target.referenced_columns = list(incoming.referenced_columns)
                    target.schema_version_hash = incoming.schema_version_hash
                    target.alpha_hits = incoming.alpha_hits
                    target.beta_misses = 0
                    target.invalidated_at = None
                    target.feedback_by = []  # earlier votes were on the old SQL
                    # Trust belongs to whoever supplied the SQL stored now: a non-steward's SQL
                    # goes back through consensus like any new candidate.
                    target.passed_regression_gate = may_replace_shared
                    if not may_replace_shared and target.scope == ShareScope.TENANT_SHARED:
                        target.scope = ShareScope.TENANT_CANDIDATE
                else:
                    target.alpha_hits += 1
                if incoming.verified_by_execution:
                    target.verified_by_execution = True

            # A steward's template is shared and trusted at any scope (also one an analyst
            # self-confirmed); other candidates need consensus.
            steward_template = (may_replace_shared and target.kind == ArtifactKind.VERIFIED_TEMPLATE
                                and target.scope != ShareScope.PORTABLE_PLAYBOOK)
            consensus = (target.scope == ShareScope.TENANT_CANDIDATE
                         and len(target.corroborating_users) >= self._consensus_threshold)
            if (steward_template or consensus) and not (
                target.scope == ShareScope.TENANT_SHARED and target.passed_regression_gate
            ):
                target.scope = ShareScope.TENANT_SHARED
                target.passed_regression_gate = True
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
        # Same rule as list_visible: a learning over tables the caller cannot see reads as missing.
        if art is None or not self._visible(art, principal) or not shows_only_visible_tables(self._gen._ontology, art, principal):
            return None
        # Playbooks are shared across tenants: one tenant's users may not demote them.
        if (
            not correct
            and art.scope == ShareScope.PORTABLE_PLAYBOOK
            and PLATFORM_ADMIN_ROLE not in principal.roles
        ):
            raise PermissionError("only a platform admin can mark a portable playbook wrong")
        # A legacy "tenant:user" vote also counts as this caller's (fails closed if ambiguous).
        legacy = f"{principal.tenant_id}:{principal.user_id}"
        if principal.key in art.feedback_by or legacy in art.feedback_by:
            return art  # one vote per user, so one user can't retire a shared template alone
        art.feedback_by.append(principal.key)
        if correct and art.scope == ShareScope.TENANT_CANDIDATE and art.invalidated_at is None:
            # A user confirmed the answer: the correctness signal a candidate waits for. The
            # confirmation shares it; only a steward's confirmation makes it trusted SQL.
            art.scope = ShareScope.TENANT_SHARED
            art.passed_regression_gate = STEWARD_ROLE in principal.roles
        elif correct:
            art.alpha_hits += 1
            if (STEWARD_ROLE in principal.roles and art.scope == ShareScope.TENANT_SHARED
                    and art.kind == ArtifactKind.VERIFIED_TEMPLATE):
                art.passed_regression_gate = True  # a steward approved this shared SQL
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
        """Artifacts this caller may see (same rule as retrieval and feedback), minus those whose
        SQL reads tables the caller cannot see."""
        return [a for a in self._artifacts.values()
                if self._visible(a, principal) and shows_only_visible_tables(self._gen._ontology, a, principal)]

    async def delete_artifact(self, artifact_id: str, principal: AuthPrincipal) -> bool:
        """
        Deletes an artifact. Only its author (same tenant) or a tenant admin may delete;
        portable playbooks only by a platform admin. Returns False when it does not exist or the
        caller cannot see it; raises `PermissionError` when it is visible but not deletable.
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
        # As in record_feedback, a learning the caller cannot see reads as missing (no existence
        # oracle); admins may still delete tenant learnings they are not shown, over visible tables.
        if not shows_only_visible_tables(self._gen._ontology, art, principal) or not (allowed or self._visible(art, principal)):
            return False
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

        tenant_templates = self._template_index.get(principal.tenant_id, {})
        q_skel: QuestionSkeleton = self._gen.extract_question_skeleton(
            question, value_matches=value_matches
        )
        aid = tenant_templates.get(q_skel.skeleton)
        if not aid and value_matches:
            q_skel = self._gen.extract_question_skeleton(question, value_matches=None)
            aid = tenant_templates.get(q_skel.skeleton)
        if not aid:
            return None
        art = self._artifacts.get(aid)
        if (
            not art
            or art.invalidated_at is not None
            or art.schema_version_hash != current_schema_hash
            or art.reliability < min_reliability
            or not art.canonical_sql_ast
            # Same rule as listing and retrieval: no stored values to row-filtered callers.
            or not shows_only_visible_tables(self._gen._ontology, art, principal)
        ):
            return None

        bound_sql = self._gen.bind_template_slots(art.canonical_sql_ast, q_skel)
        if not bound_sql:
            return None
        return art, bound_sql

    def find_trusted_template(
        self,
        sql: str,
        dialect: str,
        principal: AuthPrincipal,
        question: str,
        value_matches: list[ValueAliasMatch] | None = None,
        current_schema_hash: str | None = None,
    ) -> LearnedArtifact | None:
        """Active TENANT_SHARED, regression-gated template of the caller's tenant whose SQL is the
        same query as `sql` (normalized AST). Slots are bound with the template's own taught values
        and with this question's values, so 'revenue in 2025' matches a template taught for 2024."""
        parsed = parse_sql(sql, dialect)
        if parsed is None:
            return None
        target = normalize_tree(parsed)
        target_tables = _table_names(parsed)
        q_skel = self._gen.extract_question_skeleton(question, value_matches=value_matches)
        # _template_index holds only active TENANT_SHARED templates; same tenant == visible.
        for aid in self._template_index.get(principal.tenant_id, {}).values():
            art = self._artifacts.get(aid)
            if (
                art is None
                or not art.passed_regression_gate
                or art.invalidated_at is not None
                or not art.canonical_sql_ast
                or art.schema_version_hash != current_schema_hash
            ):
                continue
            tables, own_bound = self._template_match_info(art)
            if tables is not None and tables != target_tables:
                continue  # different tables cannot be the same query; skip the parse
            if own_bound == target:
                return art
            bound = self._gen.bind_template_slots(art.canonical_sql_ast, q_skel)
            # Template SQL is in sqlglot's default dialect (transpiled with no `write`).
            if bound and normalized_sql(bound, None) == target:
                return art
        return None

    def retrieve_applicable_learnings(
        self,
        question: str,
        principal: AuthPrincipal,
        subgraph_assets: Sequence[str] | None = None,
        top_k: int = 6,
        dialect: str | None = None,
    ) -> list[LearnedArtifact]:
        """
        Retrieves active learnings visible to `principal`; SQL exemplars are written in `dialect`
        (the agent's target; stored SQL is sqlglot default, where `"x"` is a Spark string):
          1. Caller's own `PRIVATE_USER` rules
          2. Tenant-wide `TENANT_SHARED` verified grain/value/metric rules
          3. Global de-identified `PORTABLE_PLAYBOOK` analytical patterns
        """
        q_tokens = set(tokenize(question))
        asset_set = {asset_key(a) for a in (subgraph_assets or [])}

        scored: list[tuple[float, LearnedArtifact]] = []
        template_exemplars: list[tuple[float, LearnedArtifact]] = []

        for art in self._artifacts.values():
            if art.invalidated_at is not None or not self._visible(art, principal):
                continue

            art_tokens = set(tokenize(f"{art.title} {art.trigger_skeleton} {art.rule_instruction}"))
            token_overlap = len(q_tokens & art_tokens)

            col_asset_overlap = 0
            for ref in art.referenced_columns:
                ref_asset = asset_key(ref.rsplit(".", 1)[0])
                if ref_asset in asset_set:
                    col_asset_overlap += 1

            # Surface top structurally similar VERIFIED_TEMPLATEs as DAIL-SQL few-shot exemplars!
            if art.kind == ArtifactKind.VERIFIED_TEMPLATE:
                if (art.canonical_sql_ast and col_asset_overlap >= 1 and token_overlap >= 2
                        and token_overlap >= 0.5 * len(q_tokens)):
                    ex_score = (1.5 * token_overlap + 1.5 * col_asset_overlap) * art.reliability
                    exemplar_copy = art.model_copy(
                        update={
                            "rule_instruction": (
                                f"Verified SQL exemplar for `{art.trigger_skeleton}`: "
                                f"`{render_sql(art.canonical_sql_ast, None, dialect)}`"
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

        # Checked only for the best-scored learnings: a learning's SQL reaches the prompt, so it
        # must not read tables the caller cannot see.
        def visible(ranked: list[tuple[float, LearnedArtifact]]) -> Iterator[LearnedArtifact]:
            return (a for _, a in ranked if shows_only_visible_tables(self._gen._ontology, a, principal))
        selected = list(islice(visible(scored), max(1, top_k - 2)))
        selected.extend(islice(visible(template_exemplars), 2))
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
        # ADK users are keyed by `AuthPrincipal.key` so memory stays tenant-scoped. Entries are
        # projected by hand (no voters or corroborators); see `_learning_view` for that rule.
        principal = _key_principal(user_id)
        if principal is None:
            return SearchMemoryResponse(memories=[])  # ambiguous legacy key: fail closed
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
        principal = _key_principal(user_id)
        if memory_id in self._artifacts and principal is not None:
            # Dormant ADK path: no grants or admin roles, so it can only delete the caller's own
            # learnings that name no table; otherwise it fails closed.
            await self.delete_artifact(memory_id, principal)
        self._raw_entries = [
            (a, u, e)
            for (a, u, e) in self._raw_entries
            if not (a == app_name and u == user_id and e.id == memory_id)
        ]
