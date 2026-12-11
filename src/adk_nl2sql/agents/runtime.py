"""Low-Latency, High-Accuracy Google ADK 2.15+ Graph `Workflow` NL2SQL Orchestration Pipeline."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Literal

import sqlglot
import sqlglot.expressions as exp
from google.adk.agents import BaseAgent, Context, LlmAgent
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.adk.workflow import START, Workflow, node
from google.genai import types

from ..adapters.base import ProviderRegistry
from ..adapters.duckdb_adapter import is_truncated
from ..adapters.federated import FederatedQueryExecutor
from ..identifiers import asset_key
from ..learning.flywheel import SleepTimeFlywheel
from ..learning.generalizability import GeneralizabilityEngine
from ..learning.memory_service import SharedLearningMemoryService
from ..models import (
    AuthPrincipal,
    LearnedArtifact,
    NL2SQLResponse,
    ShareScope,
    ValueAliasMatch,
)
from ..ontology.ast_linter import (
    AccessRefusal,
    DeterministicSqlAstLinter,
    parse_statements,
    physical_tables,
)
from ..ontology.graph import EnterpriseOntologyGraph
from ..security import get_current_principal, principal_context
from .model_router import resolve_adk_model

MAX_EXPLORE_CALLS = 6
logger = logging.getLogger(__name__)


_CATALOG_QUERY = re.compile(r"\b(information_schema|sqlite_master|sqlite_schema|pg_catalog|duckdb_\w+)\b", re.I)

if TYPE_CHECKING:
    from ..governance_store import GovernanceStore


def json_safe_rows(tbl) -> list[dict[str, Any]]:
    """Arrow rows as JSON-safe values: tool responses and session state are serialized, and
    Decimal/date/time values crashed that (scored as errors on ~8% of BIRD questions)."""
    import datetime
    import decimal

    def conv(v):
        if isinstance(v, decimal.Decimal):
            return float(v)
        if isinstance(v, (datetime.date, datetime.time, datetime.datetime)):
            return v.isoformat()
        if isinstance(v, datetime.timedelta):
            return str(v)
        if isinstance(v, (bytes, bytearray)):
            return v.decode("utf-8", "replace")
        return v

    return [{k: conv(v) for k, v in row.items()} for row in tbl.to_pylist()]


_BOUNDARY_CODES = frozenset({"RBAC_ACCESS_DENIED", "FUNCTION_NOT_ALLOWED", "TYPE_NOT_ALLOWED",
                             "WRITE_OPERATION_BLOCKED", "NOT_ENGINE_TEXT"})


def boundary_refusal_message(exc: Exception) -> str:
    """`[CODE] text` for an execution-boundary refusal: physical_tables' own code
    (`FUNCTION_NOT_ALLOWED: ...`, `TYPE_NOT_ALLOWED: ...`, `RBAC_ACCESS_DENIED: ...`), else RBAC;
    `[SQL_RENDER_ERROR]` for an error that is not a refusal."""
    if not isinstance(exc, PermissionError):  # e.g. sqlglot cannot write the SQL for the engine
        return f"[SQL_RENDER_ERROR] {exc}"
    code, sep, rest = str(exc).partition(": ")
    if sep and code in _BOUNDARY_CODES:
        return f"[{code}] {rest}"
    return f"[RBAC_ACCESS_DENIED] {exc}"


class ContextGroundingAgent(BaseAgent):
    """Exported marker agent wrapper; runtime uses native ADK 2.15 `Workflow` `@node` functions."""


class SemanticExecutionCriticAgent(BaseAgent):
    """Exported marker agent wrapper; runtime uses native ADK 2.15 `Workflow` `@node` functions."""


class EnterpriseNL2SQLAgentEngine:
    """
    Production Multi-Provider, Auto-Ontology, Self-Learning NL2SQL Engine built natively on
    Google ADK 2.15's Graph `Workflow` (`from google.adk.workflow import Workflow, START, node`):

      START ──► tier0_and_context_grounder (@node, <3ms, 0 LLM calls)
                   ├─ route="tier0_hit"  ──► END (O(1) Verified Skeleton Template Cache!)
                   └─ route="synthesize" ──► sql_generator (LlmAgent + AST/Fan-Out/Cost callbacks)
                                                  │
                                                  ▼
                                             semantic_execution_critic (@node, <2ms)
                                                  ├─ route="repair"   ──► sql_generator (bounded loop)
                                                  └─ route="verified" ──► learning_publisher (@node) ──► END
    """

    def __init__(
        self,
        *,
        registry: ProviderRegistry,
        ontology: EnterpriseOntologyGraph,
        memory_service: SharedLearningMemoryService | None = None,
        model: str | BaseLlm | None = None,
        app_name: str = "adk_enterprise_nl2sql",
        max_loop_iterations: int = 3,
        max_subgraph_tables: int = 6,
        session_service: BaseSessionService | None = None,
        answer_columns: Literal["strict", "inclusive"] = "strict",
        allow_abstain: bool = True,
    ) -> None:
        """`answer_columns`: "strict" returns only the asked-for values; "inclusive" also keeps the
        identifying labels and the metric values used to rank or filter. `allow_abstain=False`
        removes the abstain tool, for workloads where every question is known to be answerable."""
        self.answer_columns = answer_columns
        self.allow_abstain = allow_abstain
        self.registry = registry
        self.ontology = ontology
        ontology.provider_dialect = registry.dialect_of  # every table follows its provider's name rules
        ontology.provider_defaults = registry.defaults_of
        self.generalizability = GeneralizabilityEngine(ontology)
        self.memory = memory_service or SharedLearningMemoryService(self.generalizability)
        self.linter = DeterministicSqlAstLinter(ontology, provider_dialect=registry.dialect_of)
        self.federated_executor = FederatedQueryExecutor(registry, ontology)
        for adapter in registry.all_providers():  # the execution gates know each provider's tables
            adapter.known_tables = ontology.provider_tables(adapter.provider_id)
            if (back := adapter.local_backing) is not None:
                back.known_tables = ontology.provider_tables(adapter.provider_id, back.capabilities.sqlglot_dialect)
        self.flywheel = SleepTimeFlywheel(ontology, self.memory, registry)
        self.app_name = app_name
        # Steward-written standing instructions per tenant (Genie-style "instructions").
        self.tenant_instructions: dict[str, list[str]] = {}
        # Per-tenant benchmark questions with known-good SQL: tenant -> benchmark_id -> item.
        self.tenant_benchmarks: dict[str, dict[str, dict[str, str]]] = {}
        # Postgres write-through for the governance data above; None keeps it in memory only.
        self.governance: GovernanceStore | None = None
        self.max_loop_iterations = max_loop_iterations
        self.max_subgraph_tables = max_subgraph_tables
        self._model = resolve_adk_model(model)

        self._session_service = session_service or build_session_service()
        self._workflow = self._build_adk_workflow()
        self._runner = Runner(
            app_name=self.app_name,
            node=self._workflow,
            session_service=self._session_service,
            memory_service=self.memory,
            auto_create_session=True,
        )

    def _build_adk_workflow(self) -> Workflow:
        engine = self

        @node(name="tier0_and_context_grounder")
        async def tier0_and_context_grounder(ctx: Context):
            question = str(ctx.state.get("current_question") or "")
            evidence = str(ctx.state.get("external_evidence") or "")
            retrieval_query = f"{question}\n{evidence}".strip() if evidence else question
            principal = get_current_principal()

            # 1. Sub-3ms Personalized PageRank + Steiner Join-Tree Ontology Pruning
            subgraph = engine.ontology.retrieve_subgraph(
                retrieval_query, principal=principal, max_tables=engine.max_subgraph_tables
            )
            provider_ids = subgraph.provider_ids or [engine.registry.get(None).provider_id]
            primary_adapter = engine.registry.get(provider_ids[0])
            target_dialect = primary_adapter.capabilities.sqlglot_dialect

            # 2. Tier-0 O(1) Verified Skeleton Template Cache (<5ms, ZERO LLM calls!)
            if not ctx.state.get("disable_tier0_cache"):
                hit = engine.memory.lookup_tier0_template(
                    question=question,
                    principal=principal,
                    current_schema_hash=engine.ontology.schema_version_hash(),
                    value_matches=subgraph.value_matches,
                )
                if hit is not None:
                    tmpl_art, bound_canonical_sql = hit
                    native_sql = primary_adapter.transpile_sql(bound_canonical_sql)
                    issues = engine.linter.lint(
                        native_sql, principal=principal, dialect=target_dialect
                    )
                    errors = [i for i in issues if i.severity == "error"]
                    if errors:
                        # The caller's missing table access, or a function or type the deployment
                        # does not allow, is not the template's fault: no vote.
                        if not any(i.code in ("RBAC_ACCESS_DENIED", "FUNCTION_NOT_ALLOWED", "TYPE_NOT_ALLOWED")
                                   for i in errors):
                            await engine.memory.record_feedback(
                                tmpl_art.artifact_id, principal, correct=False
                            )
                    else:
                        arrow_tbl, used_pids = (
                            await engine.federated_executor.execute_federated_sql(
                                native_sql, principal=principal, source_dialect=target_dialect
                            )
                        )
                        rows = json_safe_rows(arrow_tbl)
                        tmpl_art.alpha_hits += 1
                        ctx.state["tier0_hit_result"] = {
                            "sql": native_sql,
                            "provider_ids": used_pids,
                            "columns": list(arrow_tbl.column_names),
                            "rows": rows,
                            "template_id": tmpl_art.artifact_id,
                            "trusted": tmpl_art.scope == ShareScope.TENANT_SHARED
                            and tmpl_art.passed_regression_gate,
                            "subgraph_assets": [a.asset_fqn for a in subgraph.assets],
                        }
                        yield Event(
                            author="tier0_and_context_grounder",
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part(
                                        text=(
                                            f"Served from verified template "
                                            f"`{tmpl_art.artifact_id}` ({len(rows)} row(s))."
                                        )
                                    )
                                ],
                            ),
                            actions=EventActions(route="tier0_hit"),
                        )
                        return

            # 3. Scope-Aware Shared Learnings (`PRIVATE_USER` + `TENANT_SHARED` + `PORTABLE_PLAYBOOK`)
            shared_learnings = engine.memory.retrieve_applicable_learnings(
                question,
                principal=principal,
                subgraph_assets=[a.asset_fqn for a in subgraph.assets],
                dialect=target_dialect,
            )
            learnings_block = ""
            if shared_learnings:
                lines = ["### VERIFIED SHARED LEARNINGS & PORTABLE PLAYBOOKS"]
                for art in shared_learnings:
                    lines.append(f"- [{art.scope.value}] {art.rule_instruction}")
                learnings_block = "\n".join(lines)

            ctx.state["subgraph_prompt"] = subgraph.format_prompt_context(target_dialect)
            ctx.state["subgraph_assets"] = [a.asset_fqn for a in subgraph.assets]
            ctx.state["value_matches_json"] = [vm.model_dump() for vm in subgraph.value_matches]
            ctx.state["provider_ids"] = provider_ids
            ctx.state["target_dialect"] = target_dialect
            ctx.state["dialect_prompt"] = primary_adapter.capabilities.dialect_idioms_prompt
            ctx.state["shared_learnings_prompt"] = learnings_block
            instr = engine.tenant_instructions.get(principal.tenant_id) or []
            ctx.state["tenant_instructions_prompt"] = (
                "### TENANT INSTRUCTIONS (set by data stewards; follow them)\n"
                + "\n".join(f"- {t}" for t in instr)
            ) if instr else ""
            ctx.state["applied_learning_ids"] = [a.artifact_id for a in shared_learnings]
            ctx.state["failed_sql_attempts"] = []
            ctx.state["critic_repair_feedback"] = ""
            ctx.state["loop_iterations"] = 0
            ctx.state["explore_calls"] = 0
            ctx.state["last_tool_execution"] = None
            ctx.state["verified_execution"] = None

            yield Event(
                author="tier0_and_context_grounder",
                actions=EventActions(route="synthesize"),
            )

        @node(name="tier0_responder")
        async def tier0_responder(ctx: Context):
            hit = ctx.state.get("tier0_hit_result") or {}
            yield Event(
                author="tier0_responder",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=f"Template `{hit.get('template_id')}` executed ({len(hit.get('rows', []))} rows)."
                        )
                    ],
                ),
            )

        async def execute_verified_sql(sql: str, tool_context: ToolContext) -> dict[str, Any]:
            """Executes read-only analytical SQL across single or federated enterprise data providers."""
            if _CATALOG_QUERY.search(sql):
                # A catalog lookup is never the answer; keep it from becoming the final result.
                return {"status": "REJECTED", "sql": sql,
                        "error": "This reads the system catalog. Use explore_data for schema lookups, then "
                                 "call execute_verified_sql with the query that answers the question."}
            principal = get_current_principal()
            dialect = str(tool_context.state.get("target_dialect") or "databricks")
            try:
                arrow_tbl, used_providers = await engine.federated_executor.execute_federated_sql(
                    sql, principal=principal, source_dialect=dialect
                )
            except Exception as exc:
                err_msg = (boundary_refusal_message(exc) if isinstance(exc, AccessRefusal)
                           else f"[RUNTIME_SQL_ERROR] {exc}")
                failed = list(tool_context.state.get("failed_sql_attempts") or [])
                failed.append((sql, err_msg))
                tool_context.state["failed_sql_attempts"] = failed
                err_payload = {
                    "status": "EXECUTION_ERROR",
                    "sql": sql,
                    "error": err_msg,
                }
                tool_context.state["last_tool_execution"] = err_payload
                return err_payload

            rows = json_safe_rows(arrow_tbl)
            cols = list(arrow_tbl.column_names)
            payload = {
                "status": "OK",
                "sql": sql,
                "provider_ids": used_providers,
                "columns": cols,
                "rows": rows,
                "row_count": len(rows),
                "truncated": is_truncated(arrow_tbl),  # tell the model/user the answer is partial
            }
            tool_context.state["last_tool_execution"] = payload
            tool_context.state["critic_repair_feedback"] = ""
            # Skip redundant post-tool LLM chat summarization — cuts live LLM calls & latency by 50%!
            tool_context.actions.skip_summarization = True
            return payload

        async def explore_data(sql: str, tool_context: ToolContext) -> dict[str, Any]:
            """Run a small read-only lookup (at most 20 rows are returned to you) to check stored
            values, formats or relationships before writing the answer. This is NOT the answer:
            the result goes back to you, not to the user."""
            used = int(tool_context.state.get("explore_calls") or 0) + 1
            tool_context.state["explore_calls"] = used
            if used > MAX_EXPLORE_CALLS:
                return {"status": "BUDGET_EXHAUSTED",
                        "message": "Exploration budget used. Call execute_verified_sql with your final query now."}
            principal = get_current_principal()
            dialect = str(tool_context.state.get("target_dialect") or "databricks")
            try:
                tbl, _ = await engine.federated_executor.execute_federated_sql(
                    sql, principal=principal, source_dialect=dialect, final_row_limit=20
                )
            except Exception as exc:
                return {"status": "EXECUTION_ERROR", "error": str(exc)[:500]}
            return {
                "status": "OK",
                "columns": list(tbl.column_names),
                "rows": json_safe_rows(tbl),
                "truncated": is_truncated(tbl),
                "note": "Exploration preview only (not returned to the user). You MUST still call execute_verified_sql(sql=...) with the final query.",
            }

        async def abstain_unanswerable(
            missing_concepts: list[str], reason: str, tool_context: ToolContext
        ) -> dict[str, Any]:
            """Call ONLY when the user's question asks for domain concepts completely absent from the schema."""
            abstain_payload = {
                "status": "ABSTAINED",
                "missing_concepts": missing_concepts,
                "reason": reason,
            }
            tool_context.state["abstained_reason"] = reason
            tool_context.state["last_tool_execution"] = abstain_payload
            tool_context.actions.skip_summarization = True
            return abstain_payload

        projection_rule = (
            "2. PROJECTION: Select only the column(s) or value(s) the question asks for, in the order asked. Do not add unrequested label, ID or count columns; put ranking expressions in ORDER BY rather than SELECT.\n"
            if engine.answer_columns == "strict" else
            "2. PROJECTION: Return exactly the rows the question asks for (a single 'which/what is the highest/lowest' answer is ONE row, 'top N' is N rows, an overall aggregate is one row; never add context rows or a default LIMIT 10). In those rows, include every value asked for plus the identifying name/ID and the computed metric(s) used to rank, filter or compare (e.g. 'top teams by wins' includes the win counts). Extra columns are fine; extra rows are wrong.\n"
        )
        abstain_rule = (
            "5. If the question asks for entities or metrics completely absent from the ontology (not even via semantic synonym), call `abstain_unanswerable(missing_concepts=[...], reason=...)` instead of guessing.\n"
            if engine.allow_abstain else
            "5. Every question is answerable from this database: always produce your best SQL, exploring more tables if needed.\n"
        )

        def inject_ontology_dialect_and_memory(
            callback_context: Context, llm_request: LlmRequest
        ) -> LlmResponse | None:
            st = callback_context.state
            dynamic_blocks = [
                "You are an Enterprise Principal NL2SQL Architect.",
                (
                    "SQL Generation Contract:\n"
                    "1. If you are unsure of stored values, formats or how tables relate, check with `explore_data(sql=...)` first (small read-only lookups; results come back to you). Then call `execute_verified_sql(sql=...)` ONCE with the single read-only SELECT/WITH query that fully answers the question: whatever it returns is the final answer.\n"
                    + projection_rule
                    + "3. LITERALS & TYPES: Copy string literals exactly as they appear in the column `{samples: ...}` (case, spacing, codes). Use `CAST(x AS DOUBLE) / NULLIF(y, 0)` for rates, ratios and percentages.\n"
                    "4. GRAIN SAFETY: When summing or averaging columns on a parent `1` table while joining a `1:N` child table, ALWAYS pre-aggregate the child table by its join key in a `WITH` CTE first.\n"
                    + abstain_rule
                    + "6. Once `execute_verified_sql` returns `status: 'OK'` and answers the question, reply with a concise 1-sentence summary."
                ),
                str(st.get("dialect_prompt") or ""),
                str(st.get("subgraph_prompt") or ""),
            ]
            if st.get("external_evidence"):
                dynamic_blocks.append(
                    f"### DOMAIN EVIDENCE & FORMULA NOTES:\n{st['external_evidence']}"
                )
            if st.get("tenant_instructions_prompt"):
                dynamic_blocks.append(str(st["tenant_instructions_prompt"]))
            if st.get("shared_learnings_prompt"):
                dynamic_blocks.append(str(st["shared_learnings_prompt"]))
            if st.get("verified_canonical_ast"):
                dynamic_blocks.append(
                    f"Prior turn verified SQL AST (for follow-up continuity): `{st['verified_canonical_ast']}`"
                )
            if st.get("critic_repair_feedback"):
                dynamic_blocks.append(
                    f"### URGENT REPAIR REQUIRED:\n{st['critic_repair_feedback']}"
                )
            llm_request.config.system_instruction = "\n\n".join(b for b in dynamic_blocks if b)
            return None

        async def ast_grain_and_cost_guardrail(
            tool: BaseTool, args: dict[str, Any], tool_context: Context
        ) -> dict[str, Any] | None:
            if tool.name not in ("execute_verified_sql", "explore_data"):
                return None
            is_final = tool.name == "execute_verified_sql"
            sql = str(args.get("sql") or "").strip()
            principal = get_current_principal()
            dialect = str(tool_context.state.get("target_dialect") or "databricks")

            # 1. Deterministic <1ms AST, RBAC, Mandatory-Filter & 1:N Fan-Out Linter
            lint_issues = engine.linter.lint(sql, principal=principal, dialect=dialect)
            errors = [i for i in lint_issues if i.severity == "error"]
            if errors:
                err_desc = "; ".join(
                    f"[{e.code}] {e.message} Fix: {e.repair_hint}" for e in errors
                )
                blocked_payload = {
                    "status": "BLOCKED_BY_AST_GUARDRAIL",
                    "sql": sql,
                    "errors": [e.model_dump() for e in errors],
                }
                if is_final:
                    failed = list(tool_context.state.get("failed_sql_attempts") or [])
                    failed.append((sql, err_desc))
                    tool_context.state["failed_sql_attempts"] = failed
                    tool_context.state["last_tool_execution"] = blocked_payload
                return blocked_payload
            if not is_final:
                return None

            # 2. Provider Cost & Partition Pruning Dry-Run Gate, on the text execution runs:
            # pinned by the executor's own step (never the unpinned text, even on an error).
            def blocked(status: str, err_msg: str, exc: Exception | None = None) -> dict[str, Any]:
                if exc is not None and not isinstance(exc, PermissionError):  # not a refusal: a bug shows in logs
                    # Unparsable model SQL is a routine repair (INFO); anything else may be a code bug.
                    routine = isinstance(exc, (sqlglot.errors.ParseError, sqlglot.errors.TokenError))
                    logger.log(logging.INFO if routine else logging.WARNING,
                               "guardrail blocked on %s: %s", type(exc).__name__, exc)
                failed = list(tool_context.state.get("failed_sql_attempts") or [])
                failed.append((sql, err_msg))
                tool_context.state["failed_sql_attempts"] = failed
                tool_context.state["last_tool_execution"] = {"status": status, "sql": sql, "error": err_msg}
                return tool_context.state["last_tool_execution"]

            try:
                pinned, _, resolved = engine.federated_executor.prepare(sql, dialect)
            except Exception as exc:  # e.g. a construct sqlglot cannot write for the dialect: repairable
                return blocked("BLOCKED_BY_AST_GUARDRAIL", boundary_refusal_message(exc), exc)
            prov_map = {name: a.provider_id for _, name, a in resolved}
            if len(set(prov_map.values())) == 1:
                adapter = resolved[0][2]
                # The execution-boundary re-check runs first: a dry run binds the tables the
                # engine would read, and its errors name their columns.
                try:
                    run_sql = engine.federated_executor.deny_unapproved_reads(pinned, adapter, prov_map, principal)
                except Exception as exc:
                    return blocked("BLOCKED_BY_AST_GUARDRAIL", boundary_refusal_message(exc), exc)
                diag = await adapter.dry_run_and_estimate_cost(run_sql, principal=principal)
                if not diag.valid:
                    return blocked("BLOCKED_BY_COST_GATE", f"[DRY_RUN_COST_OR_PLAN_ERROR] {diag.error_message}")

            return None

        sql_generator = LlmAgent(
            name="sql_generator",
            model=self._model,
            instruction="Synthesize verified enterprise SQL via `execute_verified_sql`, or call `abstain_unanswerable` if out-of-domain.",
            tools=[explore_data, execute_verified_sql] + ([abstain_unanswerable] if engine.allow_abstain else []),
            before_model_callback=inject_ontology_dialect_and_memory,
            before_tool_callback=ast_grain_and_cost_guardrail,
            disallow_transfer_to_parent=True,
            disallow_transfer_to_peers=True,
        )

        @node(name="semantic_execution_critic")
        async def semantic_execution_critic(ctx: Context):
            iteration = int(ctx.state.get("loop_iterations") or 0) + 1
            ctx.state["loop_iterations"] = iteration
            last_exec = ctx.state.get("last_tool_execution")

            if last_exec and last_exec.get("status") == "ABSTAINED":
                yield Event(
                    author="semantic_execution_critic",
                    actions=EventActions(route="verified"),
                )
                return

            if not last_exec or last_exec.get("status") != "OK":
                err_detail = json.dumps(
                    (last_exec or {}).get("errors")
                    or (last_exec or {}).get("error")
                    or "Invoke `execute_verified_sql(sql=...)`."
                )
                ctx.state["critic_repair_feedback"] = f"Fix guardrail errors: {err_detail}"
                route = "repair" if iteration < engine.max_loop_iterations else "verified"
                yield Event(author="semantic_execution_critic", actions=EventActions(route=route))
                return

            rows: list[dict[str, Any]] = last_exec.get("rows", [])
            sql_executed: str = last_exec.get("sql", "")
            dialect: str = str(ctx.state.get("target_dialect") or "databricks")

            # Check for 0-row or 100%-NULL aggregate value mismatches!
            is_empty_or_null = len(rows) == 0 or (
                len(rows) == 1 and rows[0] and all(v is None for v in rows[0].values())
            )
            if is_empty_or_null and iteration < engine.max_loop_iterations:
                hint = engine.probe_zero_row_value_mismatch(sql_executed, dialect, get_current_principal())
                if hint:
                    failed = list(ctx.state.get("failed_sql_attempts") or [])
                    failed.append((sql_executed, f"ZERO_ROWS: {hint}"))
                    ctx.state["failed_sql_attempts"] = failed
                    ctx.state["last_tool_execution"] = None
                    ctx.state["critic_repair_feedback"] = hint
                    yield Event(
                        author="semantic_execution_critic",
                        actions=EventActions(route="repair"),
                    )
                    return

            # Verified!
            total_attempts = max(iteration, 1 + len(ctx.state.get("failed_sql_attempts") or []))
            ctx.state["verified_execution"] = {**last_exec, "iterations_used": total_attempts}
            ctx.state["verified_canonical_ast"] = parse_statements(sql_executed, dialect)[0].sql()
            yield Event(
                author="semantic_execution_critic",
                actions=EventActions(route="verified"),
            )

        @node(name="learning_publisher")
        async def learning_publisher(ctx: Context):
            verified = ctx.state.get("verified_execution")
            if not verified:
                yield Event(author="learning_publisher")
                return

            principal = get_current_principal()
            question = str(ctx.state.get("current_question") or "")
            verified_sql = str(verified["sql"])
            dialect = str(ctx.state.get("target_dialect") or "databricks")
            failed_attempts: list[tuple[str, str]] = list(
                ctx.state.get("failed_sql_attempts") or []
            )
            subgraph_prompt = str(ctx.state.get("subgraph_prompt") or "")
            subgraph_assets: list[str] = list(ctx.state.get("subgraph_assets") or [])
            val_matches = [
                ValueAliasMatch(**vm) for vm in (ctx.state.get("value_matches_json") or [])
            ]

            # Matched before ingest so a template promoted by this very answer cannot badge it.
            match = engine.memory.find_trusted_template(
                verified_sql, dialect, principal, question, val_matches,
                current_schema_hash=engine.ontology.schema_version_hash(),
            )
            ctx.state["trusted_template_id"] = match.artifact_id if match else ""

            extracted = engine.generalizability.classify_and_extract_learnings(
                question=question,
                principal=principal,
                verified_sql=verified_sql,
                dialect=dialect,
                failed_attempts=failed_attempts,
                value_matches=val_matches,
            )
            newly_shared = await engine.memory.ingest_artifacts(extracted, app_name=engine.app_name)
            ctx.state["newly_shared_artifact_ids"] = [a.artifact_id for a in newly_shared]
            ctx.state["pending_artifact_ids"] = [
                a.artifact_id for a in extracted if a.scope == ShareScope.TENANT_CANDIDATE
                and a.artifact_id not in ctx.state["newly_shared_artifact_ids"]
            ]

            if failed_attempts:
                first_bad_sql, first_reason = failed_attempts[0]
                engine.flywheel.record_self_repair_trace(
                    question=question,
                    subgraph_prompt=subgraph_prompt,
                    rejected_sql=first_bad_sql,
                    rejection_reason=first_reason,
                    chosen_sql=verified_sql,
                    provider_id=(verified.get("provider_ids") or ["unknown"])[0],
                )
            engine.flywheel.record_retriever_trace(
                question=question,
                retrieved_assets=subgraph_assets,
                verified_sql=verified_sql,
                dialect=dialect,
            )
            yield Event(
                author="learning_publisher",
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=(
                                f"Verified {len(verified.get('rows', []))} row(s) in "
                                f"{verified.get('iterations_used', 1)} iteration(s)."
                            )
                        )
                    ],
                ),
            )

        return Workflow(
            name="enterprise_nl2sql_workflow",
            edges=[
                (
                    START,
                    tier0_and_context_grounder,
                    {
                        "tier0_hit": tier0_responder,
                        "synthesize": sql_generator,
                    },
                ),
                (
                    sql_generator,
                    semantic_execution_critic,
                    {"repair": sql_generator, "verified": learning_publisher},
                ),
            ],
        )

    async def close(self) -> None:
        """Close the Postgres pools: learned memory and the governance store."""
        try:
            await self.memory.close()
        finally:
            if self.governance is not None:
                await self.governance.close()

    # ------------------------------------------------------------------
    # Public High-Level API: `ask()` and `teach_feedback()`
    # ------------------------------------------------------------------

    async def ask(
        self,
        question: str,
        *,
        principal: AuthPrincipal | None = None,
        session_id: str | None = None,
        evidence: str | None = None,
        disable_tier0_cache: bool = False,
    ) -> NL2SQLResponse:
        t0 = time.perf_counter()
        caller = principal or AuthPrincipal(user_id="analyst")  # no principal: no table granted
        sid = session_id or f"sess_{caller.tenant_id}_{caller.user_id}"
        # Sessions live under tenant+user (as in the assistant), so a client-chosen session_id
        # can only ever resume the caller's own session.
        user_key = caller.key

        with principal_context(caller):
            existing = await self._session_service.get_session(
                app_name=self.app_name, user_id=user_key, session_id=sid
            )
            # Combine evidence into retrieval query when present so Ontology PPR sees formula columns!
            retrieval_q = f"{question} {evidence}" if evidence else question
            state_init = {
                "current_question": retrieval_q,
                "external_evidence": evidence or "",
                "tier0_hit_result": None,
                "abstained_reason": "",
                "newly_shared_artifact_ids": [],
                "pending_artifact_ids": [],
                "applied_learning_ids": [],
                "trusted_template_id": "",
                "disable_tier0_cache": disable_tier0_cache,
            }
            if existing is None:
                await self._session_service.create_session(
                    app_name=self.app_name,
                    user_id=user_key,
                    session_id=sid,
                    state=state_init,
                )
            else:
                await self._session_service.append_event(
                    existing,
                    Event(
                        author="user_state_sync",
                        actions=EventActions(state_delta=state_init),
                    ),
                )

            final_text_parts: list[str] = []
            async for event in self._runner.run_async(
                user_id=user_key,
                session_id=sid,
                new_message=types.Content(role="user", parts=[types.Part(text=question)]),
            ):
                if event.content and event.content.role == "model" and event.content.parts:
                    for p in event.content.parts:
                        if p.text:
                            final_text_parts.append(p.text)

            updated_session = await self._session_service.get_session(
                app_name=self.app_name, user_id=user_key, session_id=sid
            )
            st = updated_session.state if updated_session else {}
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if st.get("abstained_reason"):
                return NL2SQLResponse(
                    question=question,
                    sql="",
                    provider_ids=[],
                    rows=[],
                    columns=[],
                    execution_path="unanswerable_abstained",
                    iterations_used=0,
                    confidence=0.0,
                    latency_ms=elapsed_ms,
                    summary=str(st["abstained_reason"]),
                )

            if st.get("tier0_hit_result"):
                hit = st["tier0_hit_result"]
                return NL2SQLResponse(
                    question=question,
                    sql=hit["sql"],
                    provider_ids=hit["provider_ids"],
                    rows=hit["rows"],
                    columns=hit["columns"],
                    execution_path="tier0_template_cache",
                    iterations_used=0,
                    confidence=0.99,
                    latency_ms=elapsed_ms,
                    provenance_assets=hit.get("subgraph_assets", []),
                    applied_shared_learnings=[hit["template_id"]],
                    newly_shared_learnings=[],
                    trusted=bool(hit.get("trusted")),
                    trusted_source=f"verified_template:{hit['template_id']}" if hit.get("trusted") else "",
                    summary=final_text_parts[-1] if final_text_parts else "Served from Tier-0 cache.",
                )

            verified = st.get("verified_execution") or st.get("last_tool_execution") or {}
            sql_out = str(verified.get("sql") or "")
            pids = list(verified.get("provider_ids") or st.get("provider_ids") or [])
            iters = int(verified.get("iterations_used") or st.get("loop_iterations") or 1)
            rows = list(verified.get("rows") or [])
            cols = list(verified.get("columns") or [])

            if len(pids) > 1:
                exec_path = "federated_multi_db"
            elif iters > 1:
                exec_path = "tier2_self_repaired"
            else:
                exec_path = "tier1_single_pass"
            tid = str(st.get("trusted_template_id") or "")

            return NL2SQLResponse(
                question=question,
                sql=sql_out,
                provider_ids=pids,
                rows=rows,
                columns=cols,
                execution_path=exec_path,
                iterations_used=iters,
                confidence=0.96 if verified.get("status") == "OK" else 0.40,
                latency_ms=elapsed_ms,
                provenance_assets=list(st.get("subgraph_assets") or []),
                applied_shared_learnings=list(st.get("applied_learning_ids") or []),
                newly_shared_learnings=list(st.get("newly_shared_artifact_ids") or []),
                pending_learnings=list(st.get("pending_artifact_ids") or []),
                trusted=bool(tid),
                trusted_source=f"verified_template:{tid}" if tid else "",
                summary=final_text_parts[-1] if final_text_parts else "",
            )

    async def teach_feedback(
        self,
        *,
        question: str,
        principal: AuthPrincipal,
        accepted_sql: str,
        correction_note: str,
        dialect: str = "databricks",
        verified_by_execution: bool = False,
        may_replace_shared: bool = False,
    ) -> list[LearnedArtifact]:
        sql_tables: list[str] = []
        try:
            ast = sqlglot.parse_one(accepted_sql, read=dialect)
            sql_tables = [tbl.name for _, tbl in physical_tables(ast, dialect) if tbl.name]
        except Exception:
            pass
        seed_query = f"{question} {' '.join(sql_tables)}".strip()
        subgraph = self.ontology.retrieve_subgraph(
            seed_query,
            principal=principal,
            max_tables=max(self.max_subgraph_tables, len(sql_tables) + 2),
        )
        extracted = self.generalizability.classify_and_extract_learnings(
            question=question,
            principal=principal,
            verified_sql=accepted_sql,
            dialect=dialect,
            value_matches=subgraph.value_matches,
            user_correction_note=correction_note,
            verified_by_execution=verified_by_execution,
        )
        await self.memory.ingest_artifacts(
            extracted, app_name=self.app_name, may_replace_shared=may_replace_shared
        )
        return extracted

    def probe_zero_row_value_mismatch(self, sql: str, dialect: str, principal: AuthPrincipal) -> str | None:
        """Suggest a stored top value for a literal that matched nothing. Quotes only sketches of
        tables the SQL really reads and the caller may read, and none to row-filtered callers
        (sketches are profiled without row filters). Fails closed: any error gives no hint."""
        try:
            ast = sqlglot.parse_one(sql, read=dialect)
            # The assets the SQL reads, each named by its own provider's rules (`identifiers`).
            index = self.ontology.name_index(dialect)
            read = [index.lookup(tbl, dialect)[1] for _, tbl in physical_tables(ast, dialect)]
            sql_assets = {asset_key(node.asset_fqn) for node in read if node is not None}
        except Exception:
            return None
        for eq in ast.find_all(exp.EQ):
            if (
                isinstance(eq.left, exp.Column)
                and isinstance(eq.right, exp.Literal)
                and eq.right.is_string
            ):
                col_name = eq.left.name
                bad_val = str(eq.right.this)
                bad_norm = bad_val.lower()
                if not bad_norm.strip():  # '' is a substring of every value
                    continue
                for (_, sk_col_lower), sketch in self.ontology._sketches.items():
                    if sk_col_lower != col_name.lower():
                        continue
                    if asset_key(sketch.asset_fqn) not in sql_assets:
                        continue
                    if not self.ontology.visible(principal, [sketch.asset_fqn], values=True):
                        continue
                    for top_v in sketch.top_values:
                        tv_low = top_v.lower()
                        if len(tv_low.strip()) < 3:
                            continue
                        if bad_norm != tv_low and (
                            bad_norm in tv_low
                            or tv_low in bad_norm
                            or self._token_char_overlap(bad_norm, tv_low) >= 0.60
                        ):
                            return (
                                f"Query returned 0 rows for `{col_name} = '{bad_val}'`. "
                                f"Column `{sketch.asset_fqn}.{col_name}` actually stores `{top_v}`. "
                                f"RETRY_VALUE_HINT: {sketch.asset_fqn}.{col_name} = '{top_v}'"
                            )
        return None

    @staticmethod
    def _token_char_overlap(a: str, b: str) -> float:
        # Word-token overlap (character-set overlap matched unrelated values).
        sa, sb = set(re.findall(r"[a-z0-9]+", a)), set(re.findall(r"[a-z0-9]+", b))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / max(len(sa), len(sb))


def build_session_service() -> BaseSessionService:
    """ADK sessions in a database when `NL2SQL_SESSION_DB_URL` is set (e.g.
    `postgresql+asyncpg://nl2sql:nl2sql_local@localhost:5435/nl2sql_memory`), else in-memory."""
    import os

    url = os.environ.get("NL2SQL_SESSION_DB_URL")
    if not url:
        return InMemorySessionService()
    from google.adk.sessions import DatabaseSessionService

    return DatabaseSessionService(db_url=url)
