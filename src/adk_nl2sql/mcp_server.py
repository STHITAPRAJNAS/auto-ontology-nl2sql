"""MCP server: the same NL2SQL operations as the REST API, as tools for any MCP client
(Claude, Cursor, other agents). Runs over stdio as one fixed local identity, like `chat`;
use the REST API (per-key identities) when several people share one server."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .models import AuthPrincipal
from .operations import NL2SQLOperations, OperationError


def build_mcp_server(ops: NL2SQLOperations, principal: AuthPrincipal) -> MCPServer:
    server = MCPServer(
        name="adk-nl2sql",
        instructions=(
            "Answer questions about the user's warehouse data. Call `ask_data` with the question "
            "in plain English; check `glossary` for the company's terms and governed metrics. "
            "An answer with trusted=true came from SQL a data steward approved or several users "
            "confirmed."
        ),
    )

    def tool(fn):
        """`server.tool()`, with an OperationError's caller-safe text (a refusal such as the
        steward role check, a not-found) as the tool error, as REST shows it; any other error
        stays generic (MCP's own rule)."""
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def run(*args, **kwargs):
                try:
                    return await fn(*args, **kwargs)
                except OperationError as exc:
                    raise ToolError(str(exc)) from exc
        else:
            @functools.wraps(fn)
            def run(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except OperationError as exc:
                    raise ToolError(str(exc)) from exc
        return server.tool()(run)

    @tool
    async def ask_data(question: str, evidence: str = "") -> dict[str, Any]:
        """Answer a plain-English question with SQL run on the warehouse; returns SQL and rows."""
        resp = await ops.ask(principal, question, evidence=evidence or None)
        return resp.model_dump(mode="json")

    @tool
    def list_tables() -> list[dict[str, Any]]:
        """Tables you may query, with descriptions."""
        return ops.list_tables(principal)

    @tool
    def describe_table(table: str) -> dict[str, Any]:
        """Columns, keys and sample values of one table."""
        return ops.describe_table(principal, table)

    @tool
    def list_joins(status: str = "") -> list[dict[str, Any]]:
        """Known joins between tables; filter by status (draft, verified, certified, deprecated)."""
        return ops.list_joins(principal, status or None)

    @tool
    def glossary() -> dict[str, Any]:
        """Business terms and governed metric definitions."""
        return ops.list_glossary(principal)

    @tool
    async def teach(question: str, sql: str, note: str = "") -> dict[str, Any]:
        """Save SQL known to answer a question correctly so future answers reuse it."""
        return await ops.teach(principal, question, sql, note)

    @tool
    async def answer_feedback(learning_id: str, correct: bool) -> dict[str, Any]:
        """Confirm or reject an answer built from a learned template (ids in the answer)."""
        return await ops.answer_feedback(principal, learning_id, correct)

    @tool
    async def run_benchmarks() -> dict[str, Any]:
        """Score the tenant's benchmark questions (execution accuracy)."""
        return await ops.run_benchmarks(principal)

    @tool
    def list_learnings(limit: int = 50) -> list[dict[str, Any]]:
        """Learned SQL templates and rules you can see."""
        return ops.list_learnings(principal, limit)

    @tool
    async def delete_learning(learning_id: str) -> dict[str, Any]:
        """Delete a learned template or rule (its author or an admin only)."""
        return await ops.delete_learning(principal, learning_id)

    # ---- stewardship: the same operations as the REST routes; each checks the data_steward role.
    @tool
    def set_join_status(left: str, right: str, status: str) -> dict[str, Any]:
        """Approve or reject a join (`table.column` each side): certified, verified, draft, deprecated."""
        return ops.set_join_status(principal, left, right, status)

    @tool
    async def add_value_synonym(alias: str, table: str, column: str, value: str) -> dict[str, Any]:
        """Teach that users say `alias` for the stored `value` of table.column (it must exist)."""
        return await ops.add_value_synonym(principal, alias, table, column, value)

    @tool
    async def refresh_ontology() -> dict[str, Any]:
        """Re-read the data catalogs and re-infer joins."""
        return await ops.refresh_ontology(principal)

    @tool
    async def upsert_term(term_id: str, name: str, description: str = "", synonyms: list[str] | None = None,
                          tables: list[str] | None = None, columns: list[str] | None = None,
                          status: str = "verified") -> dict[str, Any]:
        """Define a business term; tables and `table.column` refs must exist."""
        return await ops.upsert_term(principal, term_id, name, description, synonyms or (),
                                     tables or (), columns or (), status)

    @tool
    async def upsert_metric(metric_id: str, display_name: str, sql_expr: str, tables: list[str],
                            description: str = "", synonyms: list[str] | None = None,
                            required_filters: list[str] | None = None,
                            status: str = "certified") -> dict[str, Any]:
        """Define a governed metric: one SQL expression the agent must reuse for this measure."""
        return await ops.upsert_metric(principal, metric_id, display_name, sql_expr, tables, description,
                                       synonyms or (), required_filters or (), status)

    @tool
    async def certify_term(term_id: str, status: str) -> dict[str, Any]:
        """Set a term's or metric's status; `deprecated` hides it."""
        return await ops.certify_term(principal, term_id, status)

    @tool
    async def import_semantic_layer(format: str, content: str, status: str = "verified") -> dict[str, Any]:
        """Import a wren_mdl, metricflow, cortex_yaml, genie_space or lookml file's content."""
        return await ops.import_semantic_layer(principal, format, content, status)

    @tool
    def get_instructions() -> list[str]:
        """The tenant's standing instructions (added to every prompt)."""
        return ops.get_instructions(principal)

    @tool
    async def set_instructions(instructions: list[str]) -> list[str]:
        """Replace the tenant's standing instructions."""
        return await ops.set_instructions(principal, instructions)

    @tool
    def list_benchmarks() -> list[dict[str, Any]]:
        """The tenant's benchmark questions you can see."""
        return ops.list_benchmarks(principal)

    @tool
    async def add_benchmark(question: str, expected_sql: str) -> dict[str, Any]:
        """Add a question with its known-good SQL (checked and run first)."""
        return await ops.add_benchmark(principal, question, expected_sql)

    @tool
    async def delete_benchmark(benchmark_id: str) -> dict[str, Any]:
        """Remove a benchmark question."""
        return await ops.delete_benchmark(principal, benchmark_id)

    @tool
    async def list_benchmark_candidates() -> list[dict[str, Any]]:
        """Draft benchmarks from certified BI query history."""
        return await ops.list_benchmark_candidates(principal)

    @tool
    async def approve_benchmark_candidate(candidate_id: str, question: str) -> dict[str, Any]:
        """Turn a candidate into a benchmark, with the question it answers."""
        return await ops.approve_benchmark_candidate(principal, candidate_id, question)

    return server
