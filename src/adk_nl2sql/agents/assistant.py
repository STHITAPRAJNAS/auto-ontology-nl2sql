"""Conversational ADK agent over the NL2SQL platform.

The root `nl2sql_assistant` LlmAgent answers data questions (by calling the NL2SQL workflow as a
tool) and lets data stewards manage the platform in plain language: inspect tables and joins,
approve or reject inferred joins, add value synonyms, teach verified SQL, refresh the ontology.
Every tool is a thin wrapper over `NL2SQLOperations`, the same code the FastAPI routes call, and
runs as the authenticated caller (role checks happen in the operations, not in the prompt).
"""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.genai import types

from ..models import AuthPrincipal
from ..operations import NL2SQLOperations, OperationError
from ..security import get_current_principal, principal_context
from .runtime import build_session_service

MAX_ROWS_TO_MODEL = 50

INSTRUCTION = """You are the data assistant for an enterprise NL2SQL platform.

- For any question about the data itself (counts, totals, lists, trends), call `ask_data`. Never
  write or guess numbers yourself; report what the tool returned, and show the SQL it ran when
  the user asks how you got the answer.
- To explore the schema, use `list_tables`, `describe_table` and `list_joins`.
- When the user says an answer was wrong and it came from a learned template, call
  `give_answer_feedback` with that template id and `correct=false`.
- Management actions (`set_join_status`, `add_value_synonym`, `teach_sql`, `refresh_ontology`,
  `delete_learning`)
  change shared state for everyone in the tenant. Only call them when the user explicitly asks
  for that change, and state exactly what you changed afterwards. If a tool returns an `error`
  (for example a missing role), tell the user plainly; do not retry around it.
- If `ask_data` returns no SQL or abstains, say the data does not cover the question.
"""


def _run(fn, *args, **kwargs) -> dict[str, Any]:
    try:
        return {"result": fn(*args, **kwargs)}
    except OperationError as exc:
        return {"error": str(exc)}


async def _arun(coro) -> dict[str, Any]:
    try:
        return {"result": await coro}
    except OperationError as exc:
        return {"error": str(exc)}


def build_assistant_tools(ops: NL2SQLOperations) -> list:
    async def ask_data(question: str, evidence: str = "") -> dict[str, Any]:
        """Answer a question about the data by generating, checking and running SQL.

        Args:
          question: the user's question in plain language.
          evidence: optional business definitions or formulas that clarify the question.
        """
        out = await _arun(ops.ask(get_current_principal(), question, evidence=evidence or None))
        if "result" in out:
            r = out["result"]
            out["result"] = {
                "sql": r.sql, "columns": r.columns, "row_count": len(r.rows),
                "rows": r.rows[:MAX_ROWS_TO_MODEL], "execution_path": r.execution_path,
                "confidence": r.confidence, "summary": r.summary,
            }
        return out

    def list_tables() -> dict[str, Any]:
        """List the tables the current user can query."""
        return _run(ops.list_tables, get_current_principal())

    def describe_table(table: str) -> dict[str, Any]:
        """Show a table's columns, sample values, mandatory filters and known joins.

        Args:
          table: table name, short or fully qualified.
        """
        return _run(ops.describe_table, get_current_principal(), table)

    def list_joins(status: str = "") -> dict[str, Any]:
        """List known join relationships, optionally only those with a given status
        (draft, verified, certified, deprecated). Draft joins were inferred and await review."""
        return _run(ops.list_joins, get_current_principal(), status or None)

    def set_join_status(left: str, right: str, status: str) -> dict[str, Any]:
        """Approve or reject a join (data stewards only).

        Args:
          left: one side as table.column.
          right: the other side as table.column.
          status: certified, verified, draft or deprecated (deprecated disables the join).
        """
        return _run(ops.set_join_status, get_current_principal(), left, right, status)

    async def add_value_synonym(alias: str, table: str, column: str, value: str) -> dict[str, Any]:
        """Teach that users say `alias` for the stored `value` of table.column (stewards only).
        The value must exist in the column."""
        return await _arun(ops.add_value_synonym(get_current_principal(), alias, table, column, value))

    async def teach_sql(question: str, sql: str, note: str = "") -> dict[str, Any]:
        """Store a user-approved SQL answer for a question so similar questions reuse it.
        The SQL is checked and executed first; failing SQL is rejected."""
        return await _arun(ops.teach(get_current_principal(), question, sql, note))

    async def refresh_ontology() -> dict[str, Any]:
        """Re-read the data catalogs and re-infer joins (stewards only)."""
        return await _arun(ops.refresh_ontology(get_current_principal()))

    def list_learnings(limit: int = 20) -> dict[str, Any]:
        """List learned SQL templates and rules visible to the current user."""
        return _run(ops.list_learnings, get_current_principal(), limit)

    async def give_answer_feedback(learning_id: str, correct: bool) -> dict[str, Any]:
        """Record that an answer served from a learned template was right or wrong.

        Args:
          learning_id: the id in the answer's applied learnings.
          correct: false if the user says the answer was wrong.
        """
        return await _arun(ops.answer_feedback(get_current_principal(), learning_id, correct))

    async def delete_learning(learning_id: str) -> dict[str, Any]:
        """Delete a learned template or rule (its author or an admin only)."""
        return await _arun(ops.delete_learning(get_current_principal(), learning_id))

    return [ask_data, list_tables, describe_table, list_joins, set_join_status,
            add_value_synonym, teach_sql, refresh_ontology, list_learnings,
            give_answer_feedback, delete_learning]


def build_root_agent(ops: NL2SQLOperations, model: str | BaseLlm | None = None) -> LlmAgent:
    return LlmAgent(
        name="nl2sql_assistant",
        model=model or ops.engine._model,
        instruction=INSTRUCTION,
        tools=build_assistant_tools(ops),
    )


class NL2SQLAssistant:
    """Runs the root agent for one authenticated caller per turn."""

    app_name = "nl2sql_assistant"

    def __init__(
        self, ops: NL2SQLOperations, *, model: str | BaseLlm | None = None,
        session_service: BaseSessionService | None = None,
    ) -> None:
        self.ops = ops
        self.agent = build_root_agent(ops, model)
        self.session_service = session_service or build_session_service()
        self.runner = Runner(
            app_name=self.app_name, agent=self.agent, session_service=self.session_service,
            memory_service=ops.engine.memory, auto_create_session=True,
        )

    async def chat(
        self, principal: AuthPrincipal, message: str, session_id: str | None = None
    ) -> dict[str, Any]:
        # Sessions are namespaced by tenant+user so one caller can never resume another's.
        sid = session_id or "default"
        user_key = f"{principal.tenant_id}:{principal.user_id}"
        replies: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        with principal_context(principal):
            async for event in self.runner.run_async(
                user_id=user_key, session_id=sid,
                new_message=types.Content(role="user", parts=[types.Part(text=message)]),
            ):
                for call in event.get_function_calls():
                    tool_calls.append({"tool": call.name, "args": dict(call.args or {})})
                if event.is_final_response() and event.content and event.content.parts:
                    replies.extend(p.text for p in event.content.parts if p.text)
        return {"session_id": sid, "reply": "\n".join(replies), "tool_calls": tool_calls}
