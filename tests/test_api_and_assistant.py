"""REST auth/roles and the conversational assistant agent (scripted LLM, no API calls)."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import httpx
import pytest
from fake_llm import OntologyAwareDeterministicLlm
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    ProviderRegistry,
    create_app,
)
from adk_nl2sql.agents import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.agents.assistant import NL2SQLAssistant
from adk_nl2sql.ontology.ast_linter import AccessRefusal
from adk_nl2sql.operations import NL2SQLOperations


class ScriptedLlm(BaseLlm):
    """First turn: call one tool. After the tool result: answer with text naming the result."""

    model: str = "scripted"
    tool_name: str = "list_tables"
    tool_args: dict = {}

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        last = llm_request.contents[-1]
        responses = [p.function_response for p in last.parts or [] if p.function_response]
        if responses:
            text = f"done: {responses[0].response}"
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))
            return
        call = types.FunctionCall(name=self.tool_name, args=self.tool_args)
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=call)]))


ANALYST = AuthPrincipal(user_id="ana", tenant_id="acme", roles=("analyst",), allowed_catalogs=("*",))
STEWARD = AuthPrincipal(user_id="sam", tenant_id="acme", roles=("analyst", "data_steward"), allowed_catalogs=("*",))


async def _engine() -> EnterpriseNL2SQLAgentEngine:
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl(
        """
        CREATE TABLE regions (region_id INT PRIMARY KEY, region_name VARCHAR);
        INSERT INTO regions VALUES (1,'North'),(2,'South'),(3,'East'),(4,'West');
        CREATE TABLE sales (sale_id INT PRIMARY KEY, region_id INT REFERENCES regions(region_id),
                            amount DOUBLE);
        INSERT INTO sales VALUES (1,1,10),(2,1,20),(3,2,5),(4,3,7),(5,4,1);
        """
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    return EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm())


async def _client(engine, assistant=None) -> httpx.AsyncClient:
    app = create_app(engine, api_keys={"ana-key": ANALYST, "sam-key": STEWARD}, assistant=assistant)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


@pytest.mark.asyncio
async def test_auth_and_roles_enforced() -> None:
    engine = await _engine()
    async with await _client(engine) as c:
        assert (await c.get("/v1/tables")).status_code == 401
        assert (await c.get("/v1/tables", headers={"Authorization": "Bearer nope"})).status_code == 401

        ana = {"Authorization": "Bearer ana-key"}
        tables = (await c.get("/v1/tables", headers=ana)).json()
        assert {t["table"].split(".")[-1] for t in tables} == {"regions", "sales"}

        # Analysts can't change shared state, whatever they put in the body.
        body = {"left": "sales.region_id", "right": "regions.region_id", "status": "deprecated"}
        assert (await c.post("/v1/joins/status", json=body, headers=ana)).status_code == 403
        assert (await c.get("/v1/ontology/osi", headers=ana)).status_code == 403
        assert (await c.get("/v1/ontology/osi", headers={"Authorization": "Bearer sam-key"})).status_code == 200

        sam = {"Authorization": "Bearer sam-key"}
        r = await c.post("/v1/joins/status", json=body, headers=sam)
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "deprecated"


@pytest.mark.asyncio
async def test_synonym_must_exist_and_teach_must_execute() -> None:
    engine = await _engine()
    sam = {"Authorization": "Bearer sam-key"}
    async with await _client(engine) as c:
        bad = {"alias": "up north", "table": "regions", "column": "region_name", "value": "Nowhere"}
        assert (await c.post("/v1/synonyms", json=bad, headers=sam)).status_code == 400
        good = {**bad, "value": "North"}
        assert (await c.post("/v1/synonyms", json=good, headers=sam)).status_code == 200

        broken = {"question": "total sales", "sql": "SELECT SUM(no_such_col) FROM sales"}
        assert (await c.post("/v1/teach", json=broken, headers=sam)).status_code == 400
        unsafe = {"question": "x", "sql": "DROP TABLE sales"}
        assert (await c.post("/v1/teach", json=unsafe, headers=sam)).status_code == 400


@pytest.mark.asyncio
async def test_assistant_agent_calls_tools_as_the_caller() -> None:
    engine = await _engine()
    ops = NL2SQLOperations(engine)

    lister = NL2SQLAssistant(ops, model=ScriptedLlm(tool_name="list_tables"))
    out = await lister.chat(ANALYST, "what tables are there?")
    assert out["tool_calls"] == [{"tool": "list_tables", "args": {}}]
    assert "regions" in out["reply"] and "sales" in out["reply"]

    # The agent cannot escalate: a steward-only tool called for an analyst returns an error.
    args = {"left": "sales.region_id", "right": "regions.region_id", "status": "deprecated"}
    changer = NL2SQLAssistant(ops, model=ScriptedLlm(tool_name="set_join_status", tool_args=args))
    out = await changer.chat(ANALYST, "deprecate that join")
    assert "data_steward" in out["reply"]
    assert all(e.cert_status.value != "deprecated" for e in engine.ontology.join_edges)

    # Same flow through REST, as the steward.
    async with await _client(engine, assistant=changer) as c:
        r = await c.post("/v1/agent/chat", json={"message": "deprecate it"},
                         headers={"Authorization": "Bearer sam-key"})
        assert r.status_code == 200, r.text
        assert r.json()["tool_calls"][0]["tool"] == "set_join_status"
        assert any(e.cert_status.value == "deprecated" for e in engine.ontology.join_edges)


SESSION_DB = "postgresql+asyncpg://nl2sql:nl2sql_local@localhost:5435/nl2sql_memory"


def _pg_up() -> bool:
    import socket

    try:
        socket.create_connection(("localhost", 5435), timeout=1).close()
        return True
    except OSError:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _pg_up(), reason="docker postgres on :5435 not running")
@pytest.mark.asyncio
async def test_assistant_sessions_persist_in_postgres() -> None:
    import uuid

    from google.adk.sessions import DatabaseSessionService

    engine = await _engine()
    ops = NL2SQLOperations(engine)
    sid = f"s-{uuid.uuid4().hex[:8]}"

    first = NL2SQLAssistant(ops, model=ScriptedLlm(), session_service=DatabaseSessionService(db_url=SESSION_DB))
    await first.chat(ANALYST, "what tables are there?", session_id=sid)

    # A brand-new service instance (as after a restart) finds the same conversation.
    restarted = DatabaseSessionService(db_url=SESSION_DB)
    sess = await restarted.get_session(app_name="nl2sql_assistant", user_id=ANALYST.key, session_id=sid)
    assert sess is not None
    assert any(e.get_function_calls() for e in sess.events)
    # Another user can't load it under their own id.
    assert await restarted.get_session(app_name="nl2sql_assistant", user_id='["acme", "eve"]', session_id=sid) is None
    # A non-ASCII id fits ADK's varchar(128) user_id (the key is not \u-escaped).
    hindi = ANALYST.model_copy(update={"user_id": "राजेश.कुमार.शर्मा@उदाहरण.भारत", "tenant_id": "जन-आदेश"})
    await first.chat(hindi, "what tables are there?", session_id=sid)
    assert await restarted.get_session(app_name="nl2sql_assistant", user_id=hindi.key, session_id=sid)


@pytest.mark.asyncio
async def test_row_filtered_callers_get_no_profiled_samples() -> None:
    ops = NL2SQLOperations(await _engine())
    open_view = ops.describe_table(ANALYST, "regions")
    assert any(c["sample_values"] for c in open_view["columns"])
    north_only = ANALYST.model_copy(update={"row_filter_attributes": {"region_name": "North"}})
    filtered = ops.describe_table(north_only, "regions")
    assert all(c["sample_values"] == [] for c in filtered["columns"])


async def test_analyst_teaching_is_quarantined_until_corroborated() -> None:
    engine = await _engine()
    async with await _client(engine) as c:
        body = {"question": "How many sales rows", "sql": "SELECT COUNT(*) FROM sales", "note": "count every row"}
        r = await c.post("/v1/teach", json=body, headers={"Authorization": "Bearer ana-key"})
        assert r.status_code == 200, r.text
    from adk_nl2sql import ShareScope

    taught = [a for a in engine.memory.all_artifacts() if a.author_user_id == ANALYST.user_id]
    assert taught and all(a.scope != ShareScope.TENANT_SHARED for a in taught)


# X1: the assistant's ask_data returns the learning ids give_answer_feedback takes, and trust.
async def test_assistant_ask_data_returns_learnings_and_trust() -> None:
    from test_steward_surfaces import ANALYST as STEWARD_TEST_ANALYST
    from test_steward_surfaces import _ops

    from adk_nl2sql.agents import assistant
    from adk_nl2sql.security import principal_context

    tools = {f.__name__: f for f in assistant.build_assistant_tools(await _ops())}
    with principal_context(STEWARD_TEST_ANALYST):
        await tools["teach_sql"]("How many orders are there?", "SELECT COUNT(*) AS n FROM orders")
        out = await tools["ask_data"]("How many orders are there?")
        assert {"applied_shared_learnings", "pending_learnings", "trusted", "trusted_source"} <= out["result"].keys()
        (lid,) = out["result"]["applied_shared_learnings"] + out["result"]["pending_learnings"]
        fb = await tools["give_answer_feedback"](lid, False)
    assert fb == {"result": {"learning_id": lid, "recorded": "wrong"}}, fb


# R3: a boundary refusal at an operations catch site is logged with user, provider and code.
async def test_operations_log_boundary_refusals(monkeypatch, caplog) -> None:
    from test_steward_surfaces import ANALYST as STEWARD_TEST_ANALYST
    from test_steward_surfaces import _ops

    from adk_nl2sql.operations import OperationError

    ops = await _ops()

    async def refuse(*a, **k):
        raise AccessRefusal("NOT_ENGINE_TEXT: not engine text (a caller bug).")
    monkeypatch.setattr(ops.engine.federated_executor, "execute_federated_sql", refuse)
    with caplog.at_level("INFO", logger="adk_nl2sql.operations"), pytest.raises(OperationError):
        await ops._run_checked_sql(STEWARD_TEST_ANALYST, "SELECT COUNT(*) AS n FROM orders")
    assert "refused for a on federated: NOT_ENGINE_TEXT" in caplog.text
