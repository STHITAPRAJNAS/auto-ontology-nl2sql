"""Unit tests for native Ollama ADK LLM (`OllamaAdkLlm`) and Ollama pgvector embeddings."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from adk_nl2sql.agents.model_router import resolve_adk_model
from adk_nl2sql.agents.ollama_llm import OllamaAdkLlm
from adk_nl2sql.learning.memory_service import (
    OllamaNeuralEmbeddingAdapter,
    default_embedding_adapter,
)


def _sql_tool_request(*, system_instruction: str = "You are an SQL agent.") -> LlmRequest:
    fdecl = types.FunctionDeclaration(
        name="execute_verified_sql",
        description="Execute verified SQL",
        parameters_json_schema={
            "type": "OBJECT",
            "properties": {"sql": {"type": "STRING"}},
            "required": ["sql"],
        },
    )
    return LlmRequest(
        model="ollama/qwen3:8b",
        contents=[
            types.Content(role="user", parts=[types.Part(text="Count orders")]),
        ],
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=[fdecl])],
            temperature=0.0,
        ),
    )


def test_model_router_resolves_ollama_models_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = resolve_adk_model("ollama/qwen2.5-coder:7b")
    assert isinstance(llm, OllamaAdkLlm)
    assert llm.model == "ollama/qwen2.5-coder:7b"

    monkeypatch.setenv("ADK_NL2SQL_MODEL", "ollama:qwen3:8b")
    llm_env = resolve_adk_model("auto")
    assert isinstance(llm_env, OllamaAdkLlm)
    assert llm_env.model == "ollama/qwen3:8b"


async def test_ollama_llm_parses_native_tool_calls_and_adaptive_qwen3_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": "Repairing fan-out via CTE" if body.get("think") else "",
                    "tool_calls": [
                        {
                            "id": "call_99",
                            "function": {
                                "name": "execute_verified_sql",
                                "arguments": {"sql": "SELECT COUNT(*) FROM orders"},
                            },
                        }
                    ],
                },
                "prompt_eval_count": 100,
                "eval_count": 20,
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    llm = OllamaAdkLlm(model="ollama/qwen3:8b", think_mode="auto")

    # Pass 1: no repair banner -> think=False
    res1 = [r async for r in llm.generate_content_async(_sql_tool_request())][0]
    assert captured[0]["think"] is False
    assert captured[0]["tools"][0]["function"]["parameters"]["type"] == "object"
    fcalls1 = [p.function_call for p in res1.content.parts if p.function_call]
    assert len(fcalls1) == 1
    assert fcalls1[0].name == "execute_verified_sql"
    assert fcalls1[0].args == {"sql": "SELECT COUNT(*) FROM orders"}

    # Pass 2: Critic repair banner -> think=True
    req2 = _sql_tool_request(system_instruction="### URGENT REPAIR REQUIRED:\nFix JOIN_FANOUT_TRAP")
    res2 = [r async for r in llm.generate_content_async(req2)][0]
    assert captured[1]["think"] is True
    assert any(getattr(p, "thought", False) for p in res2.content.parts)


async def test_ollama_llm_parses_inline_json_tool_calls_and_formats_tool_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {
                    "role": "assistant",
                    "content": '{"name": "execute_verified_sql", "arguments": {"sql": "SELECT 1"}}',
                },
                "prompt_eval_count": 50,
                "eval_count": 12,
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    llm = OllamaAdkLlm(model="ollama/qwen2.5-coder:7b")
    req = _sql_tool_request()
    req.contents.append(
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="c1", name="explore_data", args={"sql": "SELECT * FROM orders LIMIT 1"}
                    )
                )
            ],
        )
    )
    req.contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name="explore_data", response={"status": "OK", "rows": [{"id": 1}]}
                )
            ],
        )
    )
    res = [r async for r in llm.generate_content_async(req)][0]
    assert "think" not in captured[0]  # non-qwen3 model must not send `think`
    roles = [m["role"] for m in captured[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    fcalls = [p.function_call for p in res.content.parts if p.function_call]
    assert len(fcalls) == 1 and fcalls[0].args == {"sql": "SELECT 1"}


async def test_ollama_llm_wraps_fenced_sql_from_coder_models_into_execute_verified_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": "Here is the query:\n```sql\nSELECT COUNT(*) FROM orders;\n```",
                },
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    llm = OllamaAdkLlm(model="ollama/qwen2.5-coder:7b")
    res = [r async for r in llm.generate_content_async(_sql_tool_request())][0]
    fcalls = [p.function_call for p in res.content.parts if p.function_call]
    assert len(fcalls) == 1
    assert fcalls[0].name == "execute_verified_sql"
    assert fcalls[0].args == {"sql": "SELECT COUNT(*) FROM orders"}


async def test_ollama_llm_parses_tool_json_followed_by_trailing_simulated_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": (
                        '{"name": "execute_verified_sql", "arguments": {"sql": "SELECT 42"}}\n\n'
                        '<tool_response>\n{"status": "OK"}\n</tool_response>'
                    ),
                },
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    llm = OllamaAdkLlm(model="ollama/qwen2.5-coder:7b")
    res = [r async for r in llm.generate_content_async(_sql_tool_request())][0]
    fcalls = [p.function_call for p in res.content.parts if p.function_call]
    assert len(fcalls) == 1
    assert fcalls[0].name == "execute_verified_sql"
    assert fcalls[0].args == {"sql": "SELECT 42"}


async def test_ollama_embedding_adapter_normalizes_and_pads_preserving_cosine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        vec = [3.0, 4.0] if "q1" in body["input"] else [4.0, 3.0]
        return httpx.Response(200, json={"embeddings": [vec]})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_async_client(transport=transport, timeout=kw.get("timeout", 30.0)),
    )

    emb = default_embedding_adapter(dim=8, provider="ollama")
    assert isinstance(emb, OllamaNeuralEmbeddingAdapter)
    v1 = await emb.embed("q1")
    v2 = await emb.embed("q2")
    assert len(v1) == 8 and len(v2) == 8
    assert abs(math.sqrt(sum(x * x for x in v1)) - 1.0) < 1e-6
    # Cosine([3,4], [4,3]) == (12+12)/25 == 0.96
    assert abs(sum(a * b for a, b in zip(v1, v2, strict=True)) - 0.96) < 1e-6
