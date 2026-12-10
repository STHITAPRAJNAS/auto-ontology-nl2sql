"""A lookup made with explore_data must never be taken as the answer."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, DuckDBAdapter, ProviderRegistry
from adk_nl2sql.agents import EnterpriseNL2SQLAgentEngine


class LookThenAnswer(BaseLlm):
    """Turn 1: explore distinct values. Turn 2: final query. Then a short summary."""

    model: str = "look-then-answer"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        done = [p.function_response.name for c in llm_request.contents for p in c.parts or [] if p.function_response]
        if "execute_verified_sql" in done:
            part = types.Part(text="Total is 30.")
        elif "explore_data" in done:
            part = types.Part(function_call=types.FunctionCall(
                name="execute_verified_sql",
                args={"sql": "SELECT SUM(amount) AS total FROM sales WHERE region = 'North'"}))
        else:
            part = types.Part(function_call=types.FunctionCall(
                name="explore_data", args={"sql": "SELECT DISTINCT region FROM sales"}))
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


@pytest.mark.asyncio
async def test_exploration_result_is_not_the_answer() -> None:
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl(
        "CREATE TABLE sales (sale_id INT PRIMARY KEY, region VARCHAR, amount DOUBLE);"
        "INSERT INTO sales VALUES (1,'North',10),(2,'North',20),(3,'South',5);"
    )
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    engine = EnterpriseNL2SQLAgentEngine(
        registry=reg, ontology=await AutoOntologyInducer(reg).induce(), model=LookThenAnswer()
    )
    resp = await engine.ask("Total sales in the north?", disable_tier0_cache=True,
                            principal=AuthPrincipal(user_id="a", allowed_catalogs=("*",)))
    assert "SUM(amount)" in resp.sql
    assert resp.rows == [{"total": 30.0}]


def test_rows_with_decimal_and_time_are_json_safe() -> None:
    import datetime
    import decimal
    import json

    import pyarrow as pa

    from adk_nl2sql.agents.runtime import json_safe_rows

    tbl = pa.table({"d": pa.array([decimal.Decimal("1.25")]), "t": [datetime.time(10, 30)],
                    "day": [datetime.date(2024, 1, 2)]})
    rows = json_safe_rows(tbl)
    assert json.loads(json.dumps(rows)) == [{"d": 1.25, "t": "10:30:00", "day": "2024-01-02"}]


def test_catalog_queries_are_never_final_answers() -> None:
    from adk_nl2sql.agents.runtime import _CATALOG_QUERY

    assert _CATALOG_QUERY.search("SELECT table_name FROM information_schema.tables")
    assert _CATALOG_QUERY.search("select name from sqlite_master")
    assert not _CATALOG_QUERY.search("SELECT schema_name, COUNT(*) FROM sales GROUP BY 1")


# Review 23 M-R2 / S-N3: user-facing principals grant nothing by default; internal jobs say so.
@pytest.mark.asyncio
async def test_principals_grant_nothing_unless_they_say_so(tmp_path) -> None:
    import json

    from adk_nl2sql.models import SYSTEM_PRINCIPAL
    from adk_nl2sql.security import get_current_principal
    from adk_nl2sql.server import load_api_keys

    assert not AuthPrincipal(user_id="u").can_access_asset("sales", dialect=None)
    assert not get_current_principal().can_access_asset("sales", dialect=None)
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"k1": {"user_id": "a"}, "k2": {"user_id": "b", "allowed_catalogs": ["sales"]}}))
    loaded = load_api_keys(str(keys))
    assert not loaded["k1"].can_access_asset("sales", dialect=None) and loaded["k2"].can_access_asset("sales", dialect=None)
    assert SYSTEM_PRINCIPAL.can_access_asset("anything", dialect=None)

    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl("CREATE TABLE sales (sale_id INT PRIMARY KEY, region VARCHAR, amount DOUBLE);"
                     "INSERT INTO sales VALUES (1,'North',10);")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    engine = EnterpriseNL2SQLAgentEngine(
        registry=reg, ontology=await AutoOntologyInducer(reg).induce(), model=LookThenAnswer())
    resp = await engine.ask("Total sales in the north?", disable_tier0_cache=True)  # no principal
    assert resp.rows == []
