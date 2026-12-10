"""Databricks Statement Execution REST path, against a fake workspace: slow statements are polled,
multi-chunk results are read in full, and every configured catalog is harvested."""

from __future__ import annotations

import json

import httpx

from adk_nl2sql.adapters import databricks_adapter
from adk_nl2sql.adapters.databricks_adapter import DatabricksUnityAdapter

COLS = ["table_catalog", "table_schema", "table_name", "table_type", "table_comment",
        "column_name", "full_data_type", "is_nullable", "col_comment", "partition_index"]


def _row(cat: str, i: int, col: str) -> list:
    return [cat, "sales", f"t{i}", "MANAGED", "", col, "bigint", "YES", "", None]


async def test_harvest_polls_follows_chunks_and_reads_every_catalog(monkeypatch) -> None:
    calls: list[str] = []
    statements: dict[str, str] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        calls.append(f"{req.method} {path}")
        if req.method == "POST":
            sql = json.loads(req.content)["statement"]
            cat = "main" if "`main`" in sql else "finance"
            sid = f"s_{cat}"
            statements[sid] = cat
            return httpx.Response(200, json={"statement_id": sid, "status": {"state": "PENDING"}})
        sid = path.split("/")[5]
        cat = statements[sid]
        if path.endswith("/chunks/1"):  # second chunk: last row of t2 plus all of t3
            return httpx.Response(200, json={"data_array": [_row(cat, 2, "b"), _row(cat, 3, "a")]})
        return httpx.Response(200, json={
            "statement_id": sid,
            "status": {"state": "SUCCEEDED"},
            "manifest": {"schema": {"columns": [{"name": c} for c in COLS]}},
            "result": {
                "data_array": [_row(cat, 1, "a"), _row(cat, 2, "a")],
                "next_chunk_internal_link": f"/api/2.0/sql/statements/{sid}/result/chunks/1",
            },
        })

    real_client = httpx.AsyncClient
    monkeypatch.setattr(databricks_adapter.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(databricks_adapter.asyncio, "sleep", no_sleep)

    dbx = DatabricksUnityAdapter(workspace_url="https://ws.example", warehouse_id="wh",
                                 service_token="t", catalogs=["main", "finance"])
    tables = await dbx.harvest_catalog_metadata()

    fqns = sorted(t.asset_fqn for t in tables)
    assert fqns == [f"{c}.sales.t{i}" for c in ("finance", "main") for i in (1, 2, 3)]
    t2 = next(t for t in tables if t.asset_fqn == "main.sales.t2")
    assert [c.name for c in t2.columns] == ["a", "b"]  # row split across chunks is joined back
    assert calls.count("GET /api/2.0/sql/statements/s_main") == 1  # polled after PENDING


async def test_statement_times_out_and_cancels(monkeypatch) -> None:
    cancelled: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/cancel"):
            cancelled.append(req.url.path)
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"statement_id": "s1", "status": {"state": "RUNNING"}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(databricks_adapter.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(databricks_adapter.asyncio, "sleep", no_sleep)

    dbx = DatabricksUnityAdapter(workspace_url="https://ws.example", warehouse_id="wh",
                                 service_token="t", statement_timeout_s=0.0)
    try:
        await dbx.harvest_catalog_metadata()
    except TimeoutError:
        pass
    else:
        raise AssertionError("expected TimeoutError")
    assert cancelled == ["/api/2.0/sql/statements/s1/cancel"]
