"""Owner decision 2026-12-09: the MCP server and the assistant expose every steward operation the
REST API has, as thin wrappers over NL2SQLOperations (its role check is the only one)."""

from __future__ import annotations

import inspect
import re

import pytest
from fake_llm import OntologyAwareDeterministicLlm
from mcp.server.mcpserver.exceptions import ToolError

from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, DuckDBAdapter, ProviderRegistry
from adk_nl2sql import server as rest
from adk_nl2sql.agents import assistant
from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine
from adk_nl2sql.mcp_server import build_mcp_server
from adk_nl2sql.models import STEWARD_ROLE
from adk_nl2sql.operations import NL2SQLOperations
from adk_nl2sql.security import principal_context

ANALYST = AuthPrincipal(user_id="a", tenant_id="t", allowed_catalogs=("*",))
STEWARD = AuthPrincipal(user_id="s", tenant_id="t", roles=("analyst", STEWARD_ROLE), allowed_catalogs=("*",))
ROLE_REFUSED = f"'{STEWARD_ROLE}' role required"


def _ops_called(fn) -> set[str]:
    return set(re.findall(r"\bops\.(\w+)", inspect.getsource(fn)))


def _steward_ops() -> set[str]:
    """Operations that check the steward role, directly or through another one."""
    src = {n: inspect.getsource(f) for n, f in vars(NL2SQLOperations).items() if callable(f)}
    found = {n for n, s in src.items() if "_require_steward(" in s}
    while more := {n for n, s in src.items() if n not in found and any(f"self.{g}(" in s for g in found)}:
        found |= more
    return found


def test_every_steward_route_has_an_assistant_and_an_mcp_tool() -> None:
    steward_routes = (_ops_called(rest.create_app) & _steward_ops()) | {"delete_learning"}
    assert len(steward_routes) >= 13, steward_routes  # the check below is not vacuous
    assert steward_routes - _ops_called(assistant.build_assistant_tools) == set()
    assert steward_routes - _ops_called(build_mcp_server) == set()


async def _ops() -> NL2SQLOperations:
    duck = DuckDBAdapter(provider_id="duck")
    duck.execute_ddl(
        "CREATE TABLE customers (customer_id INT PRIMARY KEY, city VARCHAR);"
        "CREATE TABLE orders (order_id INT PRIMARY KEY, customer_id INT REFERENCES customers(customer_id),"
        " amount DOUBLE);"
        "INSERT INTO customers VALUES (1, 'New York'); INSERT INTO orders VALUES (1, 1, 9.5);")
    reg = ProviderRegistry()
    reg.register(duck, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()
    return NL2SQLOperations(EnterpriseNL2SQLAgentEngine(
        registry=reg, ontology=onto, model=OntologyAwareDeterministicLlm()))


CALLS = {  # tool -> arguments; run in this order
    "set_join_status": {"left": "orders.customer_id", "right": "customers.customer_id", "status": "verified"},
    "add_value_synonym": {"alias": "nyc", "table": "customers", "column": "city", "value": "New York"},
    "refresh_ontology": {},
    "upsert_term": {"term_id": "big_apple", "name": "Big Apple", "tables": ["customers"]},
    "upsert_metric": {"metric_id": "revenue", "display_name": "Revenue", "sql_expr": "SUM(amount)",
                      "tables": ["orders"]},
    "certify_term": {"term_id": "big_apple", "status": "certified"},
    "import_semantic_layer": {"format": "wren_mdl", "content": '{"models": []}'},
    "set_instructions": {"instructions": ["Amounts are in EUR."]},
    "add_benchmark": {"question": "How many orders?", "expected_sql": "SELECT COUNT(*) AS n FROM orders"},
    "delete_benchmark": {"benchmark_id": None},  # the one add_benchmark just added
    "list_benchmark_candidates": {},
    "approve_benchmark_candidate": {"candidate_id": "c_none", "question": "q"},  # steward: not found
}


async def _assistant_call(tools, who, name, args):
    with principal_context(who):
        out = tools[name](**args)
        return await out if inspect.isawaitable(out) else out


async def _mcp_call(srv, name, args):
    try:
        res = await srv.call_tool(name, args)
    except ToolError as exc:  # the client sees it as an is_error result with this text
        return {"error": str(exc)}
    text = str(res.structured_content or res.content)
    return {"error": text} if res.is_error else {"result": text}


@pytest.mark.parametrize("surface", ["assistant", "mcp"])
async def test_steward_tools_refuse_analysts_and_work_for_stewards(surface: str) -> None:
    ops = await _ops()
    tools = {f.__name__: f for f in assistant.build_assistant_tools(ops)}
    servers = {who.user_id: build_mcp_server(ops, who) for who in (ANALYST, STEWARD)}

    async def call(who, name, args):
        if surface == "assistant":
            return await _assistant_call(tools, who, name, args)
        return await _mcp_call(servers[who.user_id], name, args)

    added = None
    for name, args in CALLS.items():
        args = {**args, "benchmark_id": added} if name == "delete_benchmark" else args
        refused = await call(ANALYST, name, args)
        assert ROLE_REFUSED in str(refused.get("error")), (name, refused)
        out = await call(STEWARD, name, args)
        if name == "approve_benchmark_candidate":
            assert "not found" in str(out.get("error")), out
            continue
        assert "error" not in out, (name, out)
        if name == "add_benchmark":
            added = re.search(r"b_[0-9a-f]{10}", str(out["result"])).group()
    assert ops.get_instructions(STEWARD) == ["Amounts are in EUR."]
    assert ops.ontology.get_concept("big_apple") is not None and ops.ontology.get_metric("revenue") is not None


async def test_steward_tools_take_every_argument_of_their_operation() -> None:
    # Parity is per argument, not just per tool: a wrapper that drops `required_filters` or
    # `synonyms` silently loses the steward's input (review 24 S5).
    ops = await _ops()
    asst = {f.__name__: set(inspect.signature(f).parameters) for f in assistant.build_assistant_tools(ops)}
    mcp = {t.name: set(t.input_schema.get("properties", {})) for t in await build_mcp_server(ops, STEWARD).list_tools()}
    renamed = {"fmt": "format"}  # the tool's public name for the same argument
    assert _steward_ops() - set(asst) == {"_merge_instructions"}  # a renamed tool cannot drop out
    for name in _steward_ops() & set(asst):
        want = {renamed.get(p, p) for p in inspect.signature(getattr(NL2SQLOperations, name)).parameters
                if p not in ("self", "principal")}
        assert want <= asst[name], (name, want - asst[name])
        assert want <= mcp[name], (name, want - mcp[name])


@pytest.mark.parametrize("surface", ["assistant", "mcp"])
async def test_steward_metric_and_term_arguments_reach_the_ontology(surface: str) -> None:
    ops = await _ops()
    metric = {"metric_id": "rev", "display_name": "Rev", "sql_expr": "SUM(amount)", "tables": ["orders"],
              "description": "d", "synonyms": ["takings"], "required_filters": ["amount > 0"]}
    term = {"term_id": "nyc", "name": "NYC", "description": "dd", "synonyms": ["big apple"],
            "tables": ["customers"], "columns": ["customers.city"]}
    if surface == "mcp":
        srv = build_mcp_server(ops, STEWARD)
        for name, args in (("upsert_metric", metric), ("upsert_term", term)):
            assert not (await srv.call_tool(name, args)).is_error
    else:
        tools = {f.__name__: f for f in assistant.build_assistant_tools(ops)}
        with principal_context(STEWARD):
            for name, args in (("upsert_metric", metric), ("upsert_term", term)):
                out = tools[name](**args)
                assert "error" not in (await out if inspect.isawaitable(out) else out)
    m, c = ops.ontology.get_metric("rev"), ops.ontology.get_concept("nyc")
    assert m.required_filters == ["amount > 0"] and m.synonyms == ["takings"] and m.description == "d"
    assert c.synonyms == ["big apple"] and c.mapped_columns and c.mapped_assets and c.description == "dd"


async def test_every_steward_argument_value_reaches_the_operation(monkeypatch) -> None:
    # Parity by value, not only by name: a wrapper that passes a constant (`status="verified"`)
    # instead of the caller's argument fails here, on both surfaces.
    ops = await _ops()
    seen: dict[str, dict] = {}

    def recorder(name, orig):
        sig = inspect.signature(orig)

        def rec(*a, **k):
            seen[name] = dict(sig.bind(*a, **k).arguments)
            return {}

        async def arec(*a, **k):
            return rec(*a, **k)
        return arec if inspect.iscoroutinefunction(orig) else rec

    srv = build_mcp_server(ops, STEWARD)
    tools = {t.name: t for t in await srv.list_tools()}
    names = ("import_semantic_layer", "upsert_metric", "upsert_term", "certify_term")
    for name in names:
        monkeypatch.setattr(ops, name, recorder(name, getattr(NL2SQLOperations, name).__get__(ops)))

    def sentinel(p, typ):
        return {"array": [f"v_{p}"], "integer": 7, "boolean": True}.get(typ, f"v_{p}")

    asst = {f.__name__: f for f in assistant.build_assistant_tools(ops)}
    for name in names:
        props = tools[name].input_schema.get("properties", {})
        args = {p: sentinel(p, (s.get("type") or (s.get("anyOf") or [{}])[0].get("type"))) for p, s in props.items()}
        for surface in ("mcp", "assistant"):
            seen.clear()
            if surface == "mcp":
                await srv.call_tool(name, args)
            else:
                with principal_context(STEWARD):
                    out = asst[name](**args)
                    if inspect.isawaitable(out):
                        await out
            got = seen[name]
            for p, v in args.items():
                key = "fmt" if p == "format" and "fmt" in got else p
                assert list(got[key]) == list(v) if isinstance(v, list) else got[key] == v, (surface, name, p)
