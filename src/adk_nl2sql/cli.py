"""Command-line interface: `adk-nl2sql serve` (REST API + assistant agent) and `adk-nl2sql chat`.

Data sources: `--sqlite FILE` (repeatable, loaded into DuckDB) and/or `--postgres-dsn DSN`.
Persistence (optional, see docker-compose.yml):
  NL2SQL_MEMORY_DSN      learned SQL/rules (adk-memory-platform) and steward governance in Postgres
  NL2SQL_SESSION_DB_URL  ADK sessions, e.g. postgresql+asyncpg://...
Model: --model claude-opus-5-5 | claude-haiku-5-5 | gemini-... (default: auto from keys in .env).
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from .adapters import DuckDBAdapter, ProviderRegistry
from .adapters.postgres_adapter import PostgresRlsAdapter
from .agents import EnterpriseNL2SQLAgentEngine
from .governance_store import GovernanceStore
from .learning.generalizability import GeneralizabilityEngine
from .learning.memory_service import SharedLearningMemoryService
from .models import AuthPrincipal
from .ontology import AutoOntologyInducer


def _load_env() -> None:
    from dotenv import load_dotenv

    load_dotenv(override=False)
    keyfile = os.environ.get("ANTHROPIC_KEY_FILE")
    if not os.environ.get("ANTHROPIC_API_KEY") and keyfile and Path(keyfile).is_file():
        os.environ["ANTHROPIC_API_KEY"] = Path(keyfile).read_text(encoding="utf-8").strip()


def _resolve_postgres_schemas(dsn: str, explicit_schemas: list[str]) -> tuple[str, ...]:
    if explicit_schemas:
        return tuple(s.strip() for s in explicit_schemas if s.strip()) or ("public",)
    from urllib.parse import parse_qs, urlsplit

    sp_vals = parse_qs(urlsplit(dsn).query).get("search_path", [])
    if sp_vals:
        parsed = [
            s.strip().strip('"')
            for raw in sp_vals
            for s in raw.split(",")
            if s.strip() and s.strip().strip('"').lower() not in ("pg_catalog", "$user")
        ]
        if parsed:
            return tuple(parsed)
    return ("public",)


async def build_engine(args: argparse.Namespace) -> EnterpriseNL2SQLAgentEngine:
    registry = ProviderRegistry()
    if args.sqlite:
        duck = DuckDBAdapter(provider_id="duckdb")
        for path in args.sqlite:
            duck.load_sqlite_database(path)
        registry.register(duck, is_default=True)
    if args.postgres_dsn:
        pg_schemas = _resolve_postgres_schemas(
            args.postgres_dsn, list(getattr(args, "postgres_schema", None) or [])
        )
        registry.register(
            PostgresRlsAdapter(provider_id="postgres", dsn=args.postgres_dsn, schemas=pg_schemas),
            is_default=not args.sqlite,
        )
    if not args.sqlite and not args.postgres_dsn:
        raise SystemExit("Give at least one data source: --sqlite FILE or --postgres-dsn DSN")

    ontology = await AutoOntologyInducer(registry).induce()
    dsn = os.environ.get("NL2SQL_MEMORY_DSN")
    memory = await SharedLearningMemoryService.create(GeneralizabilityEngine(ontology), dsn=dsn)
    engine = EnterpriseNL2SQLAgentEngine(
        registry=registry, ontology=ontology, memory_service=memory, model=args.model
    )
    if dsn:  # steward terms, metrics, instructions and benchmarks survive restarts
        await GovernanceStore.attach(engine, dsn)
    return engine


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sqlite", action="append", default=[], help="SQLite file to query (repeatable)")
    p.add_argument("--postgres-dsn", help="Postgres warehouse DSN (queried as this role, RLS applies)")
    p.add_argument(
        "--postgres-schema",
        action="append",
        default=[],
        help="Postgres schema to harvest (repeatable; defaults to search_path in DSN or 'public')",
    )
    p.add_argument("--model", default="auto")


def main() -> None:
    parser = argparse.ArgumentParser(prog="adk-nl2sql")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve_p = sub.add_parser("serve", help="Start the REST API (questions, assistant, management).")
    _add_source_args(serve_p)
    serve_p.add_argument("--api-keys-file", help="JSON file mapping API keys to identities")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8090)
    chat_p = sub.add_parser("chat", help="Talk to the assistant agent in the terminal.")
    _add_source_args(chat_p)
    chat_p.add_argument("--user", default="local_user")
    chat_p.add_argument("--roles", default="analyst,data_steward")

    mcp_p = sub.add_parser("mcp", help="Serve the operations as MCP tools over stdio.")
    _add_source_args(mcp_p)
    mcp_p.add_argument("--user", default="local_user")
    mcp_p.add_argument("--tenant", default="default_enterprise")
    mcp_p.add_argument("--roles", default="analyst")

    args = parser.parse_args()
    _load_env()
    # Build the engine inside the loop that serves: asyncpg pools are bound to the loop that made them.
    if args.cmd == "serve":
        asyncio.run(_serve(args))
    elif args.cmd == "chat":
        asyncio.run(_chat(args))
    elif args.cmd == "mcp":
        asyncio.run(_mcp(args))


async def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .server import create_app, load_api_keys

    engine = await build_engine(args)
    try:
        app = create_app(engine, api_keys=load_api_keys(args.api_keys_file))
        await uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port)).serve()
    finally:
        await engine.close()


async def _mcp(args: argparse.Namespace) -> None:
    from .mcp_server import build_mcp_server
    from .operations import NL2SQLOperations

    engine = await build_engine(args)
    # One local identity holding the warehouse credentials: every table, explicitly.
    me = AuthPrincipal(user_id=args.user, tenant_id=args.tenant, roles=tuple(args.roles.split(",")),
                       allowed_catalogs=("*",))
    try:
        await build_mcp_server(NL2SQLOperations(engine), me).run_stdio_async()
    finally:
        await engine.close()


async def _chat(args: argparse.Namespace) -> None:
    from .agents.assistant import NL2SQLAssistant
    from .operations import NL2SQLOperations

    engine = await build_engine(args)
    bot = NL2SQLAssistant(NL2SQLOperations(engine))
    me = AuthPrincipal(user_id=args.user, roles=tuple(args.roles.split(",")), allowed_catalogs=("*",))
    print("Ask about your data, or manage the platform. Ctrl+C to quit.")
    try:
        while True:
            try:
                line = await asyncio.to_thread(input, "> ")
            except (EOFError, KeyboardInterrupt):
                return
            if line.strip():
                out = await bot.chat(me, line, session_id="cli")
                print(out["reply"])
    finally:
        await engine.close()


if __name__ == "__main__":
    main()
