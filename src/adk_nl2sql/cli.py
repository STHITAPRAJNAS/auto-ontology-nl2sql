"""Command-line interface: `adk-nl2sql serve` (REST API + assistant agent) and `adk-nl2sql chat`.

Data sources: `--sqlite FILE` (repeatable, loaded into DuckDB) and/or `--postgres-dsn DSN`.
Persistence (optional, see docker-compose.yml):
  NL2SQL_MEMORY_DSN      learned SQL/rules in Postgres via adk-memory-platform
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


async def build_engine(args: argparse.Namespace) -> EnterpriseNL2SQLAgentEngine:
    registry = ProviderRegistry()
    if args.sqlite:
        duck = DuckDBAdapter(provider_id="duckdb")
        for path in args.sqlite:
            duck.load_sqlite_database(path)
        registry.register(duck, is_default=True)
    if args.postgres_dsn:
        registry.register(PostgresRlsAdapter(provider_id="postgres", dsn=args.postgres_dsn),
                          is_default=not args.sqlite)
    if not args.sqlite and not args.postgres_dsn:
        raise SystemExit("Give at least one data source: --sqlite FILE or --postgres-dsn DSN")

    ontology = await AutoOntologyInducer(registry).induce()
    memory = await SharedLearningMemoryService.create(
        GeneralizabilityEngine(ontology), dsn=os.environ.get("NL2SQL_MEMORY_DSN")
    )
    return EnterpriseNL2SQLAgentEngine(
        registry=registry, ontology=ontology, memory_service=memory, model=args.model
    )


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sqlite", action="append", default=[], help="SQLite file to query (repeatable)")
    p.add_argument("--postgres-dsn", help="Postgres warehouse DSN (queried as this role, RLS applies)")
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

    args = parser.parse_args()
    _load_env()
    if args.cmd == "serve":
        import uvicorn

        from .server import create_app, load_api_keys

        engine = asyncio.run(build_engine(args))
        app = create_app(engine, api_keys=load_api_keys(args.api_keys_file))
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.cmd == "chat":
        asyncio.run(_chat(args))


async def _chat(args: argparse.Namespace) -> None:
    from .agents.assistant import NL2SQLAssistant
    from .operations import NL2SQLOperations

    engine = await build_engine(args)
    bot = NL2SQLAssistant(NL2SQLOperations(engine))
    me = AuthPrincipal(user_id=args.user, roles=tuple(args.roles.split(",")))
    print("Ask about your data, or manage the platform. Ctrl+C to quit.")
    while True:
        try:
            line = await asyncio.to_thread(input, "> ")
        except (EOFError, KeyboardInterrupt):
            return
        if line.strip():
            out = await bot.chat(me, line, session_id="cli")
            print(out["reply"])


if __name__ == "__main__":
    main()
