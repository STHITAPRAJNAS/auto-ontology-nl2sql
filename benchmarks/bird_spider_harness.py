"""CLI Runner for Official BIRD Mini-Dev, Public Chinook SQLite, and BIRD-Dirty Benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from demo_suites import build_bird_enterprise_dirty_suite, fetch_public_chinook_bird_suite

from adk_nl2sql.evaluation import (
    BirdBenchmarkHarness,
    discover_cheapest_gemini_model,
    load_bird_json_directory,
)


async def run_cli_benchmark(args: argparse.Namespace) -> dict:
    cache_dir = Path(__file__).resolve().parent / ".cache"

    if args.bird_json and args.db_root:
        db_paths, items = load_bird_json_directory(
            args.bird_json, args.db_root, limit=args.limit
        )
        suite_name = f"bird_local({Path(args.bird_json).name})"
    elif args.suite == "chinook-public":
        db_paths, items = fetch_public_chinook_bird_suite(cache_dir)
        if args.limit:
            items = items[: args.limit]
        suite_name = "chinook_11table_public_sqlite"
    elif args.suite == "combined":
        db1, it1 = build_bird_enterprise_dirty_suite(cache_dir / "bird_dirty")
        db2, it2 = fetch_public_chinook_bird_suite(cache_dir)
        db_paths = {**db1, **db2}
        items = [*it1, *it2]
        if args.limit:
            items = items[: args.limit]
        suite_name = "combined_bird_dirty_plus_chinook_sqlite"
    else:
        db_paths, items = build_bird_enterprise_dirty_suite(cache_dir / "bird_dirty")
        if args.limit:
            items = items[: args.limit]
        suite_name = "bird_enterprise_dirty_sqlite"

    selected_model = discover_cheapest_gemini_model(
        None if args.model == "cheapest-gemini" else args.model
    )
    model_arg = selected_model

    harness = BirdBenchmarkHarness(
        db_paths,
        model=model_arg,
        max_subgraph_tables=args.max_tables,
        max_loop_iterations=args.max_iterations,
        progress_jsonl=args.progress_jsonl,
        engine_opts={"answer_columns": args.answer_columns, "allow_abstain": not args.no_abstain},
        memory_dsn=args.memory_dsn,
    )

    output: dict = {"suite": suite_name, "selected_model": selected_model, "protocols": {}}

    if args.protocol in ("both", "static"):
        summary_a = await harness.evaluate(items, protocol="protocol_a_static")
        output["protocols"]["protocol_a_static"] = summary_a.to_dict(
            include_items=args.verbose_items
        )

    if args.protocol in ("both", "self-learning"):
        summary_b = await harness.evaluate(items, protocol="protocol_b_self_learning")
        output["protocols"]["protocol_b_self_learning"] = summary_b.to_dict(
            include_items=args.verbose_items
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(output, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BIRD / Spider NL2SQL Evaluation Harness (EX, R-VES, Recall@K, Protocol A/B)"
    )
    parser.add_argument(
        "--suite",
        choices=["bird-dirty", "chinook-public", "combined"],
        default="combined",
        help="Benchmark suite to run when --bird-json is not provided.",
    )
    parser.add_argument("--bird-json", help="Path to official BIRD mini_dev_sqlite.json / dev.json")
    parser.add_argument("--db-root", help="Path to BIRD dev_databases directory containing .sqlite files")
    parser.add_argument(
        "--model",
        default="cheapest-gemini",
        help="Model ID ('cheapest-gemini', 'gemini-2.5-flash-lite', 'claude-haiku-5-5', etc.)",
    )
    parser.add_argument(
        "--protocol",
        choices=["both", "static", "self-learning"],
        default="both",
        help="Run Protocol A (Static Leaderboard), Protocol B (Self-Learning Stream), or both.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tables", type=int, default=8)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--answer-columns", choices=["strict", "inclusive"], default="strict")
    parser.add_argument("--no-abstain", action="store_true", help="every question is answerable")
    parser.add_argument("--verbose-items", action="store_true")
    parser.add_argument("--memory-dsn", default=os.environ.get("NL2SQL_MEMORY_DSN"),
                        help="Self-learning protocol: persist learnings via adk-memory-platform (Postgres).")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--progress-jsonl", default=None, help="Append each scored item here as it finishes.")

    args = parser.parse_args()
    asyncio.run(run_cli_benchmark(args))


if __name__ == "__main__":
    main()
