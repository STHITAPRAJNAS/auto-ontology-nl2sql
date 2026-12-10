"""Spider 2.0-Lite, local SQLite subset (135 tasks), scored by the official Spider 2.0 evaluator.

Each system writes its answer table to <out>/<system>/<instance_id>.csv; scoring calls the
official `evaluate_single_exec_result_instance` from the cloned xlang-ai/Spider2 evaluation suite
(BigQuery import stubbed: local tasks never touch it). Per-item results go to
<out>/<system>_items.jsonl in the same shape as the BIRD harness, for compare_runs.py.

    python benchmarks/run_spider2_lite.py --system agent --model claude-haiku-5-5
    python benchmarks/run_spider2_lite.py --system baseline --model claude-haiku-5-5
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sqlite3
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent / ".cache" / "spider2_lite"
SUITE = ROOT / "repo" / "spider2-lite"
DB_DIR = ROOT / "localdb"


def official_scorer():
    # The suite imports google.cloud.bigquery at module level; local tasks never use it.
    try:
        import google.cloud.bigquery  # noqa: F401
    except ImportError:
        stub = types.ModuleType("google.cloud.bigquery")
        try:
            import google.cloud as gcloud
        except ImportError:
            gcloud = types.ModuleType("google.cloud")
            sys.modules["google.cloud"] = gcloud
        gcloud.bigquery = stub  # type: ignore[attr-defined]
        sys.modules["google.cloud.bigquery"] = stub
    sys.path.insert(0, str(SUITE / "evaluation_suite"))
    import evaluate as ev  # noqa: PLC0415

    standards = ev.load_jsonl_to_dict(str(SUITE / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"))
    return ev, standards


def load_tasks(limit: int | None) -> list[dict]:
    rows = [json.loads(x) for x in (SUITE / "spider2-lite.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    tasks = [r for r in rows if r["instance_id"].startswith("local")]
    for t in tasks:
        doc = t.get("external_knowledge")
        t["evidence"] = (SUITE / "resource" / "documents" / doc).read_text(encoding="utf-8") if doc else ""
    return tasks[:limit] if limit else tasks


def write_csv(path: Path, columns: list[str], rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow(list(r.values()) if isinstance(r, dict) else list(r))


def sqlite_run(db: Path, sql: str, timeout_s: float = 120.0) -> tuple[list[str], list]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    import time

    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = conn.execute(sql)
        return [d[0] for d in cur.description or []], cur.fetchall()
    finally:
        conn.close()


async def run_agent(tasks, model, out_dir: Path, timeout_s: float, engine_opts: dict) -> dict[str, str | None]:
    from adk_nl2sql import AuthPrincipal, AutoOntologyInducer, DuckDBAdapter, ProviderRegistry
    from adk_nl2sql.agents import EnterpriseNL2SQLAgentEngine

    errors: dict[str, str | None] = {}
    principal = AuthPrincipal(user_id="bench", tenant_id="spider2", allowed_catalogs=("*",))
    for db in sorted({t["db"] for t in tasks}):
        duck = DuckDBAdapter(provider_id=f"duck_{db}")
        duck.load_sqlite_database(str(DB_DIR / f"{db}.sqlite"))
        reg = ProviderRegistry()
        reg.register(duck, is_default=True)
        onto = await AutoOntologyInducer(reg).induce()
        for t in [t for t in tasks if t["db"] == db]:
            iid = t["instance_id"]
            # Fresh engine per task: no learning across test questions (static protocol).
            engine = EnterpriseNL2SQLAgentEngine(registry=reg, ontology=onto, model=model, max_subgraph_tables=8,
                                                 **engine_opts)
            try:
                resp = await asyncio.wait_for(
                    engine.ask(t["question"], principal=principal, session_id=iid,
                               evidence=t["evidence"] or None, disable_tier0_cache=True),
                    timeout=timeout_s,
                )
                if not resp.sql:
                    errors[iid] = f"no SQL ({resp.execution_path})"
                    continue
                (out_dir / f"{iid}.sql").write_text(resp.sql, encoding="utf-8")
                tbl = await duck.execute_arrow(duck.engine_sql(resp.sql), principal=principal, row_limit=None)
                write_csv(out_dir / f"{iid}.csv", list(tbl.column_names), tbl.to_pylist())
                errors[iid] = None
            except Exception as exc:  # scored as wrong; recorded for the report
                errors[iid] = f"{type(exc).__name__}: {exc}"[:300]
            print(iid, "ok" if errors[iid] is None else errors[iid][:80], flush=True)
    return errors


async def run_baseline(tasks, model, out_dir: Path, concurrency: int) -> dict[str, str | None]:
    import re

    from adk_nl2sql.agents.model_router import anthropic_client

    client = anthropic_client()
    sem = asyncio.Semaphore(concurrency)
    errors: dict[str, str | None] = {}

    def ddl(db: Path) -> str:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            return "\n".join(r[0] for r in c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"))
        finally:
            c.close()

    async def one(t):
        iid, db = t["instance_id"], DB_DIR / f"{t['db']}.sqlite"
        ev = f"\nExternal knowledge:\n{t['evidence']}" if t["evidence"] else ""
        prompt = (f"SQLite schema:\n{ddl(db)}\n\nQuestion: {t['question']}{ev}\n\n"
                  "Return one SQLite query in a ```sql block.")
        try:
            async with sem:
                msg = await client.messages.create(model=model, max_tokens=16000,
                                                   messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in msg.content if b.type == "text")
            blocks = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
            sql = (blocks[-1] if blocks else text).strip().rstrip(";")
            cols, rows = await asyncio.to_thread(sqlite_run, db, sql)
            write_csv(out_dir / f"{iid}.csv", cols, rows)
            errors[iid] = None
        except Exception as exc:
            errors[iid] = f"{type(exc).__name__}: {exc}"[:300]
        print(iid, "ok" if errors[iid] is None else errors[iid][:80], flush=True)

    await asyncio.gather(*(one(t) for t in tasks))
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["agent", "baseline"], required=True)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--answer-columns", choices=["strict", "inclusive"], default="strict")
    ap.add_argument("--no-abstain", action="store_true", help="every task is answerable")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "spider2_lite"))
    args = ap.parse_args()

    from adk_nl2sql.evaluation import discover_cheapest_gemini_model  # loads .env + key file

    model = discover_cheapest_gemini_model(args.model)
    out = Path(args.out)
    pred_dir = out / args.system
    pred_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args.limit)
    if args.system == "agent":
        opts = {"answer_columns": args.answer_columns, "allow_abstain": not args.no_abstain}
        errors = asyncio.run(run_agent(tasks, model, pred_dir, args.timeout, opts))
    else:
        errors = asyncio.run(run_baseline(tasks, model, pred_dir, args.concurrency))

    ev, standards = official_scorer()
    gold = str(SUITE / "evaluation_suite" / "gold" / "exec_result")
    score = 0
    with open(out / f"{args.system}_items.jsonl", "w", encoding="utf-8") as fh:
        for t in tasks:
            iid = t["instance_id"]
            ok = 0
            if (pred_dir / f"{iid}.csv").exists():
                ok = int(ev.evaluate_single_exec_result_instance(iid, standards, str(pred_dir), gold)["score"])
            score += ok
            fh.write(json.dumps({"question_id": iid, "db_id": t["db"], "exact_ex": ok,
                                 "error": errors.get(iid)}) + "\n")
    print(json.dumps({"system": args.system, "model": model, "n": len(tasks),
                      "ex_pct": round(100 * score / max(1, len(tasks)), 2)}))


if __name__ == "__main__":
    main()
