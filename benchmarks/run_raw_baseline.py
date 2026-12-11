"""Plain-LLM baseline for the same BIRD / Spider items: one Gemini call, full schema, no ontology/agent.

Uses BIRD's official baseline prompt when the item carries one (`prompt` field), otherwise
`CREATE TABLE` DDL + question. Gold and predicted SQL both run on the original SQLite file and are
scored with the harness's own `compute_bird_ex_and_soft_ex`, so the numbers are directly comparable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
from pathlib import Path

from google import genai

from adk_nl2sql.evaluation import discover_cheapest_gemini_model
from adk_nl2sql.evaluation.bird_harness import BirdBenchmarkHarness, compute_bird_ex_and_soft_ex


def _ddl(db_path: str) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return "\n".join(r[0] for r in conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"))
    finally:
        conn.close()


def _extract_sql(text: str) -> str:
    blocks = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    return (blocks[-1] if blocks else text).strip().rstrip(";")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="mini_dev_sqlite.jsonl / baseline jsonl / spider dev.json")
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--model", default="cheapest-gemini")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    text = Path(args.items).read_text(encoding="utf-8")
    raw = [json.loads(x) for x in text.splitlines() if x.strip()] if args.items.endswith(".jsonl") else json.loads(text)
    root = Path(args.db_root)
    raw = [
        e for e in raw
        if (root / e["db_id"] / f"{e['db_id']}.sqlite").exists()
        or (root / f"{e['db_id']}.sqlite").exists()
    ]
    if args.limit is not None:
        raw = raw[: args.limit]
    model = discover_cheapest_gemini_model(None if args.model == "cheapest-gemini" else args.model)
    if model.startswith(("ollama/", "ollama:")):
        from adk_nl2sql.agents.ollama_llm import ollama_generate_text

        async def generate(prompt: str) -> str:
            return await ollama_generate_text(model, prompt, temperature=0.0, think=False)
    elif model.startswith("claude-"):
        from adk_nl2sql.agents.model_router import anthropic_client

        aclient = anthropic_client()

        async def generate(prompt: str) -> str:
            msg = await aclient.messages.create(
                model=model, max_tokens=16000, messages=[{"role": "user", "content": prompt}]
            )
            return "".join(b.text for b in msg.content if b.type == "text")
    else:
        gclient = genai.Client()

        async def generate(prompt: str) -> str:
            resp = await gclient.aio.models.generate_content(model=model, contents=prompt)
            return resp.text or ""
    ddl_cache: dict[str, str] = {}
    sem = asyncio.Semaphore(args.concurrency)
    out = open(args.out_jsonl, "w", encoding="utf-8")

    async def one(idx: int, e: dict) -> int:
        cand = root / e["db_id"] / f"{e['db_id']}.sqlite"
        db = str(cand if cand.exists() else root / f"{e['db_id']}.sqlite")
        gold_sql = e.get("SQL") or e.get("query")
        prompt = e.get("prompt")
        if not prompt:
            ddl = ddl_cache.setdefault(db, _ddl(db))
            ev = f"\nEvidence: {e['evidence']}" if e.get("evidence") else ""
            prompt = f"SQLite schema:\n{ddl}\n\nQuestion: {e['question']}{ev}\n\nReturn one SQLite query in a ```sql block."
        pred, err, ex = "", None, 0
        async with sem:
            try:
                pred = _extract_sql(await generate(prompt))
            except Exception as exc:
                err = f"LLM error: {exc}"
        try:
            gold_rows, _ = BirdBenchmarkHarness._sqlite_execute(db, gold_sql, repeats=1)
        except Exception as exc:
            err = f"Gold SQL failed: {exc}"
            gold_rows = None
        if pred and gold_rows is not None:
            try:
                pred_rows, _ = BirdBenchmarkHarness._sqlite_execute(db, pred, repeats=1)
                ex = compute_bird_ex_and_soft_ex(pred_rows, gold_rows)[0]
            except Exception as exc:
                err = err or f"Predicted SQL failed: {exc}"
        out.write(json.dumps({"i": idx, "question_id": e.get("question_id", idx), "db_id": e["db_id"], "difficulty": e.get("difficulty", ""),
                              "exact_ex": ex, "predicted_sql": pred, "error": err}) + "\n")
        out.flush()
        return ex

    scores = await asyncio.gather(*(one(i, e) for i, e in enumerate(raw)))
    out.close()
    print(json.dumps({"model": model, "n": len(scores), "exact_ex_pct": round(100 * sum(scores) / max(1, len(scores)), 2)}))


if __name__ == "__main__":
    asyncio.run(main())
