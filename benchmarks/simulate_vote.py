"""Offline check of execution voting: re-run saved predictions from several BIRD runs, pick the
answer most runs agree on, and score it. No model calls.

    python benchmarks/simulate_vote.py --bird-json dev.json --db-root dev_databases \
        agent_items.jsonl[:duckdb] baseline_items.jsonl[:sqlite] ...
Each run is `path:engine`; the first run listed wins ties.
`--select-model M` also scores an LLM selector that picks among distinct results when runs disagree.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from adk_nl2sql import AuthPrincipal, DuckDBAdapter
from adk_nl2sql.evaluation.bird_harness import (
    BirdBenchmarkHarness,
    compute_bird_ex_and_soft_ex,
    normalize_rows_to_tuples,
)

P = AuthPrincipal(user_id="vote", tenant_id="vote", allowed_catalogs=("*",))


def result_key(rows) -> frozenset:
    return frozenset(normalize_rows_to_tuples(rows))


def ddl(db: str) -> str:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return "\n".join(r[0] for r in c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"))
    finally:
        c.close()


async def select(client, model, g, db, groups) -> int:
    """groups: list of (sql, rows). Returns the index the model picks."""
    opts = []
    for i, (sql, rows) in enumerate(groups):
        shown = json.dumps(rows[:8], default=str)[:1500]
        opts.append(f"Candidate {i + 1} ({len(rows)} rows)\nSQL: {sql}\nFirst rows: {shown}")
    prompt = (f"SQLite schema:\n{ddl(db)}\n\nQuestion: {g['question']}\nEvidence: {g.get('evidence', '')}\n\n"
              + "\n\n".join(opts)
              + "\n\nThese queries return different results. Which candidate answers the question exactly "
                "(right rows, right columns, nothing extra)? Reply with `ANSWER: <number>` on the last line.")
    msg = await client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.findall(r"ANSWER:\s*(\d+)", text)
    k = int(m[-1]) - 1 if m else 0
    return k if 0 <= k < len(groups) else 0


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird-json", required=True)
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--out", default=None, help="write per-item vote results here")
    ap.add_argument("--select-model", default=None)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    client = None
    if a.select_model:
        from adk_nl2sql.agents.model_router import anthropic_client
        from adk_nl2sql.evaluation import discover_cheapest_gemini_model

        a.select_model = discover_cheapest_gemini_model(a.select_model)  # loads .env + key file
        client = anthropic_client()

    raw_txt = Path(a.bird_json).read_text(encoding="utf-8")
    data = (
        [json.loads(line) for line in raw_txt.splitlines() if line.strip()]
        if a.bird_json.endswith(".jsonl")
        else json.loads(raw_txt)
    )
    gold = {q.get("question_id", i): q for i, q in enumerate(data)}
    runs = []
    for spec in a.runs:
        path, _, engine = spec.rpartition(":") if spec.endswith((":duckdb", ":sqlite")) else (spec, "", "sqlite")
        items = {
            row.get("question_id", row.get("i", idx)): row
            for idx, line in enumerate(open(path, encoding="utf-8"))
            if line.strip() and (row := json.loads(line))
        }
        runs.append((Path(path).parent.name + "/" + Path(path).stem, engine, items))
    ids = sorted(set.intersection(set(gold), *(set(r[2]) for r in runs)), key=str)

    ducks: dict[str, DuckDBAdapter] = {}
    stats = Counter()
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    for n, qid in enumerate(ids):
        g = gold[qid]
        cand_db = Path(a.db_root) / g["db_id"] / f"{g['db_id']}.sqlite"
        db = str(cand_db if cand_db.exists() else Path(a.db_root) / f"{g['db_id']}.sqlite")
        gold_sql = g.get("SQL") or g.get("query") or ""
        try:
            gold_rows, _ = BirdBenchmarkHarness._sqlite_execute(db, gold_sql, repeats=1)
        except Exception:
            continue
        cands = []  # (name, rows or None)
        for name, engine, items in runs:
            sql = items[qid].get("predicted_sql") or ""
            rows = None
            if sql:
                try:
                    if engine == "duckdb":
                        if g["db_id"] not in ducks:
                            ducks.clear()  # one database in memory at a time
                            d = DuckDBAdapter(provider_id="v")
                            d.load_sqlite_database(db)
                            ducks[g["db_id"]] = d
                        tbl = await asyncio.wait_for(
                            ducks[g["db_id"]].execute_arrow(ducks[g["db_id"]].engine_sql(sql), principal=P, row_limit=50_000), 60)
                        rows = tbl.to_pylist()
                    else:
                        rows, _ = BirdBenchmarkHarness._sqlite_execute(db, sql, repeats=1)
                except Exception:
                    rows = None
            cands.append((name, rows))
        correct = [r is not None and compute_bird_ex_and_soft_ex(r, gold_rows)[0] == 1 for _, r in cands]
        for (name, _, items), ok in zip(runs, correct, strict=True):
            stats[name] += ok
            stats[name + "|stored"] += items[qid]["exact_ex"]  # should match the line above
        stats["oracle"] += any(correct)
        # Vote: biggest group of identical non-empty results; empty/failed results only win if nothing else ran.
        keys = [result_key(r) if r else None for _, r in cands]
        counts = Counter(k for k in keys if k is not None)
        if counts:
            best = max(counts.values())
            pick = next(i for i, k in enumerate(keys) if k is not None and counts[k] == best)
        else:
            pick = 0
        stats["vote"] += correct[pick]
        sel = pick
        distinct = list(dict.fromkeys(k for k in keys if k is not None))
        if client and len(distinct) > 1:
            first = [keys.index(k) for k in distinct]  # first candidate producing each distinct result
            sqls = [items[qid].get("predicted_sql") or "" for _, _, items in runs]
            k = await select(client, a.select_model, g, db, [(sqls[i], cands[i][1]) for i in first])
            sel = first[k]
            stats["disagree"] += 1
        stats["select"] += correct[sel]
        stats["n"] += 1
        if out:
            out.write(json.dumps({"question_id": qid, "db_id": g["db_id"], "exact_ex": int(correct[pick]),
                                  "picked": cands[pick][0], "select_ex": int(correct[sel])}) + "\n")
        if n % 200 == 0:
            print(n, dict(stats), flush=True)
    n = stats.pop("n")
    print(json.dumps({"n": n, **{k: round(100 * v / n, 2) for k, v in stats.items()}}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
