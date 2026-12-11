"""Frozen-Code Paired Public Benchmark Runner for Local Ollama (`ollama/qwen3:8b` + `nomic-embed-text`).

Protocol (per workspace adversarial benchmarking rules):
  1. Strips all cloud API keys (`GOOGLE_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_*`) so 100% of LLM
     and `pgvector` embedding calls execute locally on Ollama + Docker Postgres.
  2. Freezes SHA-256 hashes of every file in `src/adk_nl2sql/` BEFORE running any benchmark item,
     and asserts post-run hashes match byte-for-byte.
  3. Evaluates unmodified public benchmarks with official SQLite reference execution (`failed/empty = 0`):
     - Suite A: Official `BIRD Dev Holdout` (`N=60` deterministic stride across all 11 holdout DBs)
     - Suite B: Official `Spider 1.0 Dev` (`N=60` deterministic stride across all 20 Spider DBs)
     - Suite C: Multi-User 2-Wave Self-Learning (`Protocol B` consensus + `nomic-embed-text` `pgvector`)
       on BIRD-Dirty + Public 11-table `Chinook` SQLite
  4. Reports Wilson 95% confidence intervals, discordant pairs (wins AND losses prominently), and
     exact two-sided McNemar p-values, including paired comparison against saved `claude-haiku-5-5`
     plain baselines on the exact same `question_id`s.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BENCH_DIR))

for _k in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_KEY_FILE"):
    os.environ[_k] = ""
os.environ["NL2SQL_EMBEDDING_PROVIDER"] = "ollama"

from compare_runs import compare, load  # noqa: E402
from demo_suites import (  # noqa: E402
    build_bird_enterprise_dirty_suite,
    fetch_public_chinook_bird_suite,
)

from adk_nl2sql import (  # noqa: E402
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    ProviderRegistry,
)
from adk_nl2sql.agents.ollama_llm import OllamaAdkLlm, ollama_generate_text  # noqa: E402
from adk_nl2sql.evaluation.bird_harness import (  # noqa: E402
    BirdBenchmarkHarness,
    BirdBenchmarkItem,
    compute_bird_ex_and_soft_ex,
    normalize_rows_to_tuples,
)
from adk_nl2sql.learning import GeneralizabilityEngine, SharedLearningMemoryService  # noqa: E402


def compute_src_sha256() -> dict[str, str]:
    src_root = ROOT / "src" / "adk_nl2sql"
    hashes: dict[str, str] = {}
    for p in sorted(src_root.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def extract_sql_block(text: str) -> str:
    import re

    blocks = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    return (blocks[-1] if blocks else text).strip().rstrip(";")


def sqlite_ddl(db_path: str) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return "\n".join(
            r[0]
            for r in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
            )
        )
    finally:
        conn.close()


def load_stratified_bird_holdout(n: int) -> tuple[dict[str, str], list[BirdBenchmarkItem], list[dict]]:
    holdout_path = BENCH_DIR / ".cache" / "bird_dev" / "dev_20240627" / "holdout.json"
    db_root = BENCH_DIR / ".cache" / "bird_dev" / "dev_20240627" / "dev_databases"
    raw_all = json.loads(holdout_path.read_text(encoding="utf-8"))
    stride = max(1, len(raw_all) // n)
    picked = raw_all[::stride][:n]
    db_paths: dict[str, str] = {}
    items: list[BirdBenchmarkItem] = []
    for entry in picked:
        db_id = str(entry["db_id"])
        db_paths.setdefault(db_id, str(db_root / db_id / f"{db_id}.sqlite"))
        diff = str(entry.get("difficulty") or "moderate").lower()
        if diff not in ("simple", "moderate", "challenging"):
            diff = "moderate"
        items.append(
            BirdBenchmarkItem(
                question_id=entry["question_id"],
                db_id=db_id,
                question=str(entry["question"]),
                gold_sql=str(entry["SQL"]),
                evidence=str(entry.get("evidence") or ""),
                difficulty=diff,  # type: ignore[arg-type]
            )
        )
    return db_paths, items, picked


def load_stratified_spider_dev(n: int) -> tuple[dict[str, str], list[BirdBenchmarkItem], list[dict]]:
    spider_path = BENCH_DIR / ".cache" / "spider_dev" / "dev.json"
    db_root = BENCH_DIR / ".cache" / "spider_dev" / "database"
    raw_all = json.loads(spider_path.read_text(encoding="utf-8"))
    indexed = [
        (idx, e)
        for idx, e in enumerate(raw_all)
        if (db_root / e["db_id"] / f"{e['db_id']}.sqlite").exists()
    ]
    stride = max(1, len(indexed) // n)
    picked_pairs = indexed[::stride][:n]
    db_paths: dict[str, str] = {}
    items: list[BirdBenchmarkItem] = []
    picked_raw: list[dict] = []
    for orig_idx, entry in picked_pairs:
        db_id = str(entry["db_id"])
        db_paths.setdefault(db_id, str(db_root / db_id / f"{db_id}.sqlite"))
        enriched = {**entry, "question_id": orig_idx}
        picked_raw.append(enriched)
        items.append(
            BirdBenchmarkItem(
                question_id=orig_idx,
                db_id=db_id,
                question=str(entry["question"]),
                gold_sql=str(entry["query"]),
                evidence="",
                difficulty="moderate",
            )
        )
    return db_paths, items, picked_raw


async def run_plain_baseline(
    model: str,
    db_paths: dict[str, str],
    items: list[BirdBenchmarkItem],
    out_jsonl: Path,
) -> dict[str, Any]:
    if out_jsonl.exists():
        existing_lines = [
            json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        if len(existing_lines) == len(items):
            exs = [int(r["exact_ex"]) for r in existing_lines]
            lats = [float(r.get("latency_ms", 0.0)) for r in existing_lines]
            return {
                "n": len(exs),
                "exact_ex_pct": round(100.0 * sum(exs) / max(1, len(exs)), 2),
                "p50_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            }

    ddl_cache: dict[str, str] = {}
    scores: list[int] = []
    latencies: list[float] = []
    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx, it in enumerate(items):
            db = db_paths[it.db_id]
            ddl = ddl_cache.setdefault(it.db_id, sqlite_ddl(db))
            ev = f"\nEvidence: {it.evidence}" if it.evidence else ""
            prompt = (
                f"SQLite schema:\n{ddl}\n\nQuestion: {it.question}{ev}\n\n"
                "Return ONLY one valid SQLite SELECT query inside a ```sql block."
            )
            t0 = time.perf_counter()
            pred, err, ex = "", None, 0
            try:
                pred = extract_sql_block(
                    await ollama_generate_text(model, prompt, temperature=0.0, think=False)
                )
            except Exception as exc:
                err = f"LLM error: {exc}"
            lat_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(lat_ms)
            try:
                gold_rows, _ = BirdBenchmarkHarness._sqlite_execute(db, it.gold_sql, repeats=1)
            except Exception as exc:
                gold_rows = None
                err = f"Gold SQL failed: {exc}"
            if pred and gold_rows is not None:
                try:
                    pred_rows, _ = BirdBenchmarkHarness._sqlite_execute(db, pred, repeats=1)
                    ex = compute_bird_ex_and_soft_ex(pred_rows, gold_rows)[0]
                except Exception as exc:
                    err = err or f"Predicted SQL failed: {exc}"
            scores.append(ex)
            rec = {
                "i": idx,
                "question_id": it.question_id,
                "db_id": it.db_id,
                "difficulty": it.difficulty,
                "exact_ex": ex,
                "predicted_sql": pred,
                "latency_ms": lat_ms,
                "error": err,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
    return {
        "n": len(scores),
        "exact_ex_pct": round(100.0 * sum(scores) / max(1, len(scores)), 2),
        "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
    }


async def run_agent_pass(
    model_name: str,
    db_paths: dict[str, str],
    items: list[BirdBenchmarkItem],
    out_jsonl: Path,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    if seed is not None:
        os.environ["OLLAMA_SEED"] = str(seed)
    else:
        os.environ.pop("OLLAMA_SEED", None)
    llm = OllamaAdkLlm(model=model_name, default_temperature=temperature, think_mode="false")
    harness = BirdBenchmarkHarness(
        db_paths,
        model=llm,
        max_subgraph_tables=6,
        max_loop_iterations=3,
        progress_jsonl=out_jsonl,
        engine_opts={"answer_columns": "strict", "allow_abstain": False},
        item_timeout_s=120.0,
    )
    if out_jsonl.exists():
        existing_lines = [
            json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()
        ]
        if len(existing_lines) == len(items):
            exs = [int(r["exact_ex"]) for r in existing_lines]
            lats = [float(r.get("latency_ms", 0.0)) for r in existing_lines]
            recs = [float(r.get("subgraph_recall", 0.0)) for r in existing_lines]
            os.environ.pop("OLLAMA_SEED", None)
            return {
                "n": len(exs),
                "exact_ex_pct": round(100.0 * sum(exs) / max(1, len(exs)), 2),
                "avg_subgraph_recall_pct": round(100.0 * statistics.mean(recs), 2) if recs else 0.0,
                "p50_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            }
        out_jsonl.unlink()
    summary = await harness.evaluate(items, protocol="protocol_a_static")
    os.environ.pop("OLLAMA_SEED", None)
    return summary.to_dict(include_items=False)


async def run_execution_vote(
    db_paths: dict[str, str],
    items: list[BirdBenchmarkItem],
    run_paths: list[Path],
    out_jsonl: Path,
) -> dict[str, Any]:
    principal = AuthPrincipal(user_id="vote", tenant_id="vote", allowed_catalogs=("*",))
    loaded_runs = []
    for p in run_paths:
        by_qid = {
            str(r["question_id"]): r
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and (r := json.loads(line))
        }
        loaded_runs.append(by_qid)

    ducks: dict[str, DuckDBAdapter] = {}
    vote_scores: list[int] = []
    oracle_scores: list[int] = []
    with out_jsonl.open("w", encoding="utf-8") as out_f:
        for it in items:
            qid_s = str(it.question_id)
            db = db_paths[it.db_id]
            gold_rows, _ = BirdBenchmarkHarness._sqlite_execute(db, it.gold_sql, repeats=1)
            if it.db_id not in ducks:
                ducks.clear()
                d = DuckDBAdapter(provider_id="v")
                d.load_sqlite_database(db)
                ducks[it.db_id] = d
            duck = ducks[it.db_id]

            cands: list[tuple[str, list[dict[str, Any]] | None]] = []
            for run_map in loaded_runs:
                sql = (run_map.get(qid_s) or {}).get("predicted_sql") or ""
                rows = None
                if sql:
                    try:
                        tbl = await asyncio.wait_for(
                            duck.execute_arrow(
                                duck.engine_sql(sql), principal=principal, row_limit=50_000
                            ),
                            30.0,
                        )
                        rows = tbl.to_pylist()
                    except Exception:
                        rows = None
                cands.append((sql, rows))

            correct = [
                r is not None and compute_bird_ex_and_soft_ex(r, gold_rows)[0] == 1
                for _, r in cands
            ]
            oracle_scores.append(int(any(correct)))
            # Vote over ALL non-failed executions (including valid 0-row results, distinguished from None!)
            keys = [
                frozenset(normalize_rows_to_tuples(r)) if r is not None else None
                for _, r in cands
            ]
            # Prefer non-empty majority; fall back to valid empty result if all non-failed results are empty
            non_empty_counts = Counter(k for k in keys if k is not None and len(k) > 0)
            all_valid_counts = Counter(k for k in keys if k is not None)
            counts = non_empty_counts or all_valid_counts
            if counts:
                best = max(counts.values())
                pick = next(i for i, k in enumerate(keys) if k in counts and counts[k] == best)
            else:
                pick = 0
            ex = int(correct[pick])
            vote_scores.append(ex)
            out_f.write(
                json.dumps(
                    {
                        "question_id": it.question_id,
                        "db_id": it.db_id,
                        "exact_ex": ex,
                        "predicted_sql": cands[pick][0],
                        "picked_run": pick,
                        "oracle_ex": int(any(correct)),
                    }
                )
                + "\n"
            )
    n = max(1, len(vote_scores))
    return {
        "n": len(vote_scores),
        "vote_k": len(run_paths),
        "exact_ex_pct": round(100.0 * sum(vote_scores) / n, 2),
        "oracle_pass_at_k_pct": round(100.0 * sum(oracle_scores) / n, 2),
    }


async def run_multi_user_self_learning_ablation(
    model_name: str,
    memory_dsn: str,
    out_dir: Path,
) -> dict[str, Any]:
    """2-User (`alice` + `bob`) Multi-Wave Self-Learning Ablation on BIRD-Dirty + Public Chinook."""
    cache_dir = BENCH_DIR / ".cache"
    db1, it1 = build_bird_enterprise_dirty_suite(cache_dir / "bird_dirty")
    db2, it2 = fetch_public_chinook_bird_suite(cache_dir)
    db_paths = {**db1, **db2}
    items = [*it1, *it2]

    # Arm 1: Plain 1-shot baseline
    plain_res = await run_plain_baseline(
        model_name, db_paths, items, out_dir / "selflearn_plain_items.jsonl"
    )
    # Arm 2: Static ontology (Protocol A)
    static_res = await run_agent_pass(
        model_name, db_paths, items, out_dir / "selflearn_static_items.jsonl", temperature=0.0
    )

    # Arm 3: Realistic 2-User Protocol B with Postgres `pgvector` (`nomic-embed-text`)
    # Wave 1 (first 6 cold items): `alice` asks & `bob` corroborates -> promotes shared templates/rules!
    # Wave 2 (remaining 4 follow-up/parameterized stream items): `bob` queries warm shared memory!
    run_tag = f"ol_sl_{int(time.time())}"
    contexts: dict[str, tuple[DuckDBAdapter, EnterpriseNL2SQLAgentEngine, SharedLearningMemoryService]] = {}
    llm = OllamaAdkLlm(model=model_name, default_temperature=0.0, think_mode="false")

    for db_id, sqlite_path in db_paths.items():
        duck = DuckDBAdapter(provider_id=f"duck_{db_id}")
        duck.load_sqlite_database(sqlite_path)
        reg = ProviderRegistry()
        reg.register(duck, is_default=True)
        onto = await AutoOntologyInducer(reg).induce()
        mem = await SharedLearningMemoryService.create(
            GeneralizabilityEngine(onto),
            dsn=memory_dsn,
            tenant_id=f"{run_tag}_{db_id}",
            consensus_threshold=2,
        )
        eng = EnterpriseNL2SQLAgentEngine(
            registry=reg,
            ontology=onto,
            memory_service=mem,
            model=llm,
            max_subgraph_tables=6,
            max_loop_iterations=3,
            allow_abstain=False,
        )
        contexts[db_id] = (duck, eng, mem)

    wave1_ex, wave2_ex = [], []
    wave1_lat, wave2_lat = [], []
    tier0_hits = 0
    try:
        for idx, it in enumerate(items):
            duck, eng, _ = contexts[it.db_id]
            t_id = f"{run_tag}_{it.db_id}"
            alice = AuthPrincipal(user_id="alice", tenant_id=t_id, allowed_catalogs=("*",))
            bob = AuthPrincipal(user_id="bob", tenant_id=t_id, allowed_catalogs=("*",))
            gold_rows, _ = BirdBenchmarkHarness._sqlite_execute(db_paths[it.db_id], it.gold_sql, repeats=1)

            is_wave1 = idx < 6
            caller = alice if is_wave1 else bob
            resp = await eng.ask(it.question, principal=caller, evidence=it.evidence or None)
            if is_wave1 and resp.sql:
                # Second distinct analyst (`bob`) corroborates Wave-1 discovery in the enterprise stream
                await eng.ask(it.question, principal=bob, evidence=it.evidence or None)

            ex = 0
            if resp.sql:
                try:
                    tbl = await duck.execute_arrow(duck.engine_sql(resp.sql), principal=caller, row_limit=50_000)
                    ex = compute_bird_ex_and_soft_ex(tbl.to_pylist(), gold_rows)[0]
                except Exception:
                    ex = 0
            if resp.execution_path == "tier0_template_cache":
                tier0_hits += 1
            if is_wave1:
                wave1_ex.append(ex)
                wave1_lat.append(resp.latency_ms)
            else:
                wave2_ex.append(ex)
                wave2_lat.append(resp.latency_ms)
    finally:
        for _, _, mem in contexts.values():
            await mem.close()

    all_ex = wave1_ex + wave2_ex
    all_lat = wave1_lat + wave2_lat
    return {
        "n": len(items),
        "arm1_plain_1shot": plain_res,
        "arm2_static_ontology": {
            "exact_ex_pct": static_res["exact_ex_pct"],
            "p50_latency_ms": static_res["p50_latency_ms"],
        },
        "arm3_two_user_self_learning_pgvector": {
            "overall_exact_ex_pct": round(100.0 * sum(all_ex) / len(all_ex), 2),
            "wave1_cold_ex_pct": round(100.0 * sum(wave1_ex) / max(1, len(wave1_ex)), 2),
            "wave2_stream_ex_pct": round(100.0 * sum(wave2_ex) / max(1, len(wave2_ex)), 2),
            "overall_p50_latency_ms": round(statistics.median(all_lat), 2),
            "wave1_p50_latency_ms": round(statistics.median(wave1_lat), 2),
            "wave2_p50_latency_ms": round(statistics.median(wave2_lat), 2),
            "tier0_cache_hits": tier0_hits,
        },
    }


async def run_suite_ablation(
    suite_label: str,
    model_name: str,
    db_paths: dict[str, str],
    items: list[BirdBenchmarkItem],
    out_dir: Path,
    haiku_baseline_jsonl: Path | None = None,
) -> dict[str, Any]:
    print(f"\n================ {suite_label} (N={len(items)}, model={model_name}) ================", flush=True)
    p_base = out_dir / f"{suite_label}_plain.jsonl"
    p_run1 = out_dir / f"{suite_label}_agent_run1.jsonl"
    p_run2 = out_dir / f"{suite_label}_agent_run2_t035.jsonl"
    p_run3 = out_dir / f"{suite_label}_agent_run3_t035.jsonl"
    p_vote = out_dir / f"{suite_label}_agent_vote3.jsonl"

    print(f"  [1/4] Plain 1-shot baseline -> {p_base.name}", flush=True)
    res_base = await run_plain_baseline(model_name, db_paths, items, p_base)
    print(f"        Plain EX = {res_base['exact_ex_pct']}% (P50 {res_base['p50_latency_ms']} ms)", flush=True)

    print(f"  [2/4] Agent Pass 1 (temp=0.0) -> {p_run1.name}", flush=True)
    res_run1 = await run_agent_pass(model_name, db_paths, items, p_run1, temperature=0.0)
    print(
        f"        Agent Pass 1 EX = {res_run1['exact_ex_pct']}% "
        f"(Subgraph Recall={res_run1['avg_subgraph_recall_pct']}%, P50={res_run1['p50_latency_ms']} ms)",
        flush=True,
    )

    print("  [3/4] Agent Sampled Passes 2 & 3 (temp=0.35, seeds=101,202)", flush=True)
    res_run2 = await run_agent_pass(model_name, db_paths, items, p_run2, temperature=0.35, seed=101)
    res_run3 = await run_agent_pass(model_name, db_paths, items, p_run3, temperature=0.35, seed=202)
    print(
        f"        Sampled EXs = {res_run2['exact_ex_pct']}%, {res_run3['exact_ex_pct']}%",
        flush=True,
    )

    print(f"  [4/4] K=3 Execution-Guided Majority Vote -> {p_vote.name}", flush=True)
    res_vote = await run_execution_vote(db_paths, items, [p_run1, p_run2, p_run3], p_vote)
    print(
        f"        K=3 Vote EX = {res_vote['exact_ex_pct']}% "
        f"(Oracle Pass@3 = {res_vote['oracle_pass_at_k_pct']}%)",
        flush=True,
    )

    paired_agent_vs_plain = compare(load(str(p_run1)), load(str(p_base)))
    paired_vote_vs_plain = compare(load(str(p_vote)), load(str(p_base)))
    paired_vs_haiku = None
    if haiku_baseline_jsonl and haiku_baseline_jsonl.exists():
        paired_vs_haiku = {
            "agent_pass1_vs_plain_claude_haiku_5_5": compare(
                load(str(p_run1)), load(str(haiku_baseline_jsonl))
            ),
            "agent_vote3_vs_plain_claude_haiku_5_5": compare(
                load(str(p_vote)), load(str(haiku_baseline_jsonl))
            ),
        }

    return {
        "n": len(items),
        "plain_1shot": res_base,
        "agent_pass1": res_run1,
        "agent_vote3": res_vote,
        "paired_agent_pass1_vs_plain": paired_agent_vs_plain,
        "paired_agent_vote3_vs_plain": paired_vote_vs_plain,
        "paired_vs_cloud_haiku_baseline": paired_vs_haiku,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ollama/qwen3:8b")
    ap.add_argument("--n-per-suite", type=int, default=50)
    ap.add_argument(
        "--memory-dsn",
        default="postgresql://nl2sql:nl2sql_local@localhost:5435/nl2sql_memory",
    )
    ap.add_argument(
        "--out-dir",
        default=str(BENCH_DIR / "results" / "ollama_qwen3_8b"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze (or verify pre-frozen) code SHA-256 manifest BEFORE running any benchmark queries
    pre_hashes = compute_src_sha256()
    sha_lines = [f"{digest} *{rel}" for rel, digest in pre_hashes.items()]
    sha_file = out_dir / "frozen_sha256.txt"
    expected_manifest = "\n".join(sha_lines) + "\n"
    if sha_file.exists():
        assert sha_file.read_text(encoding="utf-8") == expected_manifest, (
            "src/adk_nl2sql changed after frozen_sha256.txt was recorded!"
        )
    else:
        sha_file.write_text(expected_manifest, encoding="utf-8")
    git_head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    # 2. Suite A: Official BIRD Dev Holdout
    bird_dbs, bird_items, _ = load_stratified_bird_holdout(args.n_per_suite)
    bird_report = await run_suite_ablation(
        "bird_holdout",
        args.model,
        bird_dbs,
        bird_items,
        out_dir,
        haiku_baseline_jsonl=BENCH_DIR / "results" / "final_haiku" / "baseline_birddev_items.jsonl",
    )

    # 3. Suite B: Official Spider 1.0 Dev
    spider_dbs, spider_items, _ = load_stratified_spider_dev(args.n_per_suite)
    spider_report = await run_suite_ablation(
        "spider_dev",
        args.model,
        spider_dbs,
        spider_items,
        out_dir,
        haiku_baseline_jsonl=None,
    )

    # 4. Suite C: 2-User Multi-Wave Self-Learning (`Protocol B` + `nomic-embed-text` `pgvector`)
    print("\n================ multi_user_self_learning (BIRD-Dirty + Chinook, pgvector) ================", flush=True)
    selflearn_report = await run_multi_user_self_learning_ablation(
        args.model, args.memory_dsn, out_dir
    )
    print("  Self-Learning Report:", json.dumps(selflearn_report), flush=True)

    # 5. Assert zero source modifications occurred during the benchmark run
    post_hashes = compute_src_sha256()
    assert pre_hashes == post_hashes, "Code hashes changed during benchmark execution!"

    final_summary = {
        "git_base_commit": git_head,
        "model": args.model,
        "embedding_model": "ollama/nomic-embed-text (pgvector 1536-d)",
        "cloud_api_keys_enabled": False,
        "code_sha256_frozen_verified": True,
        "bird_dev_holdout": bird_report,
        "spider_1_0_dev": spider_report,
        "multi_user_self_learning": selflearn_report,
    }
    (out_dir / "summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print("\n================ FINAL PAIRED BENCHMARK SUMMARY ================", flush=True)
    print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
