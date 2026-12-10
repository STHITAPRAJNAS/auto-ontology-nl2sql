"""Official BIRD / Spider 2.0-Lite Evaluation Harness (EX, R-VES, Recall@K, Static vs Self-Learning)."""

from __future__ import annotations

import asyncio
import datetime
import decimal
import json
import math
import os
import sqlite3
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import sqlglot
import sqlglot.expressions as exp
from google.adk.models.base_llm import BaseLlm

from ..adapters import DuckDBAdapter, ProviderRegistry
from ..agents import EnterpriseNL2SQLAgentEngine
from ..learning import GeneralizabilityEngine, SharedLearningMemoryService
from ..models import AuthPrincipal
from ..ontology import AutoOntologyInducer


@dataclass(frozen=True)
class BirdBenchmarkItem:
    question_id: int | str
    db_id: str
    question: str
    gold_sql: str
    evidence: str = ""
    difficulty: Literal["simple", "moderate", "challenging"] = "moderate"


@dataclass
class BirdItemResult:
    question_id: int | str
    db_id: str
    difficulty: str
    question: str
    predicted_sql: str
    gold_sql: str
    execution_path: str
    exact_ex: int
    soft_subset_ex: int
    r_ves: float
    subgraph_recall: float
    iterations_used: int
    latency_ms: float
    newly_shared_count: int = 0
    applied_shared_count: int = 0
    error: str | None = None


@dataclass
class BirdSuiteSummary:
    protocol: Literal["protocol_a_static", "protocol_b_self_learning"]
    model_name: str
    total_questions: int
    exact_ex_pct: float
    soft_subset_ex_pct: float
    r_ves_score: float
    avg_subgraph_recall_pct: float
    mean_latency_ms: float
    p50_latency_ms: float
    avg_iterations: float
    tier0_cache_hits: int
    ex_by_difficulty: dict[str, float] = field(default_factory=dict)
    first_half_ex_pct: float = 0.0
    second_half_ex_pct: float = 0.0
    first_half_mean_latency_ms: float = 0.0
    second_half_mean_latency_ms: float = 0.0
    items: list[BirdItemResult] = field(default_factory=list)

    def to_dict(self, include_items: bool = True) -> dict[str, Any]:
        payload = asdict(self)
        if not include_items:
            payload.pop("items", None)
        return payload


# ---------------------------------------------------------------------------
# Official BIRD Normalization, EX, R-VES & Subgraph Recall Scorers
# ---------------------------------------------------------------------------


def normalize_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int,)):
        return val
    if isinstance(val, (float, decimal.Decimal)):
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return str(fval)
        if fval.is_integer():
            return int(fval)
        return round(fval, 4)
    if isinstance(val, (datetime.date, datetime.datetime)):
        return val.isoformat()
    sval = str(val).strip()
    # Canonicalize numeric strings when comparing SQLite/DuckDB outputs
    try:
        fval = float(sval)
        if not math.isnan(fval) and not math.isinf(fval):
            # Only coerce if purely numeric literal
            if sval.replace(".", "", 1).replace("-", "", 1).isdigit():
                return int(fval) if fval.is_integer() else round(fval, 4)
    except ValueError:
        pass
    return sval


def normalize_rows_to_tuples(rows: Sequence[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [tuple(normalize_cell(v) for v in r.values()) for r in rows]


def compute_bird_ex_and_soft_ex(
    pred_rows: Sequence[dict[str, Any]],
    gold_rows: Sequence[dict[str, Any]],
) -> tuple[int, int]:
    """
    Computes:
      1. `exact_ex`: Official BIRD `evaluation.py` `set(pred_tuples) == set(gold_tuples)`.
      2. `soft_subset_ex`: `1` if `exact_ex == 1` OR if `gold_tuples` matches any ordered column
         projection of `pred_tuples` (handles cases where an LLM adds an informative label column).
    """
    pred_tuples = normalize_rows_to_tuples(pred_rows)
    gold_tuples = normalize_rows_to_tuples(gold_rows)

    if set(pred_tuples) == set(gold_tuples):
        return 1, 1

    if not pred_tuples or not gold_tuples:
        return 0, 0

    # Check column permutation / subset projection when row counts match
    gold_width = len(gold_tuples[0])
    pred_width = len(pred_tuples[0])
    gold_set = set(gold_tuples)

    if pred_width >= gold_width and gold_width <= 4 and pred_width <= 6:
        from itertools import permutations

        for col_idxs in permutations(range(pred_width), gold_width):
            projected = {tuple(row[i] for i in col_idxs) for row in pred_tuples}
            if projected == gold_set:
                return 0, 1

    return 0, 0


def compute_bird_r_ves_reward(exact_ex: int, gold_time_ms: float, pred_time_ms: float) -> float:
    """Official BIRD Reward-based Valid Efficiency Score (R-VES) piecewise reward."""
    if exact_ex == 0:
        return 0.0
    ratio = max(1e-6, gold_time_ms) / max(1e-6, pred_time_ms)
    if ratio >= 2.0:
        return 1.25
    if ratio >= 1.0:
        return 1.00
    if ratio >= 0.5:
        return 0.75
    if ratio >= 0.25:
        return 0.50
    return 0.25


def compute_subgraph_recall(gold_sql: str, retrieved_assets: Sequence[str]) -> float:
    """Measures fraction of ground-truth physical tables in `gold_sql` retrieved by Ontology PPR."""
    try:
        ast = sqlglot.parse_one(gold_sql, read="sqlite")
    except Exception:
        try:
            ast = sqlglot.parse_one(gold_sql)
        except Exception:
            return 1.0

    # Not an access rule; access checks must use ast_linter.physical_tables.
    cte_names = {
        (c.alias_or_name or "").lower() for c in ast.find_all(exp.CTE) if c.alias_or_name
    }
    gold_tables = {
        t.name.lower()
        for t in ast.find_all(exp.Table)
        if t.name and t.name.lower() not in cte_names
    }
    if not gold_tables:
        return 1.0
    retrieved_short = {a.split(".")[-1].lower() for a in retrieved_assets}
    return round(len(gold_tables & retrieved_short) / len(gold_tables), 4)


# ---------------------------------------------------------------------------
# BIRD / Spider Evaluation Runner (Protocol A Static & Protocol B Continual)
# ---------------------------------------------------------------------------


class BirdBenchmarkHarness:
    """
    Runs official BIRD / Spider SQLite & DuckDB benchmarks against `EnterpriseNL2SQLAgentEngine`
    under:
      - `protocol="protocol_a_static"`: Fresh `SharedLearningMemoryService` per question (strict
        zero-cross-question leaderboard protocol).
      - `protocol="protocol_b_self_learning"`: Persistent `SharedLearningMemoryService` across the
        question stream (zero gold-SQL leakage; learns strictly from execution verification,
        fan-out guardrails, value sketch recovery, and template abstraction!).
    """

    def __init__(
        self,
        db_sqlite_paths: dict[str, str | Path],
        *,
        model: str | BaseLlm = "auto",
        max_subgraph_tables: int = 8,
        max_loop_iterations: int = 3,
        item_timeout_s: float = 180.0,
        progress_jsonl: str | Path | None = None,
        engine_opts: dict[str, Any] | None = None,
        memory_dsn: str | None = None,
    ) -> None:
        # Protocol B only: persist learnings through adk-memory-platform (Postgres + pgvector).
        self._memory_dsn = memory_dsn
        self._engine_opts = dict(engine_opts or {})
        self._item_timeout_s = item_timeout_s
        self._progress_jsonl = str(progress_jsonl) if progress_jsonl else None
        self._db_paths = {k: str(v) for k, v in db_sqlite_paths.items()}
        self._model = model
        self._max_subgraph_tables = max_subgraph_tables
        self._max_loop_iterations = max_loop_iterations

    async def evaluate(
        self,
        items: Sequence[BirdBenchmarkItem],
        *,
        protocol: Literal["protocol_a_static", "protocol_b_self_learning"] = "protocol_a_static",
    ) -> BirdSuiteSummary:
        # Pre-induce Auto-Ontology once per database (DDL + statistical column sketches ONLY;
        # zero test gold SQL is ever exposed to the ontology!)
        db_contexts: dict[str, tuple[DuckDBAdapter, ProviderRegistry, Any]] = {}
        for db_id in sorted({it.db_id for it in items}):
            sqlite_path = self._db_paths[db_id]
            duck = DuckDBAdapter(provider_id=f"duck_{db_id}")
            duck.load_sqlite_database(sqlite_path)
            reg = ProviderRegistry()
            reg.register(duck, is_default=True)
            onto = await AutoOntologyInducer(reg).induce()
            db_contexts[db_id] = (duck, reg, onto)

        # In Protocol B, maintain one persistent engine per database across the stream
        persistent_engines: dict[str, EnterpriseNL2SQLAgentEngine] = {}
        run_tag = os.urandom(4).hex()  # fresh tenant per run and database: no carry-over between runs or DBs
        if protocol == "protocol_b_self_learning":
            for db_id, (_, reg, onto) in db_contexts.items():
                memory = None
                if self._memory_dsn:
                    memory = SharedLearningMemoryService.create_with_composite_platform(
                        GeneralizabilityEngine(onto), dsn=self._memory_dsn, tenant_id=f"bird_{run_tag}_{db_id}"
                    )
                    await memory.hydrate()
                persistent_engines[db_id] = EnterpriseNL2SQLAgentEngine(
                    registry=reg,
                    ontology=onto,
                    memory_service=memory,
                    model=self._model,
                    max_loop_iterations=self._max_loop_iterations,
                    **self._engine_opts,
                    max_subgraph_tables=self._max_subgraph_tables,
                )

        try:
            principal = AuthPrincipal(user_id="bench_analyst", tenant_id="bird_eval_tenant", allowed_catalogs=("*",))
            results: list[BirdItemResult] = []
            resolved_model_label = str(self._model)

            for idx, item in enumerate(items):
                duck, reg, onto = db_contexts[item.db_id]
                if self._memory_dsn and protocol == "protocol_b_self_learning":
                    principal = AuthPrincipal(user_id="bench_analyst", tenant_id=f"bird_{run_tag}_{item.db_id}",
                                              allowed_catalogs=("*",))
                if protocol == "protocol_a_static":
                    # Fresh isolated engine & memory per question (disable Tier-0 cross-item cache)
                    engine = EnterpriseNL2SQLAgentEngine(
                        registry=reg,
                        ontology=onto,
                        model=self._model,
                        max_loop_iterations=self._max_loop_iterations,
                        **self._engine_opts,
                        max_subgraph_tables=self._max_subgraph_tables,
                    )
                    disable_cache = True
                else:
                    engine = persistent_engines[item.db_id]
                    disable_cache = False

                resolved_model_label = (
                    engine._model if isinstance(engine._model, str) else engine._model.model
                )

                # Gold runs on the original SQLite file, as in official BIRD/Spider evaluation.py
                # (transpiling gold to DuckDB changed semantics, e.g. integer division).
                try:
                    gold_rows, gold_median_ms = self._sqlite_execute(self._db_paths[item.db_id], item.gold_sql)
                except Exception as exc:
                    results.append(
                        BirdItemResult(
                            question_id=item.question_id, db_id=item.db_id, difficulty=item.difficulty,
                            question=item.question, predicted_sql="", gold_sql=item.gold_sql,
                            execution_path="gold_failed", exact_ex=0, soft_subset_ex=0, r_ves=0.0,
                            subgraph_recall=0.0, iterations_used=0, latency_ms=0.0,
                            newly_shared_count=0, applied_shared_count=0, error=f"Gold SQL failed: {exc}",
                        )
                    )
                    continue

                # Run Agent Turn
                err_str: str | None = None
                try:
                    resp = await asyncio.wait_for(
                        engine.ask(
                            item.question,
                            principal=principal,
                            session_id=f"bench_{protocol}_{item.db_id}_{idx}",
                            evidence=item.evidence or None,
                            disable_tier0_cache=disable_cache,
                        ),
                        timeout=self._item_timeout_s,
                    )
                    pred_sql = resp.sql
                    exec_path = resp.execution_path
                    iters = resp.iterations_used
                    lat_ms = resp.latency_ms
                    prov_assets = resp.provenance_assets
                    newly_shared = len(resp.newly_shared_learnings)
                    applied_shared = len(resp.applied_shared_learnings)
                except Exception as exc:
                    pred_sql = ""
                    exec_path = "error"
                    iters = 1
                    lat_ms = 0.0
                    prov_assets = []
                    newly_shared = 0
                    applied_shared = 0
                    err_str = str(exc)

                pred_rows: list[dict[str, Any]] = []
                pred_median_ms = 9999.0
                pred_ok = False
                if pred_sql:
                    try:
                        pred_rows, pred_median_ms = await self._timed_execute(duck, pred_sql, principal)
                        pred_ok = True
                    except Exception as exc:
                        err_str = err_str or f"Predicted SQL execution failed: {exc}"

                # No SQL / failed SQL is wrong even when gold returns zero rows (empty == empty).
                exact_ex, soft_ex = (
                    compute_bird_ex_and_soft_ex(pred_rows, gold_rows) if pred_ok else (0, 0)
                )
                r_ves = compute_bird_r_ves_reward(exact_ex, gold_median_ms, pred_median_ms)
                recall = compute_subgraph_recall(item.gold_sql, prov_assets)

                results.append(
                    BirdItemResult(
                        question_id=item.question_id,
                        db_id=item.db_id,
                        difficulty=item.difficulty,
                        question=item.question,
                        predicted_sql=pred_sql,
                        gold_sql=item.gold_sql,
                        execution_path=exec_path,
                        exact_ex=exact_ex,
                        soft_subset_ex=soft_ex,
                        r_ves=r_ves,
                        subgraph_recall=recall,
                        iterations_used=iters,
                        latency_ms=lat_ms,
                        newly_shared_count=newly_shared,
                        applied_shared_count=applied_shared,
                        error=err_str,
                    )
                )

                if self._progress_jsonl:
                    with open(self._progress_jsonl, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"protocol": protocol, **asdict(results[-1])}, default=str) + "\n")

            return self._summarize(protocol, resolved_model_label, results)
        finally:  # Protocol B's per-database memory pools
            for engine in persistent_engines.values():
                await engine.close()

    @staticmethod
    def _sqlite_execute(db_path: str, sql: str, repeats: int = 3) -> tuple[list[dict[str, Any]], float]:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        try:
            cur = conn.execute(sql)
            cols = [d[0] for d in cur.description or []]
            rows = [dict(zip(cols, r, strict=False)) for r in cur.fetchall()]
            timings: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                conn.execute(sql).fetchall()
                timings.append((time.perf_counter() - t0) * 1000.0)
        finally:
            conn.close()
        return rows, statistics.median(timings)

    @staticmethod
    async def _timed_execute(
        duck: DuckDBAdapter, sql: str, principal: AuthPrincipal, repeats: int = 3
    ) -> tuple[list[dict[str, Any]], float]:
        # Warmup + capture rows
        sql = duck.engine_sql(sql)  # adapters run engine text unchanged
        tbl = await duck.execute_arrow(sql, principal=principal, row_limit=50_000)
        rows = tbl.to_pylist()
        timings: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            await duck.execute_arrow(sql, principal=principal, row_limit=50_000)
            timings.append((time.perf_counter() - t0) * 1000.0)
        return rows, statistics.median(timings)

    @staticmethod
    def _summarize(
        protocol: Literal["protocol_a_static", "protocol_b_self_learning"],
        model_name: str,
        results: list[BirdItemResult],
    ) -> BirdSuiteSummary:
        n = max(1, len(results))
        exact_pct = round(100.0 * sum(r.exact_ex for r in results) / n, 2)
        soft_pct = round(100.0 * sum(r.soft_subset_ex for r in results) / n, 2)
        r_ves_pct = round(100.0 * sum(r.r_ves for r in results) / n, 2)
        recall_pct = round(100.0 * sum(r.subgraph_recall for r in results) / n, 2)
        latencies = [r.latency_ms for r in results]
        mean_lat = round(statistics.mean(latencies), 2) if latencies else 0.0
        p50_lat = round(statistics.median(latencies), 2) if latencies else 0.0
        avg_iters = round(statistics.mean(r.iterations_used for r in results), 2) if results else 0.0
        tier0_hits = sum(1 for r in results if r.execution_path == "tier0_template_cache")

        by_diff_buckets: dict[str, list[int]] = defaultdict(list)
        for r in results:
            by_diff_buckets[r.difficulty].append(r.exact_ex)
        ex_by_diff = {
            diff: round(100.0 * sum(vals) / len(vals), 2)
            for diff, vals in sorted(by_diff_buckets.items())
        }

        mid = max(1, len(results) // 2)
        first_half = results[:mid]
        second_half = results[mid:] or first_half

        return BirdSuiteSummary(
            protocol=protocol,
            model_name=model_name,
            total_questions=len(results),
            exact_ex_pct=exact_pct,
            soft_subset_ex_pct=soft_pct,
            r_ves_score=r_ves_pct,
            avg_subgraph_recall_pct=recall_pct,
            mean_latency_ms=mean_lat,
            p50_latency_ms=p50_lat,
            avg_iterations=avg_iters,
            tier0_cache_hits=tier0_hits,
            ex_by_difficulty=ex_by_diff,
            first_half_ex_pct=round(
                100.0 * sum(r.exact_ex for r in first_half) / max(1, len(first_half)), 2
            ),
            second_half_ex_pct=round(
                100.0 * sum(r.exact_ex for r in second_half) / max(1, len(second_half)), 2
            ),
            first_half_mean_latency_ms=round(
                statistics.mean(r.latency_ms for r in first_half), 2
            )
            if first_half
            else 0.0,
            second_half_mean_latency_ms=round(
                statistics.mean(r.latency_ms for r in second_half), 2
            )
            if second_half
            else 0.0,
            items=results,
        )


# ---------------------------------------------------------------------------
# Dataset Loader: official BIRD JSON
# ---------------------------------------------------------------------------


def load_bird_json_directory(
    json_path: str | Path,
    databases_root: str | Path,
    limit: int | None = None,
) -> tuple[dict[str, str], list[BirdBenchmarkItem]]:
    """Loads official BIRD `mini_dev_sqlite.json` / `dev.json` and maps `.sqlite` files."""
    text = Path(json_path).read_text(encoding="utf-8")
    raw_items = (
        [json.loads(line) for line in text.splitlines() if line.strip()]
        if str(json_path).endswith(".jsonl")
        else json.loads(text)
    )
    db_root = Path(databases_root)
    # Keep only questions whose database is present locally (partial downloads).
    raw_items = [
        e for e in raw_items
        if (db_root / str(e["db_id"]) / f"{e['db_id']}.sqlite").exists()
        or (db_root / f"{e['db_id']}.sqlite").exists()
    ]
    if limit is not None:
        raw_items = raw_items[:limit]

    db_paths: dict[str, str] = {}
    items: list[BirdBenchmarkItem] = []

    for idx, entry in enumerate(raw_items):
        db_id = str(entry["db_id"])
        if db_id not in db_paths:
            candidate = db_root / db_id / f"{db_id}.sqlite"
            if not candidate.exists():
                alt = db_root / f"{db_id}.sqlite"
                candidate = alt
            db_paths[db_id] = str(candidate)

        diff = str(entry.get("difficulty") or "moderate").lower()
        if diff not in ("simple", "moderate", "challenging"):
            diff = "moderate"

        items.append(
            BirdBenchmarkItem(
                question_id=entry.get("question_id", idx),
                db_id=db_id,
                question=str(entry["question"]),
                gold_sql=str(entry.get("SQL") or entry.get("query") or ""),
                evidence=str(entry.get("evidence") or ""),
                difficulty=diff,  # type: ignore[arg-type]
            )
        )
    return db_paths, items



# ---------------------------------------------------------------------------
# Low-Cost Gemini Flash-Lite / Flash Model Auto-Discovery
# ---------------------------------------------------------------------------


def discover_cheapest_gemini_model(preferred: str | None = None) -> str:
    """
    Loads Gemini credentials from `.env`, `GOOGLE_API_KEY`, `GEMINI_API_KEY`, `KEY_FILE`, or
    `~/.secrets/gemini` (never printing keys!) and picks the lowest-cost available Gemini
    Flash-Lite / Flash model.
    """
    from dotenv import load_dotenv

    # Load from project `.env` or current working directory `.env` if present
    project_root = Path(__file__).resolve().parents[3]
    load_dotenv(project_root / ".env", override=False)
    load_dotenv(override=False)

    # Claude: ANTHROPIC_API_KEY, or ANTHROPIC_KEY_FILE pointing at a file holding the key.
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_KEY_FILE"):
        akey = Path(os.environ["ANTHROPIC_KEY_FILE"]).expanduser()
        if akey.is_file():
            os.environ["ANTHROPIC_API_KEY"] = akey.read_text(encoding="utf-8").strip()

    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("KEY_FILE"):
        key_path = Path(os.environ["KEY_FILE"]).expanduser()
        if key_path.exists():
            os.environ["GOOGLE_API_KEY"] = key_path.read_text(encoding="utf-8").strip()

    # Also check common local developer secret file `~/.secrets/google` or `~/.secrets/gemini`
    if not os.environ.get("GOOGLE_API_KEY"):
        for candidate in (
            Path.home() / ".secrets" / "google",
            Path.home() / ".secrets" / "gemini",
            Path.home() / ".gemini" / "api_key",
        ):
            if candidate.exists() and candidate.is_file():
                val = candidate.read_text(encoding="utf-8").strip()
                if val:
                    os.environ["GOOGLE_API_KEY"] = val
                    break

    if preferred and preferred != "auto":
        return preferred

    from google import genai

    client = genai.Client()
    available: list[str] = []
    for m in client.models.list():
        name = (m.name or "").replace("models/", "")
        actions = [str(a) for a in (getattr(m, "supported_actions", None) or [])]
        if actions and "generateContent" not in " ".join(actions):
            continue
        if "gemini" in name.lower() and not any(
            skip in name.lower() for skip in ("embedding", "imagen", "veo", "tts", "audio", "vision")
        ):
            available.append(name)

    # Sort available flash-lite models newest version first (e.g. gemini-3.8/3.5-flash-lite),
    # and verify with a 1-token ping so deprecated aliases for new keys are skipped automatically!
    flash_lite_candidates = sorted(
        [c for c in available if "flash-lite" in c and "tts" not in c and "live" not in c],
        reverse=True,
    )
    flash_candidates = sorted(
        [c for c in available if "flash" in c and "flash-lite" not in c and "tts" not in c and "live" not in c],
        reverse=True,
    )
    ordered_candidates = [*flash_lite_candidates, *flash_candidates, *available]

    for cand in ordered_candidates:
        try:
            client.models.generate_content(model=cand, contents="ping")
            return cand
        except Exception:
            continue

    return "gemini-3.5-flash-lite"
