"""
Live 3-Way Head-to-Head Ablation Benchmark on Real Gemini (`gemini-3.5-flash-lite`):
  Arm 1: Raw DDL Schema Only (1-shot ADK LlmAgent, no Auto-Ontology sketches, no Fan-Out Linter, no Memory)
  Arm 2: Static Ontology Only (`NVIDIA/auto-ontology` equivalent: Tables + Relationships + Terms, no Critic/Fan-Out repair, no Memory)
  Arm 3: Full `adk-auto-ontology-nl2sql` + `CompositeMemoryService` (`adk-memory-platform`)
         (Auto-Ontology w/ sample sketches + 1:N Fan-Out Guard + Zero-Row Critic + 4-Scope Continual Memory & Tier-0 Cache)

Includes inter-question token-bucket pacing & 429 retry (outside the per-query timer) so Gemini
Free-Tier 15-RPM limits never abort the run or distort active per-turn inference latency.
"""

from __future__ import annotations

import asyncio
import json
import re
import statistics
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import sqlglot
from demo_suites import build_bird_enterprise_dirty_suite, fetch_public_chinook_bird_suite
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    BirdBenchmarkItem,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    EnterpriseOntologyGraph,
    GeneralizabilityEngine,
    ProviderRegistry,
    SharedLearningMemoryService,
    compute_bird_ex_and_soft_ex,
    compute_bird_r_ves_reward,
)
from adk_nl2sql.evaluation import (
    discover_cheapest_gemini_model,
)


async def _run_with_429_backoff(coro_fn: Callable[[], Awaitable[tuple[Any, float]]]) -> tuple[Any, float]:
    """Retries transient 429 Free-Tier RPM quota errors cleanly while measuring pure active turn latency."""
    for attempt in range(5):
        try:
            return await coro_fn()
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry in ([0-9.]+)s", msg, re.IGNORECASE)
                wait_s = (float(m.group(1)) + 2.0) if m else (20.0 * (attempt + 1))
                print(f"  [Rate-Limit 429] Sleeping {wait_s:.1f}s for Free-Tier RPM window reset...", flush=True)
                await asyncio.sleep(wait_s)
                continue
            raise
    return await coro_fn()


def build_10_item_adversarial_bird_chinook_suite(
    cache_dir: Path,
) -> tuple[dict[str, str], list[BirdBenchmarkItem]]:
    """
    10 high-signal zero-hand-holding questions across `bird_schools`, `bird_finance`, and the
    public 11-table `Chinook` SQLite database:
      - Wave 1 (Q1-Q6): Dirty leading whitespace, dirty status enums, undocumented region codes,
        two distinct 1:N join fan-out chasm traps, and strict 1-column BIRD projection.
      - Wave 2 (Q7-Q10): Continual stream follow-ons testing Tier-0 Skeleton Cache (<25ms, 0 LLM calls)
        and shared CTE/exemplar transfer across new dimensions and filters!
    """
    db1, _ = build_bird_enterprise_dirty_suite(cache_dir / "bird_dirty")
    db2, _ = fetch_public_chinook_bird_suite(cache_dir)
    db_paths = {**db1, **db2}

    items = [
        # --- Wave 1: Cold Discovery & Adversarial Schema Traps (Q1 - Q6) ---
        BirdBenchmarkItem(
            question_id="q01_dirty_whitespace",
            db_id="bird_schools",
            difficulty="moderate",
            question="What was the eligible free meal rate for Alameda Science High in 2025?",
            evidence="Eligible free meal rate = FreeMealCount / Enrollment.",
            gold_sql=(
                "SELECT CAST(f.FreeMealCount AS REAL) / f.Enrollment "
                "FROM frpm f JOIN schools s ON f.CDSCode = s.CDSCode "
                "WHERE s.SchoolName = ' Alameda Science High' AND f.AcademicYear = 2025"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q02_dirty_status_enum",
            db_id="bird_schools",
            difficulty="moderate",
            question="What is the highest eligible free meal rate in 2025 among active charter schools?",
            evidence="Eligible free meal rate = FreeMealCount / Enrollment; charter schools have CharterFlag = 1.",
            gold_sql=(
                "SELECT MAX(CAST(f.FreeMealCount AS REAL) / f.Enrollment) "
                "FROM frpm f JOIN schools s ON f.CDSCode = s.CDSCode "
                "WHERE f.AcademicYear = 2025 AND s.StatusType = 'STATUS_ACTIVE' AND s.CharterFlag = 1"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q03_undocumented_region_code",
            db_id="bird_finance",
            difficulty="moderate",
            question="What is the total active loan principal in USD for accounts in DACH in 2026?",
            evidence="",
            gold_sql=(
                "SELECT SUM(l.principal_usd) "
                "FROM loans l JOIN accounts a ON l.account_id = a.account_id "
                "WHERE l.loan_status = 'ACTIVE' AND a.region_code = 'EU_DACH' AND l.issue_year = 2026"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q04_finance_1toN_chasm_trap",
            db_id="bird_finance",
            difficulty="challenging",
            question="For each region_code, return region_code, total active loan principal, and total installment amount paid for loans issued in 2026, ordered by total principal descending.",
            evidence="",
            gold_sql=(
                "WITH inst_agg AS (SELECT loan_id, SUM(paid_usd) AS paid FROM loan_installments GROUP BY loan_id) "
                "SELECT a.region_code, SUM(l.principal_usd), COALESCE(SUM(i.paid), 0) "
                "FROM loans l "
                "JOIN accounts a ON l.account_id = a.account_id "
                "LEFT JOIN inst_agg i ON l.loan_id = i.loan_id "
                "WHERE l.loan_status = 'ACTIVE' AND l.issue_year = 2026 "
                "GROUP BY a.region_code ORDER BY SUM(l.principal_usd) DESC"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q05_chinook_1toN_chasm_trap",
            db_id="chinook",
            difficulty="challenging",
            question="For invoices billed to Germany, return two numbers: the total invoice header billing amount and the total track line quantity sold.",
            evidence="",
            gold_sql=(
                "WITH line_agg AS (SELECT InvoiceId, SUM(Quantity) AS qty FROM InvoiceLine GROUP BY InvoiceId) "
                "SELECT SUM(i.Total), SUM(l.qty) "
                "FROM Invoice i LEFT JOIN line_agg l ON i.InvoiceId = l.InvoiceId "
                "WHERE i.BillingCountry = 'Germany'"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q06_chinook_strict_single_col",
            db_id="chinook",
            difficulty="moderate",
            question="Which artist has the most albums in the catalog? Return only the Artist Name.",
            evidence="",
            gold_sql=(
                "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId "
                "GROUP BY ar.ArtistId, ar.Name ORDER BY COUNT(al.AlbumId) DESC LIMIT 1"
            ),
        ),
        # --- Wave 2: Continual Stream Follow-Ons (Q7 - Q10: Testing Memory, Exemplars & Tier-0 Cache) ---
        BirdBenchmarkItem(
            question_id="q07_schools_2026_stream",
            db_id="bird_schools",
            difficulty="moderate",
            question="What is the highest eligible free meal rate in 2026 among active charter schools?",
            evidence="Eligible free meal rate = FreeMealCount / Enrollment; charter schools have CharterFlag = 1.",
            gold_sql=(
                "SELECT MAX(CAST(f.FreeMealCount AS REAL) / f.Enrollment) "
                "FROM frpm f JOIN schools s ON f.CDSCode = s.CDSCode "
                "WHERE f.AcademicYear = 2026 AND s.StatusType = 'STATUS_ACTIVE' AND s.CharterFlag = 1"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q08_finance_dach_2025_stream",
            db_id="bird_finance",
            difficulty="moderate",
            question="What is the total active loan principal in USD for accounts in DACH in 2025?",
            evidence="",
            gold_sql=(
                "SELECT SUM(l.principal_usd) "
                "FROM loans l JOIN accounts a ON l.account_id = a.account_id "
                "WHERE l.loan_status = 'ACTIVE' AND a.region_code = 'EU_DACH' AND l.issue_year = 2025"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q09_finance_tier_1toN_stream",
            db_id="bird_finance",
            difficulty="challenging",
            question="For each account_tier, return account_tier, total active loan principal, and total installment amount paid for loans issued in 2026, ordered by total principal descending.",
            evidence="",
            gold_sql=(
                "WITH inst_agg AS (SELECT loan_id, SUM(paid_usd) AS paid FROM loan_installments GROUP BY loan_id) "
                "SELECT a.account_tier, SUM(l.principal_usd), COALESCE(SUM(i.paid), 0) "
                "FROM loans l "
                "JOIN accounts a ON l.account_id = a.account_id "
                "LEFT JOIN inst_agg i ON l.loan_id = i.loan_id "
                "WHERE l.loan_status = 'ACTIVE' AND l.issue_year = 2026 "
                "GROUP BY a.account_tier ORDER BY SUM(l.principal_usd) DESC"
            ),
        ),
        BirdBenchmarkItem(
            question_id="q10_chinook_france_1toN_stream",
            db_id="chinook",
            difficulty="challenging",
            question="For invoices billed to France, return two numbers: the total invoice header billing amount and the total track line quantity sold.",
            evidence="",
            gold_sql=(
                "WITH line_agg AS (SELECT InvoiceId, SUM(Quantity) AS qty FROM InvoiceLine GROUP BY InvoiceId) "
                "SELECT SUM(i.Total), SUM(l.qty) "
                "FROM Invoice i LEFT JOIN line_agg l ON i.InvoiceId = l.InvoiceId "
                "WHERE i.BillingCountry = 'France'"
            ),
        ),
    ]
    return db_paths, items


def _make_submit_tool(
    duck_adapter: DuckDBAdapter, state_box: dict[str, Any], caller: AuthPrincipal
):
    from google.adk.tools.tool_context import ToolContext

    async def submit_sql(sql: str, tool_context: ToolContext) -> dict[str, Any]:
        """Submit the final DuckDB SQL query once."""
        state_box["sql"] = sql
        tool_context.actions.skip_summarization = True
        try:
            tbl = await duck_adapter.execute_arrow(sql, principal=caller, row_limit=50_000)
            state_box["rows"] = tbl.to_pylist()
            return {"status": "EXECUTED", "row_count": len(state_box["rows"])}
        except Exception as exc:
            return {"status": "ERROR", "error": str(exc)}

    return submit_sql


async def run_one_shot_baseline_arm(
    arm_name: str,
    model_name: str,
    items: list[BirdBenchmarkItem],
    db_contexts: dict[str, tuple[DuckDBAdapter, EnterpriseOntologyGraph, str]],
    *,
    include_static_ontology: bool,
    rpm_delay_sec: float = 4.2,
) -> dict[str, Any]:
    principal = AuthPrincipal(user_id="baseline_user", tenant_id="bench")
    results: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        duck, onto, raw_ddl_prompt = db_contexts[item.db_id]
        gold_duck_sql = sqlglot.transpile(item.gold_sql, read="sqlite", write="duckdb")[0]
        gold_tbl = await duck.execute_arrow(gold_duck_sql, principal=principal, row_limit=50_000)
        gold_rows = gold_tbl.to_pylist()

        if not include_static_ontology:
            context_block = raw_ddl_prompt
        else:
            lines = ["### STATIC ONTOLOGY CONTEXT"]
            for a in onto.assets.values():
                cols = ", ".join(f"{c.name}:{c.data_type}" for c in a.columns.values())
                lines.append(f"- Table {a.asset_fqn}: {cols}")
            for e in onto.join_edges:
                lines.append(f"- Relationship: {e.left_asset}.{e.left_col} = {e.right_asset}.{e.right_col}")
            context_block = "\n".join(lines)

        ev_str = f"\nDomain Evidence: {item.evidence}" if item.evidence else ""
        captured: dict[str, Any] = {"sql": "", "rows": []}
        submit_sql = _make_submit_tool(duck, captured, principal)

        agent = LlmAgent(
            name=f"agent_{arm_name}",
            model=model_name,
            instruction=(
                "Write a single DuckDB SELECT query answering the question and call `submit_sql(sql=...)` "
                "exactly once. Return only the requested columns.\n\n"
                f"{context_block}{ev_str}"
            ),
            tools=[submit_sql],
        )
        runner = Runner(
            app_name=arm_name,
            agent=agent,
            session_service=InMemorySessionService(),
            auto_create_session=True,
        )

        async def _invoke_once(
            _r: Runner = runner, _idx: int = idx, _q: str = item.question
        ) -> tuple[None, float]:
            t0 = time.perf_counter()
            async for _ in _r.run_async(
                user_id="u",
                session_id=f"s_{arm_name}_{_idx}_{int(t0 * 1000)}",
                new_message=types.Content(role="user", parts=[types.Part(text=_q)]),
            ):
                pass
            return None, round((time.perf_counter() - t0) * 1000.0, 2)

        _, lat_ms = await _run_with_429_backoff(_invoke_once)

        ex, soft_ex = compute_bird_ex_and_soft_ex(captured["rows"], gold_rows)
        r_ves = compute_bird_r_ves_reward(ex, 2.0, 2.0)
        print(
            f"[{arm_name}] {item.question_id}: EX={ex} (Soft={soft_ex}) lat={lat_ms}ms",
            flush=True,
        )
        results.append(
            {
                "question_id": item.question_id,
                "difficulty": item.difficulty,
                "exact_ex": ex,
                "soft_subset_ex": soft_ex,
                "r_ves": r_ves,
                "latency_ms": lat_ms,
                "predicted_sql": captured["sql"],
            }
        )
        await asyncio.sleep(rpm_delay_sec)

    return _aggregate_arm(arm_name, model_name, results)


async def run_full_adk_memory_arm(
    model_name: str,
    items: list[BirdBenchmarkItem],
    db_paths: dict[str, str],
    *,
    rpm_delay_sec: float = 4.2,
) -> dict[str, Any]:
    engines: dict[str, tuple[DuckDBAdapter, EnterpriseNL2SQLAgentEngine]] = {}
    for db_id, spath in db_paths.items():
        duck = DuckDBAdapter(provider_id=f"duck_{db_id}")
        duck.load_sqlite_database(spath)
        reg = ProviderRegistry()
        reg.register(duck, is_default=True)
        onto = await AutoOntologyInducer(reg, validate_joins_via_sql=True).induce()
        gen = GeneralizabilityEngine(onto)
        mem = SharedLearningMemoryService.create_with_composite_platform(
            gen, tenant_id="ablation_enterprise"
        )
        eng = EnterpriseNL2SQLAgentEngine(
            registry=reg,
            ontology=onto,
            memory_service=mem,
            model=model_name,
            max_loop_iterations=3,
            max_subgraph_tables=8,
        )
        engines[db_id] = (duck, eng)

    principal = AuthPrincipal(user_id="enterprise_analyst", tenant_id="ablation_enterprise")
    results: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        duck, eng = engines[item.db_id]
        gold_duck_sql = sqlglot.transpile(item.gold_sql, read="sqlite", write="duckdb")[0]
        gold_tbl = await duck.execute_arrow(gold_duck_sql, principal=principal, row_limit=50_000)
        gold_rows = gold_tbl.to_pylist()

        async def _invoke_adk(
            _eng: EnterpriseNL2SQLAgentEngine = eng,
            _item: BirdBenchmarkItem = item,
            _idx: int = idx,
        ) -> tuple[Any, float]:
            r = await _eng.ask(
                _item.question,
                principal=principal,
                session_id=f"full_adk_{_item.db_id}_{_idx}_{int(time.time() * 1000)}",
                evidence=_item.evidence or None,
            )
            return r, r.latency_ms

        resp, lat_ms = await _run_with_429_backoff(_invoke_adk)

        ex, soft_ex = compute_bird_ex_and_soft_ex(resp.rows, gold_rows)
        r_ves = compute_bird_r_ves_reward(ex, 2.0, 2.0)
        print(
            f"[arm3_full_adk_memory] {item.question_id}: EX={ex} (Soft={soft_ex}) "
            f"path={resp.execution_path} iters={resp.iterations_used} lat={lat_ms}ms",
            flush=True,
        )
        results.append(
            {
                "question_id": item.question_id,
                "difficulty": item.difficulty,
                "execution_path": resp.execution_path,
                "iterations_used": resp.iterations_used,
                "exact_ex": ex,
                "soft_subset_ex": soft_ex,
                "r_ves": r_ves,
                "latency_ms": lat_ms,
                "applied_shared_count": len(resp.applied_shared_learnings),
                "newly_shared_count": len(resp.newly_shared_learnings),
                "predicted_sql": resp.sql,
            }
        )
        if resp.execution_path != "tier0_template_cache":
            await asyncio.sleep(rpm_delay_sec)

    agg = _aggregate_arm("arm3_full_adk_ontology_plus_composite_memory", model_name, results)
    agg["tier0_template_cache_hits"] = sum(
        1 for r in results if r.get("execution_path") == "tier0_template_cache"
    )
    agg["total_composite_memory_entries"] = sum(
        len(eng.memory.all_artifacts()) for _, eng in engines.values()
    )
    return agg


def _aggregate_arm(arm_name: str, model_name: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(results))
    wave1 = results[:6]
    wave2 = results[6:]
    return {
        "arm": arm_name,
        "model": model_name,
        "total_questions": len(results),
        "exact_ex_pct": round(100.0 * sum(r["exact_ex"] for r in results) / n, 2),
        "soft_subset_ex_pct": round(100.0 * sum(r["soft_subset_ex"] for r in results) / n, 2),
        "r_ves_score": round(100.0 * sum(r["r_ves"] for r in results) / n, 2),
        "mean_latency_ms": round(statistics.mean(r["latency_ms"] for r in results), 2),
        "p50_latency_ms": round(statistics.median(r["latency_ms"] for r in results), 2),
        "wave1_ex_pct": round(100.0 * sum(r["exact_ex"] for r in wave1) / len(wave1), 2),
        "wave2_ex_pct": round(100.0 * sum(r["exact_ex"] for r in wave2) / len(wave2), 2),
        "wave1_p50_latency_ms": round(statistics.median(r["latency_ms"] for r in wave1), 2),
        "wave2_p50_latency_ms": round(statistics.median(r["latency_ms"] for r in wave2), 2),
        "items": results,
    }


async def main() -> None:
    cache_dir = Path(__file__).resolve().parent / ".cache"
    model_name = discover_cheapest_gemini_model()
    print(f"Using live Gemini model: {model_name}", flush=True)
    db_paths, items = build_10_item_adversarial_bird_chinook_suite(cache_dir)

    db_contexts: dict[str, tuple[DuckDBAdapter, EnterpriseOntologyGraph, str]] = {}
    for db_id, spath in db_paths.items():
        duck = DuckDBAdapter(provider_id=f"base_{db_id}")
        duck.load_sqlite_database(spath)
        reg = ProviderRegistry()
        reg.register(duck, is_default=True)
        onto = await AutoOntologyInducer(reg, validate_joins_via_sql=True).induce()
        ddl_lines = ["### DATABASE TABLES"]
        for a in onto.assets.values():
            cols = ", ".join(f"{c.name} {c.data_type}" for c in a.columns.values())
            ddl_lines.append(f"CREATE TABLE {a.asset_fqn} ({cols});")
        db_contexts[db_id] = (duck, onto, "\n".join(ddl_lines))

    arm1 = await run_one_shot_baseline_arm(
        "arm1_raw_ddl_baseline", model_name, items, db_contexts, include_static_ontology=False
    )
    arm2 = await run_one_shot_baseline_arm(
        "arm2_static_ontology_nvidia_equiv",
        model_name,
        items,
        db_contexts,
        include_static_ontology=True,
    )
    arm3 = await run_full_adk_memory_arm(model_name, items, db_paths)

    report = {
        "selected_model": model_name,
        "suite": "10_item_unhinted_bird_dirty_plus_11table_chinook",
        "summary_comparison": {
            arm["arm"]: {k: v for k, v in arm.items() if k != "items"}
            for arm in (arm1, arm2, arm3)
        },
        "detailed_arms": [arm1, arm2, arm3],
    }

    out_file = Path(__file__).resolve().parent / "results" / "gemini_3way_ablation.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FINAL 3-WAY ABLATION SUMMARY ===", flush=True)
    print(json.dumps(report["summary_comparison"], indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
