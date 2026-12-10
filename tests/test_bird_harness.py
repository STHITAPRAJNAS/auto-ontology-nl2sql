"""Unit tests for the Official BIRD / Spider Evaluation Harness and SQLite PK/FK Loader."""

from __future__ import annotations

from pathlib import Path

import pytest
from demo_suites import build_bird_enterprise_dirty_suite
from fake_llm import OntologyAwareDeterministicLlm

from adk_nl2sql.evaluation import (
    BirdBenchmarkHarness,
    compute_bird_ex_and_soft_ex,
    compute_bird_r_ves_reward,
    compute_subgraph_recall,
)


def test_bird_metrics_ex_rves_and_subgraph_recall() -> None:
    # Exact tuple set match (order-independent, float precision normalized)
    ex, soft = compute_bird_ex_and_soft_ex(
        [{"a": "Alameda", "rate": 0.33333333}],
        [{"col1": "Alameda", "col2": 0.3333}],
    )
    assert ex == 1
    assert soft == 1

    # Soft subset match when LLM adds an extra label column alongside exact requested column
    ex2, soft2 = compute_bird_ex_and_soft_ex(
        [{"artist_id": 90, "artist_name": "Iron Maiden"}],
        [{"Name": "Iron Maiden"}],
    )
    assert ex2 == 0
    assert soft2 == 1

    # R-VES piecewise check
    assert compute_bird_r_ves_reward(1, gold_time_ms=10.0, pred_time_ms=4.0) == 1.25
    assert compute_bird_r_ves_reward(1, gold_time_ms=10.0, pred_time_ms=8.0) == 1.00
    assert compute_bird_r_ves_reward(0, gold_time_ms=10.0, pred_time_ms=2.0) == 0.0

    # Subgraph recall ignores CTE aliases and matches physical tables
    recall = compute_subgraph_recall(
        "WITH cte AS (SELECT * FROM frpm) SELECT * FROM cte JOIN schools ON cte.id = schools.id",
        ["main.schools", "main.frpm", "main.satscores"],
    )
    assert recall == 1.0


@pytest.mark.asyncio
async def test_bird_sqlite_loader_and_harness_end_to_end(tmp_path: Path) -> None:
    db_paths, items = build_bird_enterprise_dirty_suite(tmp_path)
    # Run finance subset on deterministic offline model to verify harness plumbing & SQLite PK/FK load
    finance_items = [it for it in items if it.db_id == "bird_finance"][:2]
    harness = BirdBenchmarkHarness(
        db_paths,
        model=OntologyAwareDeterministicLlm(),
    )
    summary = await harness.evaluate(finance_items, protocol="protocol_b_self_learning")
    assert summary.total_questions == 2
    assert summary.avg_subgraph_recall_pct >= 50.0


# Review 23 X5: Protocol B's per-database engines (and their memory pools) are closed.
@pytest.mark.asyncio
async def test_protocol_b_closes_its_engines(tmp_path: Path, monkeypatch) -> None:
    from adk_nl2sql.agents.runtime import EnterpriseNL2SQLAgentEngine

    closed = []
    orig = EnterpriseNL2SQLAgentEngine.close

    async def spy(self):
        closed.append(self)
        await orig(self)
    monkeypatch.setattr(EnterpriseNL2SQLAgentEngine, "close", spy)
    db_paths, items = build_bird_enterprise_dirty_suite(tmp_path)
    picked = [next(it for it in items if it.db_id == db) for db in sorted({it.db_id for it in items})[:2]]
    await BirdBenchmarkHarness(db_paths, model=OntologyAwareDeterministicLlm()).evaluate(
        picked, protocol="protocol_b_self_learning")
    assert len(closed) == 2
