# `adk-auto-ontology-nl2sql`

An enterprise **Auto-Ontology, Multi-Provider, Self-Learning NL2SQL Platform** built natively on **Google Agent Development Kit (`google-adk >= 2.15`)** using ADK's zero-deprecation Graph `Workflow` (`Workflow`, `START`, `@node`, `LlmAgent`, `BaseMemoryService`).

Engineered to surpass **Databricks AI/BI Genie** and **Snowflake Cortex Analyst** across catalog scale, `1:N` join-grain accuracy, cross-cloud federation, sub-25ms cached latency, and safe automatic cross-user / cross-engine learning.

---

## Documentation

* **[Plain-English Guide: How Everything Works](./docs/how_it_works_plain_english.md)** — Clear, jargon-free walkthrough of the 3-layer system, double-counting protection, memory sharing scopes, multi-DB adapters, and live Gemini ablation results.
* **[Detailed Design & Interactive User Guide (HTML)](./docs/design_and_user_guide.html)** — Self-contained interactive explorer (open in any browser) covering the 3-Plane SVG topology, clickable ADK `2.15` `Workflow` node inspector, `1:N` fan-out AST guardrail simulator, 5-provider adapter matrix, 4-scope self-learning mechanics, BIRD/Chinook benchmark guide, and SDK/REST recipes.
* **[Documentation Index](./docs/README.md)**
* **[Session Handoff](./HANDOFF.md)**

---

## Architecture at a Glance

```text
PLANE 1: AUTO-ONTOLOGY INDUCTION (Offline / Event-Driven)
  Catalog DDL + Lineage + QUERY_HISTORY ASTs + Column Sketches + SQL Join Probes
        │
        ▼
  4-Tier EnterpriseOntologyGraph (Certified 1.2x | Verified 1.0x | Draft 0.75x)
  [PhysicalAssetNode] <-> [JoinEdge (1:1/N:1/1:N/M:N)] <-> [CanonicalMetric] <-> [BusinessConcept]
        │
        ▼
PLANE 2: GOOGLE ADK 2.15 GRAPH WORKFLOW (Online Low-Latency Runtime)
  START ──► tier0_and_context_grounder (@node, ~2.5 ms, 0 LLM calls)
               ├─ tier0_hit  ──► tier0_responder (~22.8 ms total, 0 LLM calls!)
               └─ synthesize ──► sql_generator (LlmAgent: execute_verified_sql | abstain_unanswerable)
                                    │  • before_model_callback: Dialect + Pruned PPR Subgraph + Memory
                                    │  • before_tool_callback : 1:N Fan-Out Linter + RBAC + EXPLAIN Cost
                                    ▼
                                 semantic_execution_critic (@node, <2 ms)
                                    ├─ repair   ──► sql_generator (0-row sketch value hint / AST fix)
                                    └─ verified ──► learning_publisher (@node)
        │
        ▼
PLANE 3: SHARABLE SELF-LEARNING & FLYWHEEL
  GeneralizabilityEngine (`sqlglot.diff` + PII Scrubber + Portable AST De-Identification)
        ├─ PRIVATE_USER      (user:{tenant}:{uid} — PII / personal slice isolation)
        ├─ TENANT_CANDIDATE  (quarantined until k >= 2 consensus OR Shadow Eval Gate passes)
        ├─ TENANT_SHARED     (domain:{tenant}:shared — verified 1:N CTE rules, value aliases, templates)
        └─ PORTABLE_PLAYBOOK (global:portable_playbooks — schema-free __TBL_1__ AST patterns)
```

---

## Core Capabilities

| Capability | Module | Highlights |
| :--- | :--- | :--- |
| **Auto-Ontology & SQL Join Prober** | `adk_nl2sql.ontology` | Mines DDL, lineage, `QUERY_HISTORY` ASTs, and column sketches; runs bounded SQL join probes to prune `0`-overlap homonym keys; prunes 84+ tables in **`2.12 ms`** via certification-weighted Personalized PageRank + Steiner trees. |
| **Deterministic `1:N` Fan-Out Linter** | `ast_linter.py` | Blocks DDL/DML, unauthorized catalogs (`AuthPrincipal`), missing mandatory filters (`is_deleted = FALSE`), and unaggregated `SUM`/`AVG` joins across `1:N` or `M:N` edges (`JOIN_FANOUT_TRAP`) in `<1 ms`. |
| **Hexagonal Multi-Provider Adapters** | `adk_nl2sql.adapters` | `DatabricksUnityAdapter` (UC Metric Views YAML bi-sync + OBO Statement API), `SnowflakeCortexAdapter` (Cortex `semantic_model.yaml` bi-sync + micro-partition check), `PostgresRlsAdapter` (`QUALIFY` lowering + `NOBYPASSRLS`), `DuckDBAdapter` (zero-copy Arrow + `.sqlite` loader), and `OsiSemanticInterchangeAdapter`. |
| **Cross-Cloud Federation** | `federated.py` | Joins tables across **Databricks + Snowflake + PostgreSQL** in a single query via concurrent `asyncio.gather` pushdowns and zero-copy PyArrow materialization in DuckDB. |
| **4-Scope Sharable Memory & Flywheel** | `adk_nl2sql.learning` | Native ADK `2.15` `SharedLearningMemoryService(BaseMemoryService)` (with optional `agentic-composite-memory` bridge), `<25 ms` Tier-0 slot-masked template cache, lineage-guided schema-drift AST auto-healing, and zero-label DPO / retriever pair export. |
| **Official BIRD / Spider Eval Harness** | `adk_nl2sql.evaluation` | Evaluates `EX`, `Soft Subset EX`, piecewise `R-VES`, and `Subgraph Recall@K` (`96.88%` on 16-item BIRD + 11-table Chinook suite) across **Protocol A (Static)** and **Protocol B (Continual Self-Learning)**. |

---

## Installation

```bash
# Windows (PowerShell)
uv venv .venv-win --python 3.12
uv pip install --python .venv-win\Scripts\python.exe -e ".[dev]"

# macOS / Linux
uv venv .venv-mac --python 3.12
uv pip install --python .venv-mac/bin/python -e ".[dev]"
```

---

## Quickstart

### 1. Python SDK

```python
import asyncio
from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DuckDBAdapter,
    EnterpriseNL2SQLAgentEngine,
    ProviderRegistry,
)

async def main() -> None:
    duck = DuckDBAdapter(provider_id="lakehouse_local")
    duck.execute_ddl(
        """
        CREATE TABLE dim_customers (customer_id INT, name VARCHAR, region_code VARCHAR);
        INSERT INTO dim_customers VALUES (1, 'Acme', 'EU_MEA'), (2, 'Stripe', 'NA');
        CREATE TABLE fact_orders (order_id INT, customer_id INT, order_date DATE, net_amount DOUBLE);
        INSERT INTO fact_orders VALUES (101, 1, '2026-03-10', 120000.0), (102, 2, '2026-04-15', 250000.0);
        """
    )

    registry = ProviderRegistry()
    registry.register(duck, is_default=True)

    ontology = await AutoOntologyInducer(registry).induce()
    engine = EnterpriseNL2SQLAgentEngine(registry=registry, ontology=ontology)

    resp = await engine.ask(
        "What was net revenue in EMEA in 2026?",
        principal=AuthPrincipal(user_id="alice", tenant_id="enterprise_alpha"),
    )
    print(resp.execution_path, resp.latency_ms, resp.sql, resp.rows)

asyncio.run(main())
```

### 2. CLI & FastAPI Server

```bash
# Run self-contained demo
adk-nl2sql demo

# Launch FastAPI REST server (/health, /v1/ask, /v1/teach, /v1/ontology/summary, /v1/ontology/osi, /v1/memory/shared)
adk-nl2sql serve --host 127.0.0.1 --port 8090
```

### 3. Tests & Benchmarks

```bash
# Run full test suite (10 suites) & ruff linter
pytest tests -v
ruff check src tests benchmarks

# Run 84-table multi-provider self-learning & latency benchmark
python benchmarks/run_enterprise_benchmark.py

# Run BIRD + 11-table Chinook benchmark with cheapest available Gemini Flash-Lite model
# (Set GOOGLE_API_KEY in .env or ~/.secrets/gemini first)
python benchmarks/bird_spider_harness.py --suite combined --model cheapest-gemini --protocol both --verbose-items
```

---

## Verified Benchmark Snapshot (`benchmarks/run_enterprise_benchmark.py`)

| Stage (84-Table Catalog -> `2.12 ms` PPR Prune) | Caller | Execution Path | Iterations | Latency | Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **1. Cold `1:N` Fan-Out Query** | `alice` | `tier2_self_repaired` | `2` | `157.2 ms` | Catches `JOIN_FANOUT_TRAP`, repairs via CTE, auto-shares 3 artifacts |
| **2. Warm New Dimension Query** | `bob` | `tier1_single_pass` | `1` | **`57.1 ms`** | Uses Alice's auto-shared CTE grain rule on 1st pass (**2.75× faster**) |
| **3. Cold `0`-Row Literal Repair** | `alice` | `tier2_self_repaired` | `2` | `68.2 ms` | Critic resolves `'DACH' -> 'EU_DACH'` via sketch & shares template |
| **4. Parameterized Skeleton Hit** | `bob` | `tier0_template_cache` | **`0`** | **`22.8 ms`** | Binds `"EMEA in 2025"` with **0 LLM calls** (**~7× faster**) |
| **5. Cross-Cloud Federation** | `alice` | `federated_multi_db` | `1` | `94.6 ms` | Concurrent PyArrow join across `databricks_lakehouse` + `snowflake_finance` |

### Live `gemini-flash-lite-latest` 3-Way Ablation (`benchmarks/run_gemini_3way_ablation.py`)

Measured live on **`gemini-flash-lite-latest`** across 10 zero-hinted adversarial BIRD dirty-schema (`bird_schools`, `bird_finance`) + public 11-table `Chinook` SQLite questions (leading whitespace `' Alameda Science High'`, undocumented `'STATUS_ACTIVE'` / `'EU_DACH'` enums, and two `1:N` chasm traps):

| Experimental Arm (`gemini-flash-lite-latest`) | Overall `EX` | `R-VES` | Wave 1 Cold `EX` | Wave 2 Stream `EX` | Overall P50 Latency | Wave 2 P50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Raw DDL Baseline (1-Shot)** | `20.0%` | `20.0` | `33.3%` | `0.0%` | `1,173.8 ms` | `1,147.7 ms` |
| **2. Static Ontology (`NVIDIA/auto-ontology` Equiv.)** | `10.0%` | `10.0` | `16.7%` | `0.0%` | `1,241.8 ms` | `1,200.6 ms` |
| **3. Full ADK 2.15 + Auto-Ontology + `CompositeMemoryService`** | **`90.0%`** | **`90.0`** | **`83.3%`** | **`100.0%`** | **`704.2 ms`** | **`26.8 ms`** *(3 Tier-0 hits)* |

---

## Repository Layout

```text
adk-auto-ontology-nl2sql/
├── docs/
│   ├── README.md                    # Documentation index
│   └── design_and_user_guide.html   # Interactive Detailed Design & User Guide
├── src/adk_nl2sql/
│   ├── adapters/                    # DataPlatformPort, Databricks, Snowflake, Postgres, DuckDB, Federation, OSI YAML
│   ├── ontology/                    # EnterpriseOntologyGraph (PPR/Steiner), AutoOntologyInducer, DeterministicSqlAstLinter
│   ├── learning/                    # GeneralizabilityEngine, SharedLearningMemoryService, SleepTimeFlywheel
│   ├── agents/                      # Google ADK 2.15 Graph Workflow engine & model router
│   ├── evaluation/                  # Official BIRD / Spider EX, R-VES & Subgraph Recall harness
│   ├── models.py                    # Strongly-typed domain & governance contracts
│   ├── security.py                  # ContextVar OBO AuthPrincipal & PII literal guard
│   ├── server.py                    # FastAPI REST microservice
│   └── cli.py                       # `adk-nl2sql` CLI entry point
├── benchmarks/                      # Multi-provider & BIRD/Chinook evaluation runners
└── tests/                           # 10 unit & end-to-end ADK integration test suites
```

---

## License

Apache-2.0
