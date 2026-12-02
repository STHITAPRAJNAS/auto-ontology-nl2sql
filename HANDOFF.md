# Session Handoff — `adk-auto-ontology-nl2sql`

1. **Last Updated**: 2026-12-02 12:15 EST (`Windows`)
2. **Current Goal & Status**:
   - Built, refactored, documented, **verified live on `gemini-flash-lite-latest`** (`10/10` pytest passing, `ruff` 0 errors), and published to [`https://github.com/STHITAPRAJNAS/auto-ontology-nl2sql`](https://github.com/STHITAPRAJNAS/auto-ontology-nl2sql).
   - **Live 3-Way Gemini Flash-Lite Benchmark Complete (`benchmarks/run_gemini_3way_ablation.py` -> `benchmarks/results/gemini_3way_ablation.json`)**:
     - **Arm 1 (`Raw DDL Baseline`)**: `20.0% EX` (`1,173.8 ms` P50).
     - **Arm 2 (`Static Ontology / NVIDIA-Equiv`)**: `10.0% EX` (`1,241.8 ms` P50 — tripped on dirty whitespace `' Alameda Science High'`, `'STATUS_ACTIVE'`, `'EU_DACH'`, and broken `SUM(DISTINCT i.Total)` on `1:N` Chinook invoices).
     - **Arm 3 (`Full ADK 2.15 + Auto-Ontology + CompositeMemoryService`)**: **`90.0% EX`** (`83.3%` Wave-1 cold -> **`100.0%` Wave-2 stream**, **`704.2 ms` overall P50** via `skip_summarization=True`, and **`26.8 ms` Wave-2 P50** — **44× faster** with 3 Tier-0 template hits and 12 `CompositeMemoryService` artifacts).
   - **Documentation & Interactive Explorer Complete**:
     - `docs/design_and_user_guide.html`: Self-contained dark/light interactive HTML Detailed Design & User Guide (3-Plane SVG diagram, clickable ADK `2.15` `Workflow` node inspector, `1:N` fan-out AST guardrail simulator, 5-provider adapter matrix, 4-scope self-learning mechanics, BIRD/Chinook benchmark guide, and copy-ready SDK/CLI/REST recipes).
     - `docs/how_it_works_plain_english.md`: Plain-English walkthrough of the Map (Auto-Ontology), Worker (ADK 2.15 Graph Workflow & `1:N` fan-out guard), 4-Scope Notebook (Memory + Tier-0 fast path), Federation, and live 3-way ablation results.
     - `docs/README.md`, clean root `README.md`, `LICENSE` (Apache-2.0), and `.env.example`.
   - **Tightened Native Architecture**:
     - Offline empirical SQL join-probe validation in `AutoOntologyInducer` (`sql_join_probed`, pruning `0`-overlap homonym keys).
     - `OntologyCertStatus` multipliers (`certified = 1.2x`, `verified = 1.0x`, `draft = 0.75x`, `deprecated = 0.0x`) wired directly into `EnterpriseOntologyGraph` NetworkX edge weights & PPR seed boosts, plus automatic `draft -> verified` promotion in `SleepTimeFlywheel`.
     - Zero-extra-roundtrip `abstain_unanswerable` semantic tool directly on `sql_generator` (`LlmAgent`), avoiding brittle lexical pre-gates while adding `0 ms` overhead on answerable queries.
     - Boundary OSI YAML/JSON interchange cleanly isolated in `adapters/osi_yaml_adapter.py` (`OsiSemanticInterchangeAdapter`).
   - **BIRD / Chinook Benchmark Harness Ready**:
     - Public 11-table `Chinook_Sqlite.sqlite` + `bird_schools.sqlite` & `bird_finance.sqlite` (`16` questions, achieving **`96.88%` Subgraph Recall@8** via `AutoOntologyInducer` + Personalized PageRank) and `discover_cheapest_gemini_model()`.
   - **Core Pillars Complete**:
     - **Hexagonal Multi-Provider Adapters**: `DatabricksUnityAdapter` (Unity Catalog Metric Views YAML bi-sync + Statement Execution API OBO), `SnowflakeCortexAdapter` (Cortex `semantic_model.yaml` bi-sync + micro-partition pruning check), `PostgresRlsAdapter` (`NOBYPASSRLS` + `QUALIFY` subquery lowering), `DuckDBAdapter` (zero-copy PyArrow OLAP), `OsiSemanticInterchangeAdapter` (Open Semantic Interchange YAML/JSON), and `FederatedQueryExecutor` (concurrent cross-cloud Arrow join).
     - **Auto-Ontology & Deterministic Grain Linter**: `AutoOntologyInducer` (DDL, lineage, `QUERY_HISTORY` ASTs, column sketches, SQL join-overlap probes, cross-provider shared keys), sub-3ms Personalized PageRank + Steiner join-path subgraph pruner (`EnterpriseOntologyGraph`), and `DeterministicSqlAstLinter` (`1:N` / `M:N` join fan-out trap & mandatory-filter guard).
     - **Automatic Sharable Learning & Flywheel**: `GeneralizabilityEngine` (`PRIVATE_USER` PII/slice isolation, `TENANT_SHARED` verified grain/value/template promotion, $k \ge 2$ consensus promotion, and schema-free `PORTABLE_PLAYBOOK` cross-engine AST sharing), Tier-0 `< 25 ms` skeleton template fast-path, and `SleepTimeFlywheel` (shadow eval regression gate, schema-drift AST auto-healer, and DPO/retriever dataset exporter).
3. **Recent Changes**:
   - `adk-auto-ontology-nl2sql/pyproject.toml`, `README.md`, `LICENSE`, `.env.example`, `.gitignore`
   - `adk-auto-ontology-nl2sql/docs/` (`design_and_user_guide.html`, `how_it_works_plain_english.md`, `README.md`)
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/models.py`, `security.py`, `server.py`, `cli.py`, `__init__.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/adapters/` (`base.py`, `duckdb_adapter.py`, `databricks_adapter.py`, `snowflake_adapter.py`, `postgres_adapter.py`, `federated.py`, `osi_yaml_adapter.py`)
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/ontology/` (`graph.py`, `auto_inducer.py`, `ast_linter.py`)
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/learning/` (`generalizability.py`, `memory_service.py`, `flywheel.py`)
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/agents/` (`runtime.py`, `model_router.py`)
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/evaluation/` (`bird_harness.py`)
   - `adk-auto-ontology-nl2sql/tests/` & `adk-auto-ontology-nl2sql/benchmarks/` (`run_enterprise_benchmark.py`, `run_bird_benchmark.py`, `run_gemini_3way_ablation.py`, `results/gemini_3way_ablation.json`)
4. **Next Steps / Blockers**:
   - On macOS, create `.venv-mac` (`uv venv .venv-mac --python 3.12 && uv pip install --python .venv-mac/bin/python -e ".[dev]"`); on Windows, use `.venv-win\Scripts\python.exe`.
   - Run full 500-question official BIRD Mini-Dev (`adk-nl2sql-bird --bird-json <mini_dev_sqlite.json> --bird-db-dir <dev_databases>`) on paid-tier Gemini Flash / Pro to benchmark against leaderboard SOTA.
   - Connect live Databricks (`workspace_url`, `warehouse_id`, OBO token) or Snowflake (`account_url`, External OAuth token) credentials, or attach `agentic_composite_memory.CompositeMemoryService` as `composite_bridge` on `SharedLearningMemoryService` for multi-app PostgreSQL/Neo4j persistence.
