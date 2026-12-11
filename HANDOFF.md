# Session Handoff — `adk-auto-ontology-nl2sql`

1. **Last Updated**: 2026-12-11 18:32 EST (`Windows`)
2. **Current Goal & Status**:
   - Native 100% local Ollama stack (`--model ollama/<model>` + `NL2SQL_EMBEDDING_PROVIDER=ollama` `nomic-embed-text` 1536-d `pgvector` embeddings), zero-cloud E2E verification, frozen-code paired public benchmarks (`BIRD Dev Holdout` + `Spider 1.0 Dev` + 2-user `pgvector` Self-Learning across `qwen3:8b` and `qwen2.5-coder:7b`), and isolated Linux Docker Compose tests (`827 / 827` passing tests across 28 suites, `ruff` 0 errors) verified and pushed to `main` (`https://github.com/STHITAPRAJNAS/auto-ontology-nl2sql`).
   - **New Capabilities, Bug Fixes & Empirical Benchmarks**:
     - **Native Ollama ADK Adapter & Neural `pgvector` Embedder**: Added `OllamaAdkLlm` (`src/adk_nl2sql/agents/ollama_llm.py`, routed via `ollama/<model>` in `src/adk_nl2sql/agents/model_router.py`) supporting native `tool_calls` (`qwen3:8b`), inline JSON / `<tool_call>` / fenced SQL extraction (`qwen2.5-coder:7b`), `<tool_response>` stop sequences, `keep_alive` VRAM pinning, and configurable `OLLAMA_THINK`, plus `OllamaNeuralEmbeddingAdapter` (`NL2SQL_EMBEDDING_PROVIDER=ollama`, L2-normalized + cosine-preserving zero-padded `nomic-embed-text` -> `vector(1536)` in `src/adk_nl2sql/learning/memory_service.py`).
     - **Backtick Canonicalization Fix in Critic**: Fixed `semantic_execution_critic` (`src/adk_nl2sql/agents/runtime.py`) to canonicalize verified SQL via `parse_statements(sql_executed, dialect)[0].sql()` instead of bare `sqlglot.transpile`, preventing crashes when models emit SQLite backticks (`` `First Date` ``) on DuckDB/Postgres dialects, and added an exploration-preview reminder note to `explore_data`.
     - **100% Local Zero-Cloud E2E Verification**: With all `GOOGLE_API_KEY` and `ANTHROPIC_*` env vars stripped, verified `nomic-embed-text` `pgvector` rank-1 zero-word-overlap retrieval, 2-user `ollama/qwen3:8b` consensus -> `tier0_template_cache` (`~9,640 ms` cold -> `37.96–42.46 ms` warm, `~240x` speedup, `0` LLM calls) + Postgres `FORCE ROW LEVEL SECURITY` isolation, and two-process `adk-nl2sql serve` `/v1/agent/chat` `DatabaseSessionService` restart.
     - **Frozen-Code Paired Public Benchmarks (RTX 3080 10 GB, `benchmarks/run_ollama_paired_benchmarks.py`)**:
       - `ollama/qwen3:8b`: `BIRD Dev Holdout` (`N=40`, 11 DBs) improved **`35.0%` Plain -> `47.5%` Pass 1 -> `50.0%` `K=3` Vote** (`8`W/`2`L, Pass@3 `57.5%`); `Spider 1.0 Dev` (`N=40`, 20 DBs) improved **`67.5%` -> `70.0%` -> `72.5%` `K=3` Vote** (`98.75%` subgraph recall).
       - `ollama/qwen2.5-coder:7b`: Stronger on pure 1-shot SQL (**`52.5%`** BIRD, **`77.5%`** Spider in `523 ms`), weaker inside multi-turn tool orchestration (`40.0%` BIRD Vote@3, `3`W/`8`L; `70.0%` Spider Vote@3).
       - Cross-Model Local Execution Vote (`qwen3:8b` + `qwen2.5-coder:7b`): **`52.5%` BIRD Vote@3** (**`65.0%` Pass@3**, vs Cloud `claude-haiku-5-5` `62.5%`: `3`W/`7`L, McNemar $p=0.344$) and **`75.0%` Spider Vote@3** (**`80.0%` Pass@3**).
       - 2-User `pgvector` Self-Learning (`N=16`, BIRD-Dirty + Chinook): Both local models climbed from **`56.25%` Plain 1-shot -> `75.0%` overall (`66.67%` Wave-1 cold -> `80.0%` Wave-2 warm)** with zero quota errors.
3. **Recent Changes**:
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/agents/ollama_llm.py`, `src/adk_nl2sql/agents/model_router.py`, `src/adk_nl2sql/agents/runtime.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/learning/memory_service.py`
   - `adk-auto-ontology-nl2sql/benchmarks/run_ollama_paired_benchmarks.py`, `benchmarks/run_raw_baseline.py`, `benchmarks/simulate_vote.py`
   - `adk-auto-ontology-nl2sql/tests/test_ollama_integration.py`, `tests/test_learning_fixes.py`
   - `adk-auto-ontology-nl2sql/README.md`
4. **Next Steps / Blockers**:
   - Optional: Add a single-shot (explore-disabled) fast mode for non-tool-trained coder models (`qwen2.5-coder:7b` / `XiYanSQL-QwenCoder-7B`) so they keep their strong 1-shot SQL accuracy while still benefiting from pruned ontology context and deterministic AST linter repair.
   - Live remote Databricks Unity Catalog and Snowflake SQL REST v2 verification when external cloud warehouse credentials are available.
