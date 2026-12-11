# Session Handoff — `adk-auto-ontology-nl2sql`

1. **Last Updated**: 2026-12-10 23:27 EST (`Windows`)
2. **Current Goal & Status**:
   - All realistic local real-setup E2E tests, unconstrained latest-dependency checks (`sqlglot 30.40.0`, `duckdb 2.0.1`, `google-adk 2.16.1`), and isolated Linux Docker Compose tests (`820 / 820` passing tests across 27 suites, `ruff` 0 errors) verified and pushed to `main` (`https://github.com/STHITAPRAJNAS/auto-ontology-nl2sql`).
   - **Real-Setup Fixes & Verifications Completed**:
     - **Real 1536-d Neural Embeddings in `pgvector`**: Added `GenaiMatryoshkaEmbeddingAdapter` (`NL2SQL_EMBEDDING_PROVIDER=gemini` / `gemini-embedding-001` with normalized 1536-d Matryoshka vectors and loud failure on missing credentials/unknown provider) in `src/adk_nl2sql/learning/memory_service.py`; verified rank-1 zero-word-overlap paraphrase retrieval in Docker `pgvector:pg16`.
     - **Multi-User Consensus Across Real LLM SQL Variance**: Added AST-scoped `equivalent_template_sql` (`_canonical_template_fingerprint`) in `src/adk_nl2sql/learning/memory_service.py` so independent LLM runs from distinct users corroborate `TENANT_CANDIDATE -> TENANT_SHARED` despite output-alias, single-scope table-alias, inner-join order, and commutative `=` / `AND` predicate ordering differences (without weakening anti-poisoning checks).
     - **`FORCE ROW LEVEL SECURITY` Profiling & Durable Steward Synonyms**: Updated `PostgresRlsAdapter.profile_columns` (`src/adk_nl2sql/adapters/postgres_adapter.py`) to run in a `READ ONLY` transaction under `SYSTEM_PRINCIPAL` (`app.user_id = 'system'`) while keeping values hidden from row-filtered callers, and persisted steward `add_value_synonym` through `GovernanceStore` (`src/adk_nl2sql/governance_store.py`, `src/adk_nl2sql/operations.py`) across restarts and ontology refreshes.
     - **Model Router & `N12` Hardening**: Updated `src/adk_nl2sql/agents/model_router.py` (`gemini-3.5-flash-lite` default replacing retired `gemini-2.5-flash` 404, plus `ANTHROPIC_KEY_FILE` `~` expansion in SDK & CLI) and closed the `N12` `_did_you_mean` visibility-before-fallback existence oracle in `src/adk_nl2sql/ontology/ast_linter.py`.
     - **Live 4-Stage Real-Setup E2E Verification (`0` mocks)**: Verified (1) 1536-d `gemini-embedding-001` `pgvector` retrieval, (2) stdio `adk-nl2sql mcp` OS subprocess + `mcp.ClientSession` driven by live `gemini-3.5-flash-lite` + steward role denial, (3) two-process `adk-nl2sql serve` hard restart with `DatabaseSessionService` (`postgresql+asyncpg://...`) preserving `/v1/agent/chat` history, and (4) 2-user `Protocol B` self-learning (`~1,955 ms` cold LLM -> `~94 ms` warm `tier0_template_cache`, `0` LLM calls) + `NOBYPASSRLS` cross-tenant isolation.
3. **Recent Changes**:
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/learning/memory_service.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/adapters/postgres_adapter.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/governance_store.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/operations.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/agents/model_router.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/cli.py`
   - `adk-auto-ontology-nl2sql/src/adk_nl2sql/ontology/ast_linter.py`
   - `adk-auto-ontology-nl2sql/README.md`
   - `adk-auto-ontology-nl2sql/tests/test_learning_fixes.py`, `tests/test_identifiers.py`, `tests/test_governance_postgres_integration.py`
4. **Next Steps / Blockers**:
   - External cloud credentials required for live remote Databricks Unity Catalog and Snowflake SQL REST v2 verification (plus implementing live Snowflake REST lineage/column profiling).
   - Align `OsiSemanticInterchangeAdapter` with the finalized Apache Ossie (incubating) YAML schema and benchmark 1,000+ table enterprise catalogs with a live LLM.
