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
| **Auto-Ontology & SQL Join Prober** | `adk_nl2sql.ontology` | Mines DDL, lineage, `QUERY_HISTORY` ASTs, and column sketches; runs bounded SQL join probes to prune `0`-overlap homonym keys; prunes 84+ tables in **`2.12 ms`** via certification-weighted Personalized PageRank plus shortest join paths between anchor tables (an approximation, not a minimum Steiner tree). |
| **Deterministic `1:N` Fan-Out Linter** | `ast_linter.py` | Blocks DDL/DML, unauthorized catalogs (`AuthPrincipal`), missing mandatory filters (`is_deleted = FALSE`), and unaggregated `SUM`/`AVG` joins across `1:N` or `M:N` edges (`JOIN_FANOUT_TRAP`) in `<1 ms`. |
| **Hexagonal Multi-Provider Adapters** | `adk_nl2sql.adapters` | `DatabricksUnityAdapter` (UC Metric Views YAML bi-sync + OBO Statement API), `SnowflakeCortexAdapter` (Cortex `semantic_model.yaml` bi-sync + micro-partition check), `PostgresRlsAdapter` (`QUALIFY` lowering + `NOBYPASSRLS`), `DuckDBAdapter` (zero-copy Arrow + `.sqlite` loader), and `OsiSemanticInterchangeAdapter`. |
| **Cross-Cloud Federation** | `federated.py` | Joins tables across **Databricks + Snowflake + PostgreSQL** in a single query via concurrent `asyncio.gather` pushdowns and zero-copy PyArrow materialization in DuckDB. |
| **4-Scope Sharable Memory & Flywheel** | `adk_nl2sql.learning` | Native ADK `2.15` `SharedLearningMemoryService(BaseMemoryService)` (with optional `agentic-composite-memory` bridge), `<25 ms` Tier-0 slot-masked template cache, lineage-guided schema-drift AST auto-healing, and zero-label DPO / retriever pair export. |
| **Official BIRD / Spider Eval Harness** | `adk_nl2sql.evaluation` | Evaluates `EX`, `Soft Subset EX`, piecewise `R-VES`, and `Subgraph Recall@K` (`96.88%` on 16-item BIRD + 11-table Chinook suite) across **Protocol A (Static)** and **Protocol B (Continual Self-Learning)**. |

**SQL dialect contract.** Glossary metrics and filters (`GET`/`POST /v1/glossary`, MCP, `describe_table`) are read and written in the deployment's dialect (the default provider's). The agent prompt and linter messages use the target provider's dialect. `GET /v1/ontology/osi` exports, and OSI import reads, sqlglot's default dialect; Wren MDL is read as ANSI. Storage keeps each fragment in its source dialect with a tag (`sql_dialect`, `mandatory_filters_dialect`); untagged legacy rows are sqlglot default. When the target dialect cannot express a fragment, the stored text is shown unchanged (in the prompt, labelled `/* <dialect> SQL */`).

**Table sources the linter allows.** Named tables, subqueries, `VALUES`, `UNNEST`, Snowflake `FLATTEN`, `GENERATOR`, `SPLIT_TO_TABLE` and `STRTOK_SPLIT_TO_TABLE` (under `LATERAL` or `TABLE(...)`), Databricks `LATERAL VIEW explode`/`posexplode`/`inline`/`json_tuple`/`stack`, and these table-free row functions when no argument holds a query or table: `generate_series`/`range`, Postgres `json[b]_array_elements[_text]`, `json[b]_each[_text]`, `regexp_split_to_table`, `string_to_table`, tsql `openjson`/`string_split`, DuckDB and SQLite `json_each`. Each named row function is allowed only in the dialect that has it built in (`_ROW_FUNCTION_NAMES_BY_DIALECT`). Every other table source is blocked in any `FROM`/`JOIN`/`LATERAL` position, including `query_table('t')`, Snowflake `TABLE('t')`, `TABLE($v)` and `TABLE(RESULT_SCAN(...))`, and Postgres `ROWS FROM`.

**Functions the linter allows.** Functions sqlglot types (the standard SQL and dialect functions) and a vetted list of untyped pure functions (`_SAFE_FUNCTIONS`, shared, and `_SAFE_FUNCTIONS_BY_DIALECT` in `ast_linter.py`; the DuckDB list includes the helpers sqlglot writes when a cross-provider join is rewritten into DuckDB). Any other function sqlglot cannot type is blocked anywhere in the query, because an untyped name can run SQL from a string (DuckDB `json_serialize_plan`, Postgres `ts_stat`) or read the catalog (`obj_description`, `to_regclass`). A refused one returns `FUNCTION_NOT_ALLOWED`. Add your own UDFs with `NL2SQL_ALLOWED_FUNCTIONS=fn1,fn2` (bare names). Known SQL-executing, file and catalog functions (`duckdb_*`, `pragma_*`, `read_*`, `SYSTEM$*`, `query_to_xml`, `GET_DDL`, `json_serialize_plan`, `ts_stat`, `ts_rewrite`, `query_table`, ...) stay blocked even if listed there; these return `WRITE_OPERATION_BLOCKED`. Casts are checked too, and a refused one returns `TYPE_NOT_ALLOWED`. Postgres gives every table a row type and resolves any type name it lacks through `search_path`, so `(NULL::geography).*` would list the columns of a table named `geography`. On Postgres (and untagged SQL) a cast is therefore allowed only to a Postgres built-in type (`_POSTGRES_TYPES`: `int`, `numeric(p,s)`, `text`, `timestamptz`, `interval day to second`, `jsonb`, `inet`, ranges, `int[]`, ...), judged as sqlglot writes the type in Postgres, because that is the text the engine runs: `CAST(x AS DOUBLE)` and `::string` run as `DOUBLE PRECISION` and `TEXT` and pass, while `geography`, `map` or `variant` stay as written and are refused. The same applies to a `JSON_OBJECT(.. RETURNING t)` target. List installed extension types with `NL2SQL_ALLOWED_TYPES=citext,hstore,ltree,geometry,geography,vector` (this also works on other dialects). Other dialects block only types sqlglot cannot type, except a few built-ins (DuckDB `varint`, tsql `hierarchyid`). Postgres `reg*` casts (`'t'::regclass`) are always blocked.

**What runs is what is checked.** Every execution (the assistant, `/v1/ask`, `explore_data`, `/v1/teach`, benchmarks, federation pushdowns and the DuckDB join) renders the SQL once into the text its engine runs (`DataPlatformPort.engine_sql`; a provider with a local DuckDB backing renders DuckDB). That text is checked again, re-read in the engine's dialect, and the adapter runs it unchanged: `execute_arrow` and `dry_run_and_estimate_cost` take engine text only: they refuse text that is not settled engine text, anything that fails the check, and any table the caller is not granted, so SQL built any other way (by hand, by string concatenation) still cannot read past the caller's grants. So a function sqlglot writes back as a cast (`J_S_O_N_CAST(x, t)` becomes `CAST(x AS t)`) is judged as the cast. Stored SQL (learnings, metrics, mandatory filters, benchmarks) is shown to restricted callers only if it passes both as stored and as rendered into the dialect it would run in (its tag; untagged SQL as Postgres).

**Postgres `search_path` (operators).** The built-in type list is safe only because `pg_catalog` is searched first, which is Postgres's default. Do not set a role, database or DSN `search_path` that lists `pg_catalog` after a schema holding tables (`search_path=sales, pg_catalog`): a table `sales.date` or `sales.json` would then answer a cast to `date` or `json`. An extension type in `NL2SQL_ALLOWED_TYPES` has the same limit: keep the extension's schema (for example `public` for `vector`) ahead of any schema that could hold a same-named table.

---

## Security model

The security boundary is the linter-guarded request path: `/v1/ask`, `/v1/agent/chat`, the
assistant (`chat`), MCP tools, `explore_data`, `/v1/teach` and benchmarks. Every statement on it
passes four layers, in this order:

1. **Linter grant check.** `DeterministicSqlAstLinter.lint` (`ontology/ast_linter.py`) refuses
   writes and unsafe functions, casts and table sources (see above), and checks every table against
   the caller's `AuthPrincipal` twice: as written, and as the stored name it matches. Access is
   deny-by-default.
2. **Prepare.** `FederatedQueryExecutor.prepare` (`adapters/federated.py`) runs `pin_sql`, which
   rewrites every matched reference to exactly the stored name (`ast_linter.pin_tables`: missing
   qualifiers added, extra ones dropped when they are the owner engine's own defaults), and `route`, which sends each table to the provider that
   owns it in the ontology.
3. **Render.** `DataPlatformPort.engine_sql` (`adapters/base.py`) renders the SQL once into the text
   the engine runs.
4. **Exact-key gate.** `DataPlatformPort.check_engine_sql` (`adapters/base.py`) re-reads that text.
   `execute_arrow`, `dry_run_and_estimate_cost` and `FederatedQueryExecutor.deny_unapproved_reads`
   call it. It refuses text that is not settled engine text, anything the rules refuse, any name
   that is not exactly a stored table key (whenever the ontology has tables), and any table the
   caller is not granted. The adapter then runs the text unchanged.

The invariant: **the engine runs exactly the table names that were judged.** No name is completed
by the engine's `search_path`, current database or current catalog. Internal jobs (harvest,
flywheel, ontology induction) run as `SYSTEM_PRINCIPAL` on stored names. The linter is defense in
depth, not a substitute for warehouse permissions: in production, also run each user's queries under
per-user warehouse grants or row-level security. What this model does not cover is listed in
[Known limits](#known-limits).

### Known limits

- **Direct library calls (N9/N10).** Library code that calls
  `FederatedQueryExecutor.execute_federated_sql` or an adapter's `execute_arrow` directly, without
  the linter, gets only the execution gate. An adapter that no engine has given its known tables (or
  any adapter when there is no ontology) judges each name as written, so a short name the engine
  completes from its session defaults can read a table that was never harvested.
- **Existence oracle (N11).** Under a one-part schema grant, a catalogued table in an ungranted
  catalog answers `RBAC_ACCESS_DENIED`, while a missing one answers `UNKNOWN_TABLE`. No rows or
  values are exposed, but the table's existence is.
- **Numeric literals for row-filtered users (P2).** Stored SQL (learnings, templates, benchmarks)
  holding a quoted literal is hidden from users with a row filter, but numeric literals are not
  treated as stored values; hiding every SQL with a number would hide nearly all SQL.
- **Shared across tenants (AC3; owner decision pending).** Glossary terms, metrics and value
  synonyms are shared across tenants by design.
- **Extra qualifiers must be the engine's own defaults.** A reference qualified more than the stored
  name matches it only when each extra qualifier is what the owner's engine completes the stored
  name with (`DataPlatformPort.default_qualifiers`): DuckDB's current database and schema, the
  Postgres DSN connection's current database and schema, the Snowflake adapter's configured
  `database`, the Databricks `default_catalog` (in local mode, the backing's schema), or the owner's
  own provider id as a routing prefix (`b.cust` for provider b's `cust`). Anything else
  (`staging.orders`, an attached `x.orders`, `otherdb.s.t`, another provider's id) is refused as
  `UNKNOWN_TABLE` with a did-you-mean hint. Where the adapter cannot know a default (the live
  Snowflake or Databricks schema; Postgres when its connection cannot be asked) the extra qualifier
  is refused, not dropped: name the table as the ontology lists it. Postgres reads its defaults once
  per adapter; a later change to the schemas `search_path` resolves to is not seen (see the
  short-stored-names limit).
- **Short stored names.** When an ontology is library-built (`upsert_asset`, OSI) or harvested in
  local mode, a stored name can have fewer parts than the engine's full name (`orders`, `U`). The
  engine then completes it from its session defaults (Postgres `search_path`, the Snowflake or
  Databricks current database/catalog and schema, DuckDB's current database). Store full names when
  those defaults can change.
- **Operator `USE` / `SET search_path` after a harvest.** Run on the engine's connection after the
  harvest, these change which table every bare stored name reads. Harvest and serve with the same
  session settings.
- **Attached DuckDB databases.** A DuckDB harvest reads only the current database: tables in
  `ATTACH`ed databases are not catalogued, so a reference to one is refused, and a setup that runs
  `USE <attached>` before the harvest gets a partial ontology without an error.
- **Reserved-word table names (availability only).** On Postgres, Snowflake and Databricks a bare
  stored name that is a reserved word (`order`, `select`) is written unquoted, so queries and value
  probes on it fail. Quote such tables in the catalog.
- **CTE named like a catalogued table.** A query that defines a CTE with the same name as a
  catalogued table it also references with qualifiers may read the CTE after the pin. Both are
  access-checked, so this affects only the answer.
- **Names with spaces on case-folding engines.** A stored part with a space or punctuation (`My Tx`,
  as a Postgres or Snowflake provider on a local DuckDB backing stores it) can only be written
  quoted, so on Postgres and Snowflake it keeps its exact case: `"my tx"` does not name `My Tx`, and
  a grant string holding a space (`My Tx`) matches exact text rather than folding.
- **Snowflake live (REST) account.** No lineage (`ACCOUNT_USAGE` is not read) and no value profiling;
  only a local backing is harvested for these.
- **DuckDB row filters.** DuckDB does not enforce `row_filter_attributes`; only grants apply. Use
  Postgres row-level security for row filters.
- **OSI `provider_id`.** A multi-provider OSI file must give each table its `provider_id`; without
  one, a table belongs to the import's `default_provider_id` and fails loudly if it lives elsewhere.
- **Cross-provider joins (C-N5).** The join runs in DuckDB after sqlglot rewrites the SQL, so a few
  Postgres semantics differ: integer `/` returns a fraction (`3 / 2` is `1.5`, not `1`), and
  `to_char` / Snowflake `TO_CHAR` format strings can be mistranslated. A function DuckDB lacks is
  refused with `FUNCTION_NOT_ALLOWED`, naming the cross-provider join.
- **Postgres `search_path`.** Keep `pg_catalog` first; see "Postgres `search_path` (operators)"
  above.
- **CLI identities.** `adk-nl2sql chat` and `mcp` run as one local identity granted every table
  (`*`); use them only on data that identity may read in full.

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

For the exact tested dependency versions (the Docker image uses them), add the constraints file:
`uv pip install --python <venv python> -c docker/constraints.txt -e ".[dev]"` (or `pip install -c
docker/constraints.txt -e ".[dev]"`). Without it pip may pick a newer sqlglot inside the allowed range.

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

    # Callers see only the tables their principal is granted: no `allowed_catalogs`, no tables.
    resp = await engine.ask(
        "What was net revenue for region EU_MEA in 2026?",
        principal=AuthPrincipal(user_id="alice", tenant_id="enterprise_alpha", allowed_catalogs=("*",)),
    )
    print(resp.execution_path, resp.latency_ms, resp.sql, resp.rows)

asyncio.run(main())
```

The engine calls an LLM: with the default `model="auto"` it needs an `ANTHROPIC_API_KEY` or
`GOOGLE_API_KEY` in `.env`. Offline, pass a scripted `BaseLlm` such as the one in
`tests/fake_llm.py` (`model=OntologyAwareDeterministicLlm()`).

**Access is deny-by-default.** An `AuthPrincipal` grants no table unless `allowed_catalogs` names
it. A grant matches a table when it is the table's full name, or the name's first part only (the
catalog of `cat.sch.t`, the schema of `sch.t`), or `"*"` for all; a two-part grant `cat.sch` does
not cover `cat.sch.t`, so grant such tables by full name or by catalog. The same holds for a request
with no principal, an anonymous caller, and an API key in `--api-keys-file` without an
`allowed_catalogs` list. Internal jobs (catalog harvest, flywheel, ontology induction) run as
`adk_nl2sql.models.SYSTEM_PRINCIPAL`. On case-sensitive engines (Postgres, Redshift, Snowflake) a
quoted name that differs from its folded form, such as `sales."Orders"`, is a different table from
`sales.orders`: grant it as written, quotes included, or grant its first part (the schema of a
two-part name, the database or catalog of a three-part one). Case folds only ASCII letters (`Ärzte`
and `ärzte` are two tables), and a part holding `.` or `"` stays quoted (`"sales.eu".orders` is not
in schema `sales`). A grant that is itself a known table's full name covers only that table: on
DuckDB, granting the main-schema table `docs` does not grant a schema named `docs` (known tables
are counted per provider). Likewise a one-part grant covers a one-part reference only when a
table is stored under that one-part name: on Postgres, the schema grant `sales` does not let
`FROM sales` through. A reference that names a catalogued table runs as exactly the stored name it
was checked as: missing qualifiers are added (`FROM orders` for `sales.orders`, `PUBLIC.T` for
`DB.PUBLIC.T`) and extra ones dropped when they are the owner engine's own defaults
(`memory.main.orders` and `main.orders` for a stored bare `orders` on DuckDB, `warehouse.crm.t` for
`crm.t` on a Postgres DSN to database `warehouse`; `staging.orders` or `otherdb.crm.t` name no stored
table and are refused), never completed by the engine's search_path, current
database or current catalog. A qualifier the stored name has must agree (`c1.sch.t` is not a stored
`c2.sch.t`; it is an unknown table). A cross-provider join pushes each table down by its stored
name too. A catalogued table always runs on the provider that owns it in the ontology, even when
the ontology was imported (OSI) or built with `upsert_asset` rather than harvested, and even when
another provider's id equals the table's catalog; so a multi-provider OSI file must give each table
its `provider_id` (without one, a table belongs to the import's `default_provider_id` and runs
there, failing loudly if it lives elsewhere). At execution every engine with catalogued tables runs
only stored names: any other reference (one a refresh made ambiguous, an uncatalogued table) is
refused. Operators: keep Snowflake's `QUOTED_IDENTIFIERS_IGNORE_CASE` off and Redshift's
`enable_case_sensitive_identifier` on, so quoted names keep their case as the checks assume.

What the name checks do not cover (direct library calls, attached DuckDB databases, unknown engine
defaults, session defaults) is listed in [Known limits](#known-limits).

Upgrading: the ontology keys tables by `adk_nl2sql.identifiers.asset_key` (bare parts lower-cased,
quoted parts exact), not by `.lower()`, so look tables up with the stored `asset_fqn`, not
`onto.assets[fqn.lower()]`. DuckDB and Databricks table names holding `.` or `"` are now quoted
(`"we""ird"`), so persisted terms and metrics that named such a table by its old spelling are
skipped at restore, with a warning in the log that names the tables. The same holds for names
saved before mixed-case quoting: a term or metric on `s.Orders` for the Postgres table `s."Orders"`
must be saved again under `s."Orders"`. `AuthPrincipal.can_access_asset` takes a required
keyword `dialect=` (the dialect of the provider holding the table), so `can_access_asset(fqn)`
now raises TypeError.

Databricks SQL run on a local DuckDB backing uses DuckDB's functions: `bin('ab')` and other
functions whose argument types differ between the engines can give a different answer there
than on Databricks.

### 2. CLI & FastAPI Server

```bash
# Launch the REST API (/health, /v1/ask, /v1/agent/chat, /v1/tables, /v1/joins, /v1/glossary,
# /v1/instructions, /v1/benchmarks, /v1/teach, /v1/learnings, /v1/ontology/osi, ...) over SQLite or Postgres
adk-nl2sql serve --sqlite data.sqlite --api-keys-file keys.json --host 127.0.0.1 --port 8090
adk-nl2sql serve --postgres-dsn postgresql://reader@localhost:5432/warehouse --postgres-schema sales --api-keys-file keys.json

# Talk to the assistant in the terminal, or serve the operations as MCP tools over stdio
adk-nl2sql chat --sqlite data.sqlite
adk-nl2sql mcp --sqlite data.sqlite --roles analyst   # add data_steward for the steward tools

# 100% local offline stack (Ollama LLM + Ollama nomic-embed-text pgvector + Postgres RLS; set OLLAMA_MAX_LOADED_MODELS=2)
NL2SQL_EMBEDDING_PROVIDER=ollama adk-nl2sql serve --postgres-dsn postgresql://reader@localhost:5435/warehouse --postgres-schema sales --model ollama/qwen3:8b --api-keys-file keys.json
```

`keys.json` maps each API key to a principal; a key with no `allowed_catalogs` sees no table:

```json
{
  "key-alice": {"user_id": "alice", "tenant_id": "acme", "roles": ["analyst"], "allowed_catalogs": ["sales", "hr.staff"]},
  "key-sam": {"user_id": "sam", "tenant_id": "acme", "roles": ["analyst", "data_steward"], "allowed_catalogs": ["*"]}
}
```

`chat` and `mcp` run as one local identity (`--user`, `--roles`) that is granted every table
(`allowed_catalogs=("*",)`): use them only on data that identity may read in full.

### 3. Tests & Benchmarks

```bash
# Run the test suite (offline; NL2SQL_MEMORY_DSN enables the Postgres tests) & ruff linter
pytest tests -v
ruff check src tests benchmarks

# Or run the whole suite in Docker against a throwaway Postgres (no host port), then clean up
docker compose -p nl2sql-test --profile test up --build --abort-on-container-exit --exit-code-from app-tests postgres-test app-tests
docker compose -p nl2sql-test --profile test down -v

# Run 84-table multi-provider self-learning & latency benchmark (calls the LLM: needs a key in .env)
python benchmarks/run_enterprise_benchmark.py

# Run BIRD + 11-table Chinook benchmark with cheapest available Gemini Flash-Lite model
# (Set GOOGLE_API_KEY in .env or ~/.secrets/gemini first)
python benchmarks/bird_spider_harness.py --suite combined --model cheapest-gemini --protocol both --verbose-items

# Run frozen-code paired BIRD Holdout + Spider 1.0 Dev + 2-User pgvector Self-Learning ablation on local Ollama
python benchmarks/run_ollama_paired_benchmarks.py --model ollama/qwen3:8b --n-per-suite 40
```

---

## Verified Benchmark Snapshot (`benchmarks/run_enterprise_benchmark.py`)

Historical figures from an earlier build (not re-measured since; `benchmarks/results` holds no newer run of this script). The script needs an LLM key and teaches the `emea -> EU_MEA` value alias itself.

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

### Frozen-Code Local Ollama Paired Ablation (`benchmarks/run_ollama_paired_benchmarks.py`, RTX 3080 10 GB, \$0 Cloud API)

Measured 100% locally (`GOOGLE_API_KEY` and `ANTHROPIC_*` disabled; `nomic-embed-text` 1536-d `pgvector` embeddings; code SHA-256 frozen pre-run) on unmodified official **`BIRD Dev Holdout`** (`N = 40` uniform stride across all 11 holdout DBs), unmodified official **`Spider 1.0 Dev`** (`N = 40` uniform stride across all 20 DBs), and **2-user (`alice` + `bob`) `pgvector` Self-Learning** (`N = 16`, BIRD-Dirty + 11-table `Chinook`):

| Model / Arm (Frozen Code, Official SQLite Reference Evaluator) | `BIRD Dev Holdout` `EX` (95% Wilson CI) | Paired Wins / Losses vs Plain (McNemar $p$) | `Spider 1.0 Dev` `EX` (95% Wilson CI) | 2-User Self-Learning (`Wave 1 -> Wave 2`) |
| :--- | :---: | :---: | :---: | :---: |
| **`ollama/qwen3:8b` — Plain 1-Shot DDL+Evidence** | `35.0%` (`22.1–50.5%`) | — | `67.5%` (`52.0–79.9%`) | `56.25%` *(1-shot)* |
| **`ollama/qwen3:8b` — Auto-Ontology + AST Linter Agent (Pass 1)** | `47.5%` (`32.9–62.5%`) | **`7`W / `2`L** ($p = 0.180$) | `70.0%` (`54.6–81.9%`) | **`75.0%`** (`66.7% -> 80.0%`) |
| **`ollama/qwen3:8b` — Auto-Ontology Agent + `K=3` Execution Vote** | **`50.0%`** (`35.2–64.8%`) *(Pass@3 `57.5%`)* | **`8`W / `2`L** ($p = 0.109$) | **`72.5%`** (`57.2–83.9%`) | — |
| **`ollama/qwen2.5-coder:7b` — Plain 1-Shot DDL+Evidence** | **`52.5%`** (`37.5–67.1%`) | — | **`77.5%`** (`62.5–87.7%`, `523 ms`) | `56.25%` *(1-shot)* |
| **`ollama/qwen2.5-coder:7b` — Multi-Tool Agent (`K=3` Vote)** *(Loss: non-native tool template)* | `40.0%` (`26.3–55.4%`) *(Pass 1 `30.0%`)* | `3`W / `8`L ($p = 0.227$; Pass 1 `3`W/`12`L $p = 0.035$) | `70.0%` (`54.6–81.9%`) | **`75.0%`** (`66.7% -> 80.0%`) |
| **Local Cross-Model Execution Vote (`qwen3:8b` Agent + `qwen2.5-coder:7b`)** | **`52.5%`** *(Oracle Pass@3 **`65.0%`**)* | **`9`W / `2`L** vs `qwen3` Plain ($p = 0.065$) | **`75.0%`** *(Oracle Pass@3 **`80.0%`**)* | — |
| *Reference: Cloud `claude-haiku-5-5` Plain 1-Shot (same 40 BIRD items)* | `62.5%` (`47.0–75.8%`) | Cross-Model Vote: `3`W / `7`L ($p = 0.344$) | — | — |

**Key takeaway**: Tool-trained `qwen3:8b` gains **`+15.0` pts on BIRD** (`35.0% -> 50.0%`) and **`+5.0` pts on Spider** (`67.5% -> 72.5%`) from multi-tool schema exploration and AST guardrail self-repair, whereas non-tool-trained `qwen2.5-coder:7b` is much stronger at pure 1-shot SQL (`52.5%` BIRD, `77.5%` Spider) and loses accuracy inside multi-turn tool calls (`-12.5` pts Vote@3). Combining both local models via execution voting reaches **`65.0%` Pass@3 on BIRD** (`80.0%` on Spider), and 2-user `pgvector` self-learning lifts both models from `56.25%` plain 1-shot to **`80.0%` Wave-2 stream accuracy** at \$0 API cost.

---

## Repository Layout

```text
adk-auto-ontology-nl2sql/
├── docs/
│   ├── README.md                    # Documentation index
│   └── design_and_user_guide.html   # Interactive Detailed Design & User Guide
├── src/adk_nl2sql/
│   ├── adapters/                    # DataPlatformPort, Databricks, Snowflake, Postgres, DuckDB, Federation, OSI YAML
│   ├── ontology/                    # EnterpriseOntologyGraph (PPR + shortest join paths), AutoOntologyInducer, DeterministicSqlAstLinter
│   ├── learning/                    # GeneralizabilityEngine, SharedLearningMemoryService, SleepTimeFlywheel
│   ├── agents/                      # Google ADK 2.15 Graph Workflow engine & model router
│   ├── evaluation/                  # Official BIRD / Spider EX, R-VES & Subgraph Recall harness
│   ├── models.py                    # Strongly-typed domain & governance contracts
│   ├── security.py                  # ContextVar OBO AuthPrincipal & PII literal guard
│   ├── server.py                    # FastAPI REST microservice
│   └── cli.py                       # `adk-nl2sql` CLI entry point
├── benchmarks/                      # Multi-provider & BIRD/Chinook evaluation runners
└── tests/                           # Unit & end-to-end ADK integration tests
```

---

## License

Apache-2.0
