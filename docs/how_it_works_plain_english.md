# How `auto-ontology-nl2sql` Works — A Plain-English Guide

This guide explains what the app does, how each part works, and what has (and has not) been proven. You don't need a database or AI background to follow it.

---

## 1. The problem in one paragraph

Business people want to ask a data warehouse questions in normal English, like *"What was our revenue in Europe last year?"*. An AI model can turn that question into SQL (the language databases understand). The trouble is that the AI usually **doesn't understand your data**. It doesn't know that "Europe" is stored as `EU_MEA`, that deleted orders must be filtered out, or that joining two particular tables quietly double-counts money. So it writes SQL that runs fine and returns a confident, **wrong** number. That is worse than an error, because nobody notices.

This app exists to close that gap: give the AI an accurate map of the data, check its work before it touches the warehouse, and remember what it learns so it gets faster and more accurate over time.

---

## 2. The big idea: three layers

Think of the app as three cooperating layers.

| Layer | Everyday analogy | What it does |
| :--- | :--- | :--- |
| **1. The Map (Auto-Ontology)** | A new employee reading the company wiki before their first day | Studies your databases ahead of time and builds a map of what every table and column means and how they connect. |
| **2. The Worker (Google ADK agent)** | A careful analyst with a senior reviewer looking over their shoulder | Takes a question, looks up the relevant part of the map, writes SQL, and has every query checked by automatic rules before it runs. |
| **3. The Notebook (Memory)** | A shared team notebook of "lessons learned" | Records what worked, what went wrong and how it was fixed, and shares the safe lessons with colleagues. |

---

## 3. Layer 1 — The Map (Auto-Ontology)

An **ontology** is just a structured description of your data: what things exist (customers, orders), what they mean, and how they relate. Most tools make humans write this by hand. This app builds it automatically by looking at five sources:

1. **The table definitions.** Table names, column names, types, and any declared keys.
2. **Past queries people actually ran.** If analysts always join `orders` to `customers` on `customer_id`, and always add `is_deleted = FALSE`, the app learns that this is the correct join and a required filter. It parses those old queries properly with a SQL parser (`sqlglot`), not with guesswork.
3. **Samples of the actual data.** It peeks at each column: how many distinct values, how many are empty, and what the common values look like. This is how it discovers that regions are stored as `EU_DACH` rather than "DACH", or that a school name has a stray leading space.
4. **Join tests.** When two tables share a column name like `entity_id`, that doesn't prove they belong together. The app runs a small test query to check whether the values actually overlap. If they don't (for example, an HR badge table that happens to reuse the name), the false link is thrown away.
5. **Relationship shape.** For each link it works out whether it is one-to-one, one-to-many, or many-to-many. This matters a lot (see Layer 2, "the double-counting trap").

Each item in the map also carries a **trust level**: `draft`, `verified`, `certified`, or `deprecated`. Certified definitions are preferred over drafts, and deprecated ones are ignored.

### Finding the right tables fast

A big company may have thousands of tables. You can't hand them all to the AI. When a question comes in, the app scores every table for relevance, then uses a graph algorithm (**Personalized PageRank**) to spread that relevance along known relationships. It also adds any "bridge" tables needed to connect the important ones. The result is usually a handful of tables, picked in about **2 milliseconds** even from 80+ tables.

---

## 4. Layer 2 — The Worker (Google ADK agent)

The agent is built on **Google's Agent Development Kit (ADK) 2.15**, using its graph-based `Workflow`. Each question flows through a small set of steps:

```text
Question
  │
  ▼
① Look-up step ──── "Have we answered an identical-shaped question before?"
  │                     YES → reuse the proven SQL, fill in the new values, done (~20 ms, no AI call)
  │                     NO  ↓
  ▼
② Writer (the AI) ── gets: the few relevant tables, sample values, required filters,
  │                         known pitfalls, and lessons from memory. Writes one SQL query.
  ▼
③ Safety checker ─── runs BEFORE the query reaches the database (< 1 ms). Blocks:
  │                     • anything that changes data (DELETE, DROP, …)
  │                     • tables the user isn't allowed to see
  │                     • missing required filters (e.g. deleted rows not excluded)
  │                     • the double-counting trap (below)
  │                     • queries estimated to scan too much data
  ▼
④ Result reviewer ── looks at what came back. Zero rows for "region = 'DACH'"?
  │                   It checks the data samples, finds the real value 'EU_DACH',
  │                   and sends the writer back for one more try with that hint.
  ▼
⑤ Note-taker ─────── saves what was learned to memory (Layer 3).
```

If the question asks about something that simply isn't in the data (say, TikTok ad impressions in a finance database), the writer is allowed to **decline** instead of inventing an answer.

### The double-counting trap, explained

Imagine an `orders` table where order #101 is worth $1,000, and a `promotions` table where order #101 used two coupons. If you join the two tables, order #101 appears **twice**, so "total revenue" becomes $2,000. The SQL is valid. The answer is wrong.

Because the map knows `orders → promotions` is one-to-many, the safety checker spots this pattern and rejects the query with a precise fix: *"total up the promotions per order first, then join."* The AI rewrites it, and the number is correct. In the live test, the plain-AI baselines fell into this trap repeatedly; one even tried `SUM(DISTINCT ...)`, which is also wrong.

### Security

Every query runs **as the person asking**, using their own login token. That means the database's own row-level and column-level permissions still apply. The app also refuses to show the AI any table the user can't access, so restricted table names never even appear in a prompt.

---

## 5. Layer 3 — The Notebook (Memory and sharing)

When the agent fixes a mistake, it compares the bad SQL with the good SQL to see exactly what changed (a structural diff, not a text diff). Then it decides **who is allowed to benefit** from that lesson. There are four levels:

| Level | Who sees it | Example |
| :--- | :--- | :--- |
| **Private** | Only that user | "Show *my* accounts" with `rep_email = 'alice@…'`. Anything with personal data or emails stays here. |
| **Candidate** | Held back until confirmed | "Exclude sandbox customers." One person's opinion isn't enough. It's promoted once a second person teaches the same rule, or an automatic regression test passes. |
| **Team-shared** | Everyone in the same company | "Pre-aggregate promotions before joining", "'DACH' means `EU_DACH`", and reusable query templates. These are facts proven by actually running the query. |
| **Portable** | Anyone, any company, any database | The *shape* of a clever query with every table name, column name, and value removed (`__TBL_1__`, `__COL_2__`). No company data can leak. |

### Templates: the speed-up

When a question is answered correctly, the app stores a fill-in-the-blanks version, for example *"total active loan principal in `[REGION]` in `[YEAR]`"*. The next time someone asks the same kind of question with different values, the app fills in the blanks, re-runs all the safety checks, and answers in about **20 ms without calling the AI at all**.

### Keeping memory from going stale

* **Column renamed upstream?** The app rewrites stored queries to use the new name, test-runs them, and keeps going. If a column was deleted, affected templates are retired so stale SQL is never served.
* **Background clean-up.** A "sleep-time" job tests candidate rules against a set of known-good questions and only promotes rules that cause zero regressions.
* **Training data for free.** Every "first try failed, second try worked" pair is saved and can later be used to fine-tune a smaller, cheaper model.

The memory plugs into ADK's standard memory interface, and can optionally mirror into the separate `agentic-composite-memory` platform for multi-app deployments.

---

## 6. Working with many databases

The core agent never talks to a database directly. It talks to a standard **adapter** interface, and each platform has its own adapter:

* **Databricks** (Unity Catalog, and two-way sync with Metric Views)
* **Snowflake** (and two-way sync with Cortex Analyst semantic models)
* **PostgreSQL** (with row-level security, and automatic rewriting of SQL features Postgres lacks)
* **DuckDB** (fast local engine, used for testing and for combining results)
* **OSI / NVIDIA Auto-Ontology format** (import/export only)

Stored knowledge is kept in a neutral SQL form and translated to each platform's dialect when needed, so a lesson learned on Databricks can help on Snowflake.

**Cross-platform questions.** If finance data lives in Snowflake and usage data in Databricks, the app sends each half of the query to its own platform at the same time, brings the results back, and joins them locally. Single-platform tools can't do this.

---

## 7. What has actually been tested — an honest summary

**Automated tests:** the test suites pass, covering the adapters, cross-platform joins, the map builder, the safety checker, memory sharing and privacy rules, schema-drift repair, and the full agent end to end. These run offline with a scripted stand-in for the AI.

**Live AI test (real Gemini, `gemini-flash-lite-latest`):** 10 tricky questions over three small databases (two purpose-built "messy" databases and the public Chinook music-store database). The same model was used in all three setups:

| Setup | Correct answers | Typical response time |
| :--- | :---: | :---: |
| AI + table definitions only | 2 / 10 | ~1.2 s |
| AI + a static map (tables and relationships, like NVIDIA Auto-Ontology's static output) | 1 / 10 | ~1.2 s |
| **This app (map with data samples + safety checks + memory)** | **9 / 10** | **~0.7 s** overall; **~27 ms** on repeat-style questions |

Full per-question SQL and results: [`benchmarks/results/gemini_3way_ablation.json`](../benchmarks/results/gemini_3way_ablation.json).

### What this does NOT prove (please read)

* **This is not an official BIRD or Spider score.** The 10 questions and two of the databases were written for this project, specifically to contain the traps this app is designed to catch. That makes it a fair demonstration of those features, but it is a small, favourable test, not a leaderboard result.
* **Ten questions is a tiny sample.** One question changes the score by 10 points.
* **The repeat questions are deliberately similar.** Questions 7, 8, and 10 are near-copies of earlier ones with different values, which is exactly the case the template cache is built for.
* **The baselines are simple.** They are single-shot prompts with no retries. Published BIRD leaders use much stronger pipelines and larger models.
* **The "NVIDIA-equivalent" arm is our approximation** of a static ontology prompt, not NVIDIA's actual software.

**To get a real, comparable number,** run the included harness on the official BIRD Mini-Dev set (500 questions over 11 real databases):

```bash
python benchmarks/bird_spider_harness.py \
  --bird-json path/to/mini_dev_sqlite.json \
  --db-root path/to/dev_databases \
  --model gemini-flash-lite-latest --protocol both
```

Note that the free Gemini tier allows 15 requests per minute, so a full 500-question run takes a while.

---

## 8. Glossary

| Term | Meaning |
| :--- | :--- |
| **NL2SQL** | Turning a natural-language question into a SQL query. |
| **Ontology** | A structured map of what data means and how it connects. |
| **ADK** | Google's Agent Development Kit, the framework the agent is built on. |
| **Join** | Combining rows from two tables that share a key. |
| **One-to-many (1:N)** | One row on one side matches many rows on the other (one order, many coupons). |
| **Fan-out / double counting** | Totals inflated because a join repeated rows. |
| **CTE** | A named sub-query (`WITH x AS (...)`), used here to total things up before joining. |
| **OBO (on-behalf-of)** | Running queries with the asking user's own credentials. |
| **EX (execution accuracy)** | The standard benchmark score: does the query return exactly the right rows? |
| **BIRD / Spider** | Public NL2SQL benchmarks used to compare systems. |
