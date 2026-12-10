"""Integration tests against the real Postgres 16 `warehouse` DB (docker `nl2sql-postgres`, :5435).

Loads Spider's concert_singer SQLite DB into schema `spider_concert_singer` (idempotent), then
checks ontology induction, Spider gold-query parity vs SQLite, and RLS scoping through
`PostgresRlsAdapter` running as the NOSUPERUSER NOBYPASSRLS role `nl2sql_reader`.
Skipped cleanly when the database is not reachable.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
import sqlglot

from adk_nl2sql import (
    AuthPrincipal,
    AutoOntologyInducer,
    DeterministicSqlAstLinter,
    JoinCardinality,
    PostgresRlsAdapter,
    ProviderRegistry,
)
from adk_nl2sql.adapters.duckdb_adapter import is_truncated

HOST, PORT = "localhost", 5435
SCHEMA = "spider_concert_singer"
ADMIN_DSN = os.environ.get(
    "NL2SQL_PG_ADMIN_DSN", f"postgresql://nl2sql:nl2sql_local@{HOST}:{PORT}/warehouse"
)
READER_DSN = os.environ.get(
    "NL2SQL_PG_READER_DSN", f"postgresql://nl2sql_reader:reader_local@{HOST}:{PORT}/warehouse"
)
ROOT = Path(__file__).resolve().parents[1]
SPIDER = ROOT / "benchmarks" / ".cache" / "spider_dev"
SQLITE_DB = SPIDER / "database" / "concert_singer" / "concert_singer.sqlite"


def _pg_up() -> bool:
    try:
        socket.create_connection((HOST, PORT), timeout=1).close()
        return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _pg_up(), reason=f"postgres on {HOST}:{PORT} not reachable"),
    pytest.mark.skipif(not SQLITE_DB.exists(), reason="Spider concert_singer DB not cached"),
]

_TYPE_MAP = {"int": "integer", "integer": "integer", "real": "double precision", "text": "text"}


def _qi(name: str) -> str:
    return '"' + name.lower().replace('"', '""') + '"'


async def _load_spider_into_postgres() -> None:
    """Drop/recreate the schema and copy tables, PKs and FKs (identifiers lower-cased)."""
    import asyncpg

    src = sqlite3.connect(SQLITE_DB)
    tables = [
        r[0]
        for r in src.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    cols = {t: src.execute(f'PRAGMA table_info("{t}")').fetchall() for t in tables}
    fks = {t: src.execute(f'PRAGMA foreign_key_list("{t}")').fetchall() for t in tables}
    col_type = {
        (t, c[1].lower()): _TYPE_MAP.get(str(c[2]).lower(), "text") for t in tables for c in cols[t]
    }
    # Spider declares some FK children as text referencing int keys; use the parent's type.
    for t in tables:
        for fk in fks[t]:
            col_type[(t, fk[3].lower())] = col_type[(fk[2], fk[4].lower())]

    conn = await asyncpg.connect(ADMIN_DSN)
    try:
        async with conn.transaction():
            await conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
            await conn.execute(f"CREATE SCHEMA {SCHEMA}")
            for t in tables:  # Spider lists parents before children
                defs = [f"{_qi(c[1])} {col_type[(t, c[1].lower())]}" for c in cols[t]]
                pk = [c[1] for c in sorted(cols[t], key=lambda c: c[5]) if c[5]]
                if pk:
                    defs.append(f"PRIMARY KEY ({', '.join(_qi(c) for c in pk)})")
                defs += [
                    f"FOREIGN KEY ({_qi(fk[3])}) REFERENCES {SCHEMA}.{_qi(fk[2])} ({_qi(fk[4])})"
                    for fk in fks[t]
                ]
                await conn.execute(f"CREATE TABLE {SCHEMA}.{_qi(t)} ({', '.join(defs)})")
                types = [col_type[(t, c[1].lower())] for c in cols[t]]
                rows = [
                    tuple(
                        None if v is None else int(v) if ty == "integer" else
                        float(v) if ty == "double precision" else str(v)
                        for v, ty in zip(r, types, strict=True)
                    )
                    for r in src.execute(f'SELECT * FROM "{t}"')
                ]
                await conn.copy_records_to_table(t.lower(), records=rows, schema_name=SCHEMA)
            await conn.execute(f"GRANT USAGE ON SCHEMA {SCHEMA} TO nl2sql_reader")
            await conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO nl2sql_reader")
    finally:
        await conn.close()
        src.close()


@pytest.fixture(scope="module")
def loaded_warehouse() -> None:
    asyncio.run(_load_spider_into_postgres())


def _reader_adapter() -> PostgresRlsAdapter:
    # Extra DSN query params become asyncpg server settings: unqualified Spider SQL resolves here.
    return PostgresRlsAdapter(
        provider_id="pg_warehouse",
        dsn=f"{READER_DSN}?search_path={SCHEMA}",
        schemas=(SCHEMA,),
    )


def _norm(rows: list[tuple]) -> list[str]:
    def v(x: object) -> object:
        if isinstance(x, (int, float, Decimal)) and not isinstance(x, bool):
            return round(float(x), 4)
        return x

    return sorted(repr(tuple(v(x) for x in r)) for r in rows)


@pytest.mark.asyncio
async def test_harvest_and_induce_real_fk_edges(loaded_warehouse) -> None:
    pg = _reader_adapter()
    reg = ProviderRegistry()
    reg.register(pg, is_default=True)
    onto = await AutoOntologyInducer(reg).induce()

    fq = {name: f"{SCHEMA}.{name}" for name in ("stadium", "singer", "concert", "singer_in_concert")}
    assert set(onto.assets) == set(fq.values())
    assert onto.assets[fq["singer_in_concert"]].primary_keys == ["concert_id", "singer_id"]
    assert onto.assets[fq["singer"]].row_count_estimate == 6

    expected = [
        ("concert", "stadium_id", "stadium", "stadium_id"),
        ("singer_in_concert", "concert_id", "concert", "concert_id"),  # composite-PK member
        ("singer_in_concert", "singer_id", "singer", "singer_id"),
    ]
    for child, ccol, parent, pcol in expected:
        edges = onto.find_edges_between(fq[child], fq[parent], on_columns=[(ccol, pcol)])
        assert len(edges) == 1, (child, parent)
        assert edges[0].provenance == "declared_fk"
        assert edges[0].cardinality == JoinCardinality.MANY_TO_ONE

    # The induced ontology drives the fan-out guard on real-warehouse SQL.
    issues = DeterministicSqlAstLinter(onto).lint(
        "SELECT SUM(s.capacity) FROM stadium s JOIN concert c ON s.stadium_id = c.stadium_id",
        principal=AuthPrincipal(user_id="analyst", allowed_catalogs=("*",)),
        dialect="postgres",
    )
    assert any(i.code == "JOIN_FANOUT_TRAP" for i in issues)


GOLD_QUERIES = [
    "SELECT count(*) FROM singer",
    "SELECT name ,  country ,  age FROM singer ORDER BY age DESC",
    "SELECT DISTINCT country FROM singer WHERE age  >  20",
    "SELECT song_name FROM singer WHERE age  >  (SELECT avg(age) FROM singer)",
    "SELECT LOCATION ,  name FROM stadium WHERE capacity BETWEEN 5000 AND 10000",
    "select avg(capacity) ,  max(capacity) from stadium",
    "SELECT T2.concert_name ,  T2.theme ,  count(*) FROM singer_in_concert AS T1 JOIN concert AS T2 "
    "ON T1.concert_id  =  T2.concert_id GROUP BY T2.concert_id",
    "SELECT T2.name ,  count(*) FROM singer_in_concert AS T1 JOIN singer AS T2 "
    "ON T1.singer_id  =  T2.singer_id GROUP BY T2.singer_id",
    "SELECT country FROM singer WHERE age  >  40 INTERSECT SELECT country FROM singer WHERE age  <  30",
]


@pytest.mark.asyncio
async def test_spider_gold_queries_match_sqlite(loaded_warehouse) -> None:
    dev = json.loads((SPIDER / "dev.json").read_text(encoding="utf-8"))
    gold = {x["query"] for x in dev if x["db_id"] == "concert_singer"}
    pg = _reader_adapter()
    src = sqlite3.connect(SQLITE_DB)
    try:
        for q in GOLD_QUERIES:
            assert q in gold, f"not a Spider gold query: {q}"
            expected = src.execute(q).fetchall()
            pg_sql = sqlglot.transpile(q, read="sqlite", write="postgres")[0]
            tbl = await pg.execute_arrow(pg_sql, AuthPrincipal(user_id="analyst", allowed_catalogs=("*",)), row_limit=None)
            got = [tuple(r.values()) for r in tbl.to_pylist()]
            assert _norm(got) == _norm(expected), q
    finally:
        src.close()

    cut = await pg.execute_arrow("SELECT name FROM singer", AuthPrincipal(user_id="a", allowed_catalogs=("*",)), row_limit=2)
    assert cut.num_rows == 2 and is_truncated(cut)


@pytest.mark.asyncio
async def test_row_level_security_scopes_reader_by_principal(loaded_warehouse) -> None:
    import asyncpg

    admin = await asyncpg.connect(ADMIN_DSN)
    try:
        await admin.execute(f"DROP POLICY IF EXISTS singer_by_country ON {SCHEMA}.singer")
        await admin.execute(f"ALTER TABLE {SCHEMA}.singer ENABLE ROW LEVEL SECURITY")
        await admin.execute(
            f"CREATE POLICY singer_by_country ON {SCHEMA}.singer FOR SELECT TO nl2sql_reader "
            "USING (country = current_setting('app.country', true))"
        )
        src = sqlite3.connect(SQLITE_DB)
        allowed = sorted(r[0] for r in src.execute("SELECT Name FROM singer WHERE Country = 'France'"))
        total = src.execute("SELECT count(*) FROM singer").fetchone()[0]
        src.close()
        assert 0 < len(allowed) < total

        pg = _reader_adapter()
        french = AuthPrincipal(user_id="fr_analyst", row_filter_attributes={"country": "France"}, allowed_catalogs=("*",))
        rows = (await pg.execute_arrow("SELECT name, country FROM singer", french)).to_pylist()
        assert sorted(r["name"] for r in rows) == allowed
        assert {r["country"] for r in rows} == {"France"}

        # No attribute -> setting unset -> policy matches nothing (fails closed).
        none = await pg.execute_arrow("SELECT name FROM singer", AuthPrincipal(user_id="x", allowed_catalogs=("*",)))
        assert none.num_rows == 0
        # Settings are transaction-local: a later call for another principal sees its own rows.
        nl = AuthPrincipal(user_id="nl", row_filter_attributes={"country": "Netherlands"}, allowed_catalogs=("*",))
        nl_rows = (await pg.execute_arrow("SELECT country FROM singer", nl)).to_pylist()
        assert nl_rows and {r["country"] for r in nl_rows} == {"Netherlands"}
    finally:
        await admin.execute(f"DROP POLICY IF EXISTS singer_by_country ON {SCHEMA}.singer")
        await admin.execute(f"ALTER TABLE {SCHEMA}.singer DISABLE ROW LEVEL SECURITY")
        await admin.close()
