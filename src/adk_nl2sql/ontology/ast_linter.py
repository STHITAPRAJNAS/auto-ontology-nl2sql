"""Deterministic SQLGlot AST, RBAC, Mandatory-Filter & Join Fan-Out / Chasm-Trap Linter (~1ms typical query)."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache

import sqlglot
import sqlglot.expressions as exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer.scope import Scope, traverse_scope

from ..identifiers import (  # noqa: F401  (case_sensitive, engine_fqn: re-exported)
    NameIndex,
    Part,
    asset_key,
    case_sensitive,
    engine_fqn,
    quote,
    table_name,
    table_parts,
    to_table,
)
from ..models import AuthPrincipal, JoinCardinality, LinterIssue
from .graph import EnterpriseOntologyGraph, mandatory_filters_for

_FORBIDDEN_AST_TYPES = tuple(
    t
    for t in (
        getattr(exp, name, None)
        for name in (
            "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command",
            "TruncateTable", "Copy", "Attach", "Detach", "Install", "Pragma", "Set", "Use",
            "Describe", "Show", "Summarize", "Export", "LoadData", "Grant", "Revoke",
            "Transaction", "Commit", "Rollback",
        )
    )
    if isinstance(t, type)
)

# Denied by name before the allow-list, typed or not, so `NL2SQL_ALLOWED_FUNCTIONS` can never
# re-allow them (and some, such as `glob` or `query`, may be typed): file / network / environment
# readers, side effects, and functions that run SQL text or read the catalog.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "read_csv", "read_csv_auto", "read_json", "read_json_auto", "read_json_objects",
        "read_ndjson", "read_ndjson_auto", "read_ndjson_objects", "read_parquet",
        "parquet_scan", "parquet_metadata", "parquet_schema", "read_text", "read_blob",
        "read_xlsx", "glob", "sniff_csv", "query", "query_table", "getenv", "iceberg_scan",
        "delta_scan", "sqlite_scan", "sqlite_attach", "postgres_scan", "postgres_query",
        "mysql_scan", "httpfs", "pg_read_file", "pg_read_binary_file", "pg_ls_dir",
        "pg_stat_file", "lo_import", "lo_export", "dblink", "dblink_exec", "set_config",
        "pg_sleep", "pg_terminate_backend", "pg_cancel_backend", "current_setting",
        # SQL-executing and catalog-reading functions (DuckDB, Postgres, Snowflake, Databricks).
        "json_execute_serialized_sql", "json_serialize_plan", "ts_stat", "ts_rewrite", "get_ddl",
        "result_scan", "infer_schema", "secret", "list_secrets", "which_secret",
        "sql_auto_complete", "to_file",
    }
)
# Whole families: DuckDB catalog (`duckdb_tables()`), `pragma_table_info`, file readers, Snowflake
# `SYSTEM$...`; plus Postgres `query_to_xml('SELECT ...')` / `table_to_xml('t')`, which run SQL or
# read a table by name. Postgres `pg_*` admin / catalog functions are untyped, so the allow-list
# below refuses them (`pg_typeof` is vetted).
_FORBIDDEN_PREFIXES = ("duckdb_", "pragma_", "read_", "system$")

# Table-free row functions by dialect (each reads only its argument values), allowed in FROM /
# LATERAL / APPLY by `_row_function` and vetted as scalars too. Tied to the dialect that has the
# built-in: elsewhere (Snowflake `json_each`) the name can only be a user UDF.
_ROW_FUNCTION_NAMES_BY_DIALECT = {
    "postgres": frozenset({
        "jsonb_array_elements", "jsonb_array_elements_text", "jsonb_each", "jsonb_each_text",
        "json_array_elements", "json_array_elements_text", "json_each", "json_each_text",
        "regexp_split_to_table", "string_to_table",
    }),
    "duckdb": frozenset({"json_each"}),
    "sqlite": frozenset({"json_each"}),
    "databricks": frozenset({"json_tuple"}),
    "spark": frozenset({"json_tuple"}),
    "tsql": frozenset({"string_split"}),
}

# The scalar-function allow-list. sqlglot types the standard functions (exp.Sum, exp.DateTrunc, ...);
# a function it cannot type (exp.Anonymous) is refused unless vetted here as a pure value function,
# because an untyped name can run or bind SQL from a string (DuckDB `json_serialize_plan`, Postgres
# `ts_stat` / `ts_rewrite`) or read the catalog (`obj_description`, `to_regclass`). Vetted from the
# untyped names in BIRD / Spider / Spider2-lite gold SQL plus common analyst functions.
_SAFE_FUNCTIONS = frozenset(
    {
        "julianday", "date_part", "date_sub", "dateadd", "timestampadd", "datetime", "time", "now",
        "today", "weekday", "yearweek", "isoyear", "age", "epoch", "epoch_ms", "make_date",
        "make_timestamp", "to_date", "to_timestamp", "strftime", "strptime", "date_format",
        "format_date", "format_datetime", "parse_date", "from_unixtime", "unix_timestamp",
        "to_utc_timestamp", "timestamp_micros", "timestamp_seconds", "try_to_timestamp", "btrim",
        "octet_length", "hash", "sha256", "isnull", "iff", "isfinite", "printf", "format_number",
        "regexp_matches", "regexp_contains", "contains_substr", "edit_distance", "editdist3",
        "jaro_winkler_similarity", "string_split", "str_split", "json_value", "json_query", "to_json_string",
        "json_array_length", "cardinality", "size", "element_at", "list_value", "list_sum",
        "list_aggregate", "list_contains", "list_extract", "list_distinct", "collect_list",
        "collect_set", "listagg", "histogram", "entropy", "every", "covar", "bit_and", "bit_or",
        "bit_xor", "percentile", "percentile_approx", "approx_percentile", "quantile_cont",
        "quantile_disc", "ratio_to_report", "zeroifnull", "nullifzero", "gcd", "lcm",
        # Geospatial (DuckDB spatial, PostGIS, Snowflake, BigQuery).
        "st_area", "st_astext", "st_contains", "st_dwithin", "st_envelope", "st_geogfromwkb",
        "st_geographyfromwkb", "st_intersection", "st_intersects", "st_length", "st_union_agg",
        "st_within", "st_geomfromtext", "st_asgeojson", "st_transform", "st_setsrid", "st_buffer",
        "st_centroid",
        # Postgres and DuckDB both have it.
        "pg_typeof",
    }
)
_SAFE_FUNCTIONS_BY_DIALECT = {
    "snowflake": frozenset({
        "to_timestamp_ltz", "to_timestamp_ntz", "to_timestamp_tz", "try_to_date",
        "try_to_number", "to_varchar", "to_decimal", "div0", "object_construct", "get",
        "get_path", "try_to_geography", "to_object", "to_time", "conditional_true_event",
        "conditional_change_event", "haversine", "object_delete", "as_varchar", "st_geohash",
        "h3_latlng_to_cell",
    }),
    "postgres": frozenset({
        "row_to_json", "to_json", "to_jsonb", "json_build_object", "jsonb_build_object",
        "json_build_array", "jsonb_build_array", "jsonb_agg", "array_to_json",
        "jsonb_extract_path_text", "jsonb_typeof", "jsonb_array_length", "jsonb_set",
        "jsonb_insert", "jsonb_strip_nulls", "jsonb_pretty", "jsonb_object_keys",
        "jsonb_path_exists", "jsonb_path_query_first", "to_tsvector", "to_tsquery",
        "plainto_tsquery", "websearch_to_tsquery", "ts_rank", "ts_headline", "similarity",
        "regexp_match", "regexp_split_to_array", "quote_literal", "quote_ident", "array_dims",
        "array_upper", "array_lower", "array_positions", "array_replace", "trim_array",
        "generate_subscripts", "clock_timestamp", "statement_timestamp", "timezone", "num_nonnulls",
        "num_nulls", "scale", "unaccent", "digest",
    }),
    "duckdb": frozenset({
        # Pure scalars (no table, file or catalog reach); also what Databricks `bin`/`url_decode`
        # run as on a local DuckDB backing.
        "bin", "url_decode",
        "list_reduce", "list_has_all", "to_json", "json_group_array", "regexp_split_to_array",
        "bar", "jaccard", "damerau_levenshtein", "hamming", "nfc_normalize", "strip_accents",
        "fsum", "favg", "bitstring_agg", "century", "millennium", "greatest_common_divisor",
        "even", "signbit", "datepart", "timezone", "json_valid", "json_contains", "json_structure",
        "json_group_object", "json_exists", "list_avg", "list_position", "list_unique",
        "list_reverse", "list_zip", "list_aggr", "list_count", "product", "geomean", "mad",
        "round_even", "bit_count", "format_bytes", "ilike_escape", "st_distance_sphere",
        "row_to_json",
        # Helpers sqlglot's DuckDB writer emits for typed functions of other dialects (federated
        # joins re-check its output): REGEXP_SUBSTR, TRY_PARSE_JSON, TO_BOOLEAN, OBJECT_INSERT, ...
        # Kept complete by test_every_duckdb_helper_sqlglot_emits_is_vetted.
        "array_extract", "error", "struct_insert", "try_strptime", "generate_subscripts",
        "map_concat", "map_entries", "epoch_us", "epoch_ns", "make_timestamp_ns", "to_months",
    }),
    "bigquery": frozenset({
        "format_timestamp", "parse_timestamp", "timestamp_millis", "generate_array", "extract_date",
        "ieee_divide", "array_includes", "st_geogfromtext", "st_geogfromgeojson", "st_makeline",
        "st_geohash",
    }),
    "tsql": frozenset({
        "datefromparts", "datetimefromparts", "eomonth", "getutcdate", "sysdatetime", "isdate",
        "isnumeric", "try_convert", "try_parse", "format", "char", "nchar", "patindex",
        "replicate", "quotename", "string_escape", "square", "choose", "json_modify",
        "sysutcdatetime", "switchoffset", "todatetimeoffset", "date_bucket", "datalength",
        "difference", "str", "isjson", "json_array", "stdevp", "var", "varp", "checksum",
        "binary_checksum", "checksum_agg",
    }),
}
_SAFE_FUNCTIONS_BY_DIALECT["databricks"] = _SAFE_FUNCTIONS_BY_DIALECT["spark"] = frozenset({
    "schema_of_json", "map_values", "some", "crc32", "try_to_number", "forall", "zip_with",
    "try_sum", "try_avg", "bround", "pmod", "positive", "conv", "bin", "e", "xxhash64",
    "array_union", "map_filter", "transform_values", "variant_get", "try_parse_json",
    "histogram_numeric", "window", "mask", "url_decode", "h3_longlatash3", "h3_polyfillash3",
    "count_min_sketch", "hll_sketch_agg",
})
_SAFE_FUNCTIONS_BY_DIALECT = {
    d: names | _ROW_FUNCTION_NAMES_BY_DIALECT.get(d, frozenset())
    for d, names in {**{d: frozenset() for d in _ROW_FUNCTION_NAMES_BY_DIALECT},
                     **_SAFE_FUNCTIONS_BY_DIALECT}.items()
}
# Dialect None (sqlglot default form: legacy untagged SQL) may carry any dialect's names.
_SAFE_ANY_DIALECT = frozenset().union(*_SAFE_FUNCTIONS_BY_DIALECT.values())
_ROW_FUNCTION_NAMES_ANY_DIALECT = frozenset().union(*_ROW_FUNCTION_NAMES_BY_DIALECT.values())
# Deployment UDFs: `NL2SQL_ALLOWED_FUNCTIONS=my_udf,fiscal_quarter` (bare names, any schema).
ALLOWED_FUNCTIONS_ENV = "NL2SQL_ALLOWED_FUNCTIONS"
# A Postgres table is also a row type (`(NULL::hidden).*` lists its columns), and Postgres
# resolves any type name it lacks through search_path. So on postgres (and None) a cast is allowed
# only to a built-in, judged as sqlglot writes the type in Postgres: the engine runs that text
# (`engine_text`), so `string` runs as TEXT and `geography` as GEOGRAPHY. Built-ins are safe
# because pg_catalog is searched first; grammar keywords (`double precision`, `interval day`)
# can never name a table. Provenance: pg_catalog base, range and multirange types plus the
# grammar spellings (Postgres 16 docs, chapter 8), per review-20 correctness.
_POSTGRES_TYPES = frozenset({
    "smallint", "int", "integer", "bigint", "int2", "int4", "int8", "real", "float", "float4",
    "float8", "double precision", "numeric", "decimal", "dec", "money", "text", "varchar",
    "character varying", "char", "character", "bpchar", "name", '"char"', "boolean", "bool",
    "date", "time", "timetz", "time with time zone", "time without time zone", "timestamp",
    "timestamptz", "timestamp with time zone", "timestamp without time zone", "interval",
    *(f"interval {f}" for f in ("year", "month", "day", "hour", "minute", "second", "year to month",
                                "day to hour", "day to minute", "day to second", "hour to minute",
                                "hour to second", "minute to second")),
    "json", "jsonb", "jsonpath", "uuid", "bytea", "bit", "varbit", "bit varying", "xml", "inet",
    "cidr", "macaddr", "macaddr8", "tsvector", "tsquery", "point", "line", "lseg", "box", "path",
    "polygon", "circle", "oid", "pg_lsn", "txid_snapshot",
    *(f"{r}{m}" for r in ("int4", "int8", "num", "ts", "tstz", "date") for m in ("range", "multirange")),
})
# Other dialects: a type sqlglot cannot type is refused unless one of these built-ins.
_SAFE_USER_TYPES = frozenset({"varint", "bignum", "hierarchyid"})
# Deployment extension types: `NL2SQL_ALLOWED_TYPES=citext,hstore,ltree,geometry,geography,vector`,
# only when installed (an absent type name resolves to a same-named table on Postgres).
ALLOWED_TYPES_ENV = "NL2SQL_ALLOWED_TYPES"
_TYPE_SUFFIX = re.compile(r"\([^)]*\)|\[[^\]]*\]")

def forbidden_function(node: exp.Func, dialect: str | None) -> bool:
    """The one scalar-function rule, shared by the linter and `physical_tables`. Denied by name
    first (typed or not), then any untyped function not vetted for `dialect` (None = sqlglot
    default form, which may carry any dialect's names) or configured as a deployment UDF."""
    name = _func_name(node)
    if _denied_name(name):
        return True
    if not isinstance(node, (exp.Anonymous, exp.AnonymousAggFunc)) or name in _SAFE_FUNCTIONS:
        return False
    extra = _SAFE_FUNCTIONS_BY_DIALECT.get(dialect, frozenset()) if dialect else _SAFE_ANY_DIALECT
    udfs = {n.strip().lower() for n in os.environ.get(ALLOWED_FUNCTIONS_ENV, "").split(",")}
    return name not in extra and name not in udfs - {""}


def _denied_name(name: str) -> bool:
    return name in _FORBIDDEN_FUNCTIONS or name.startswith(_FORBIDDEN_PREFIXES) or "_to_xml" in name


def forbidden_type(node: exp.Expression, dialect: str | None) -> bool:
    """A cast target that can name a table. On postgres and None: any type that sqlglot writes in
    Postgres as other than a built-in (`_POSTGRES_TYPES`; `NULL::geography` with a table
    `geography`), also a JSON function's `RETURNING` target. Elsewhere: a type sqlglot cannot
    type, unless a vetted built-in. Always: a Postgres `reg*` OID alias (`'hidden'::regclass`, an
    existence oracle). Deployment types (`NL2SQL_ALLOWED_TYPES`) pass. Shared by the linter and
    `physical_tables`; judges what runs only when given the re-read `engine_text`."""
    # `exp.ObjectIdentifier` subclasses `exp.DataType`, so a walk over DataType nodes sees both.
    if isinstance(node, exp.ObjectIdentifier):
        return str(node.this).lower().startswith("reg")
    if isinstance(node, exp.Func) and isinstance(target := node.args.get("return_type"), exp.Expression):
        try:  # JSON_OBJECT(.. RETURNING t) parses `t` as a column
            node = exp.DataType.build(target.sql("postgres"), dialect="postgres", udt=True)
        except Exception:
            return True
    elif not isinstance(node, exp.DataType) or isinstance(node.parent, (exp.DataType, exp.Interval)):
        return False  # a nested part (`int` in `int[]`) is judged with its outer type
    extra = {n.strip().lower() for n in os.environ.get(ALLOWED_TYPES_ENV, "").split(",")} - {""}
    if dialect not in (None, "postgres"):
        return node.this == exp.DataType.Type.USERDEFINED and node.sql().lower() not in _SAFE_USER_TYPES | extra
    base = " ".join(_TYPE_SUFFIX.sub(" ", node.sql("postgres")).split())
    if '"' not in base:
        base = base.lower()
    return base not in _POSTGRES_TYPES and base not in extra


# Writes `engine_text` allows, the first included. sqlglot's writer settles within 2 rewrites on
# every gold corpus (`longblob` -> `BLOB` -> `BYTEA`); text still changing after 4 writes loops.
_MAX_SETTLE_WRITES = 4


@contextmanager
def rendering(dialect: str | None):
    """A sqlglot writer bug (e.g. `DATETIME(x)` for duckdb: AttributeError) becomes a clear refusal."""
    try:
        yield
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, ValueError):
        raise
    except Exception as exc:
        raise ValueError(f"SQL could not be rendered for {dialect or 'sqlglot default'}: sqlglot cannot "
                         "write one of its functions or constructs there; rewrite that part.") from exc


def engine_text(sql: str | exp.Expression, dialect: str | None, read: str | None = None) -> str:
    """The one text an engine of `dialect` runs for `sql` (read in `read`): written in `dialect`
    until it reads back unchanged, since sqlglot's writer is not a fixpoint (`longblob` -> `BLOB`
    -> `BYTEA`; `J_S_O_N_CAST(x, t)` -> `CAST(x AS t)`). Checking it re-read
    (`physical_tables(parse_one(text, dialect), ..)`) judges every name as the engine sees it.
    Raises if the text does not settle or cannot be written."""
    with rendering(dialect):
        if isinstance(sql, str) and read == dialect:
            out, writes = sql, 0  # already `dialect` text: its first re-read below is its first write
        else:
            out, writes = (sql if isinstance(sql, exp.Expression) else sqlglot.parse_one(sql, read=read)).sql(dialect=dialect), 1
        while writes < _MAX_SETTLE_WRITES:
            again = sqlglot.parse_one(out, read=dialect).sql(dialect=dialect)
            writes += 1
            if again == out:
                return out
            out = again
    raise ValueError(f"SQL does not settle when written in {dialect or 'sqlglot default'}.")


class AccessRefusal(PermissionError):
    """A refusal by the access rules or the execution gate. Its text names only the caller's own
    SQL, so surfaces may show it (`boundary_refusal_message`); any other PermissionError may not."""


class UnnamedTableError(AccessRefusal):
    """A read the RBAC check cannot vet: a table-valued construct whose table it cannot name
    (`unnamed_table_read`), a refused function (`forbidden_function`) or cast (`forbidden_type`)."""


# Row sources other than a named table that read only their own argument expressions, whose tables
# the RBAC walk sees: UNNEST, EXPLODE (Snowflake FLATTEN, Databricks LATERAL VIEW explode and
# posexplode), INLINE, Snowflake GENERATOR and SPLIT_TO_TABLE, and a subquery.
_ROW_SOURCES = (exp.Subquery, exp.Unnest, exp.Explode, exp.Inline, exp.Generator, exp.SplitToTable)
# Table-free row functions: a closed list, allowed as a table source only when no argument holds a
# query or table (every argument function still goes through `forbidden_function`).
_ROW_FUNCTION_TYPES = (exp.GenerateSeries, exp.ExplodingGenerateSeries, exp.Stack, exp.OpenJSON,
                       exp.StrtokSplitToTable)


def _row_function(node: exp.Expression | None, dialect: str | None) -> bool:
    names = _ROW_FUNCTION_NAMES_BY_DIALECT.get(dialect, frozenset()) if dialect else _ROW_FUNCTION_NAMES_ANY_DIALECT
    return (isinstance(node, _ROW_FUNCTION_TYPES) or (
        isinstance(node, exp.Anonymous) and str(node.name).lower() in names)
    ) and node.find(exp.Query, exp.Table) is None


def unnamed_table_read(node: exp.Expression, dialect: str | None = None) -> bool:
    """The one table-source allow-list, shared by the linter and `physical_tables`: True for a
    table-valued construct that is not a named table, one of `_ROW_SOURCES` or a vetted
    `_row_function`. That is a table function in FROM / JOIN (`query_table('t')`,
    `duckdb_columns()`), Snowflake `TABLE('t')` /
    `TABLE($v)` / `TABLE(RESULT_SCAN(...))`, and any other function under LATERAL
    (`LATERAL json_execute_serialized_sql(...)`). Fails closed on anything else in a FROM / JOIN /
    LATERAL position."""
    if isinstance(node, (exp.TableFromRows, exp.Lateral)):
        return not isinstance(node.this, _ROW_SOURCES) and not _row_function(node.this, dialect)
    if isinstance(node, exp.Table):
        # A qualified name (`main.query_table`, `s.json_each`) is never a vetted row function.
        return not isinstance(node.this, exp.Identifier) and not (
            _row_function(node.this, dialect) and not (node.db or node.catalog))
    if isinstance(node, (exp.From, exp.Join)):
        return not isinstance(node.this, (exp.Table, exp.TableFromRows, exp.Lateral, exp.Values, *_ROW_SOURCES))
    return False


# Dialects whose identifier case rules sqlglot's normaliser applies: `"o"` and `o` name the same
# CTE there unless the case differs as the engine sees it. Checked live against DuckDB, Postgres
# and SQLite; for databricks, spark and snowflake this follows their documentation only. Any
# other dialect (or None) keeps the strict rule.
_CASE_RULE_DIALECTS = frozenset({"duckdb", "databricks", "spark", "sqlite", "postgres", "snowflake"})
# Engines where a CTE is recursive without the RECURSIVE keyword.
_IMPLICIT_RECURSION_DIALECTS = frozenset({"snowflake", "sqlite"})


def _name_key(ident: exp.Expression | None, dialect: str | None) -> tuple | None:
    """Equal keys = the engine resolves both identifiers to the same name."""
    if not isinstance(ident, exp.Identifier):
        return None
    if dialect in _CASE_RULE_DIALECTS:
        return (Dialect.get_or_raise(dialect).normalize_identifier(ident.copy()).this,)
    # Strict: mixed quoting is never a match (`"sales"` vs `sales` differ under BigQuery or None).
    return (ident.quoted, ident.this if ident.quoted else ident.this.lower())


def _in_recursive_term(cte: exp.CTE, tbl: exp.Table, dialect: str | None) -> bool:
    """True when `tbl`, inside `cte`'s own body, is that CTE's recursive self-reference: the body
    is a plain UNION [ALL] of a recursive WITH and `tbl` is in its right operand. DuckDB binds a
    self-name in the anchor (left) term, or under UNION BY NAME, to the real table."""
    body, with_ = cte.this, cte.parent
    recursive = (isinstance(with_, exp.With) and with_.args.get("recursive")) or (
        dialect in _IMPLICIT_RECURSION_DIALECTS)
    if not (recursive and isinstance(body, exp.Union) and not body.args.get("by_name")):
        return False
    node: exp.Expression = tbl
    while node.parent is not None and node.parent is not body:
        node = node.parent
    return node is body.expression


def _ancestors(node: exp.Expression):
    while (node := node.parent) is not None:
        yield node


def cte_references(ast: exp.Expression, dialect: str | None = None) -> set[int]:
    """ids of the Table nodes that read a CTE: unqualified, and named by a CTE visible in the
    node's own scope (so `WITH t AS (SELECT * FROM t)` and a CTE in another subquery do not hide a
    real table). A self-reference counts only in the recursive term (`_in_recursive_term`).
    `dialect` sets identifier case rules; None is the strictest. Raises if sqlglot cannot build
    the scopes; callers must then deny."""
    refs: set[int] = set()
    keys: dict[int, tuple | None] = {}  # one normalisation per CTE, so large queries stay linear

    def key(cte: exp.CTE) -> tuple | None:
        if id(cte) not in keys:
            keys[id(cte)] = _name_key(cte.args["alias"].this, dialect)
        return keys[id(cte)]

    for scope in traverse_scope(ast):
        ctes = {
            key(cte)
            for src in scope.cte_sources.values()
            if isinstance(src, Scope) and (cte := src.expression.find_ancestor(exp.CTE)) is not None
        }
        for tbl in scope.tables:
            name = _name_key(tbl.this, dialect)
            if tbl.db or tbl.catalog or name is None:
                continue
            own = next((a for a in _ancestors(tbl) if isinstance(a, exp.CTE) and key(a) == name), None)
            if own is not None:  # a self-reference: a CTE read only in the recursive term
                if _in_recursive_term(own, tbl, dialect):
                    refs.add(id(tbl))
            elif name in ctes:
                refs.add(id(tbl))
    return refs


def physical_tables(ast: exp.Expression, dialect: str | None = None) -> list[tuple[str, exp.Table]]:
    """(dotted name, node) for every table reference that reads a real table: every Table node
    that `cte_references` does not prove to be a CTE. The one rule for the linter's RBAC check,
    learning / benchmark visibility, federation and ontology induction. Pass the dialect the SQL
    runs on; None is the strictest. Raises like `cte_references`, and UnnamedTableError (a
    PermissionError) on a table it cannot name (`unnamed_table_read`: `query_table('t')`,
    Snowflake `TABLE('t')`, `LATERAL duckdb_columns()`), so no caller mistakes an unnamed read
    for no read."""
    ctes = cte_references(ast, dialect)
    found = []
    for tbl in ast.find_all(exp.Table, exp.TableFromRows, exp.Lateral, exp.From, exp.Join, exp.Func, exp.DataType):
        if isinstance(tbl, exp.Func) and forbidden_function(tbl, dialect):
            name = _func_name(tbl)
            raise UnnamedTableError(f"WRITE_OPERATION_BLOCKED: function `{name}` is not allowed." if _denied_name(name)
                                    else f"FUNCTION_NOT_ALLOWED: `{name}` is not a vetted function for {dialect or 'any dialect'}.")
        if forbidden_type(tbl, dialect):
            raise UnnamedTableError(f"TYPE_NOT_ALLOWED: cast to `{tbl.sql()}` is not allowed.")
        if unnamed_table_read(tbl, dialect):
            raise UnnamedTableError(f"RBAC_ACCESS_DENIED: cannot name the table read by `{tbl.sql()}`.")
        if not isinstance(tbl, exp.Table):
            continue
        name = table_name(tbl, dialect)
        if name and id(tbl) not in ctes:
            found.append((name, tbl))
    return found


def _as_written(part: exp.Expression | None) -> tuple[str, bool] | None:
    return (part.name, bool(part.args.get("quoted"))) if part is not None and part.name else None


def pin_tables(ast: exp.Expression, dialect: str | None, index: NameIndex) -> bool:
    """Write, in place, each table reference that names a known table (`NameIndex.lookup`, the
    linter's match) with exactly the stored name's qualifiers: missing ones added, extra ones (only
    the owner engine's own defaults match) dropped, written as stored (quoted per the owner). So every engine reads the table that was
    checked, never one its session defaults give (Postgres search_path, the Snowflake current
    database, the Databricks current catalog), and the execution gate sees only stored names.
    The written last part and alias stay, so column references still resolve. True if any changed."""
    changed = False
    for _, tbl in physical_tables(ast, dialect):
        asset = index.lookup(tbl, dialect)[1]
        if asset is None:
            continue
        stored = to_table(asset.asset_fqn)
        for k in ("catalog", "db"):
            want, have = stored.args.get(k), tbl.args.get(k)
            if _as_written(want) != _as_written(have):
                tbl.set(k, want.copy() if want is not None else None)
                changed = True
    return changed


def tables_as_run(tree: exp.Expression, dialect: str | None) -> list[tuple[Part, ...]]:
    """The (text, quoted) parts (`table_parts`) of the tables stored SQL reads (`physical_tables`)
    both as read and as an engine of `dialect` runs it (`engine_text`; untagged: as Postgres, the
    one engine where a type name can read a table). Parts, not names: each table is named under
    its own provider's rules (`EnterpriseOntologyGraph.sql_tables_visible`, the one visibility
    check for stored SQL: learnings, metrics, filters, benchmarks); raises like `physical_tables`."""
    run = dialect or "postgres"
    with rendering(run):
        first = tree.sql(dialect=run)
    # The allow-lists are in the key: a changed one re-checks (and may now refuse) cached SQL.
    allowed = (os.environ.get(ALLOWED_TYPES_ENV, ""), os.environ.get(ALLOWED_FUNCTIONS_ENV, ""))
    return ([tuple(table_parts(t)) for _, t in physical_tables(tree, dialect)]
            + list(_engine_reads(first, run, dialect, allowed)))


@lru_cache(maxsize=4096)
def _engine_reads(text: str, run: str, dialect: str | None, _allowed: tuple[str, str]) -> tuple[tuple[Part, ...], ...]:
    """`tables_as_run`'s engine half, keyed by the tree's first `run` write (exactly what
    `engine_text` settles from) and the allow-lists, so repeated stored SQL is rendered once.
    Raises are not cached."""
    tree = sqlglot.parse_one(engine_text(text, run, read=run), read=run)
    return tuple(tuple(table_parts(t)) for _, t in physical_tables(tree, dialect))


def canonical_sql(sql: str | exp.Expression, dialect: str | None = None) -> str:
    """The one stored form of ontology SQL (mined, steward and imported filters and metrics):
    read in its source `dialect`, comments dropped (no AST check sees a value or table in one) and
    written back in that same dialect, which the caller stores as the fragment's tag
    (`CanonicalMetric.sql_dialect`, `PhysicalAssetNode.mandatory_filters_dialect`; None = sqlglot
    default). Same-dialect keeps its meaning (Postgres integer `/`, Snowflake `TO_CHAR` formats).
    Raises if unparseable, if sqlglot cannot write a construct (no silent rewrite), or if the
    output does not read back, and if it is not one expression: a statement (`DROP TABLE x`,
    `SELECT ..`) or several (`a > 0; DROP TABLE x`) is refused. Shown to stewards and the agent as
    `render_sql`."""
    trees = [sql] if isinstance(sql, exp.Expression) else sqlglot.parse(sql, read=dialect)
    if len(trees) != 1 or trees[0] is None:
        raise sqlglot.errors.ParseError("expected one SQL expression, not several statements")
    tree = trees[0]
    if isinstance(tree, (exp.Query, *_FORBIDDEN_AST_TYPES)) or tree.find(*_FORBIDDEN_AST_TYPES):
        raise sqlglot.errors.ParseError("expected an SQL expression, not a statement")
    out = tree.sql(dialect=dialect, comments=False, unsupported_level=ErrorLevel.RAISE)
    sqlglot.parse_one(out, read=dialect)
    return out


def render_sql(sql: str, source: str | None, target: str | None, label: bool = False) -> str:
    """Stored `canonical_sql` (tagged `source`) written in `target`, the deployment's, the agent's
    or (None) sqlglot default. Same dialect: the stored text unchanged, so a steward's GET -> POST
    round trip is the identity. Text that does not parse in `source`, or a construct `target`
    cannot express, is also shown unchanged: it is exactly the text `shown_to` checked, so it
    reveals nothing more (its meaning in `target` may differ; the linter still checks any SQL
    written from it). Output that does not read back in `target` also falls back. `label` marks a
    fallback with its dialect, for the agent's prompt."""
    if source == target:
        return sql
    try:
        out = sqlglot.parse_one(sql, read=source).sql(dialect=target, unsupported_level=ErrorLevel.RAISE)
        sqlglot.parse_one(out, read=target)
        return out
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, sqlglot.errors.UnsupportedError):
        return f"{sql} /* {source or 'sqlglot default'} SQL */" if label else sql


def parse_statements(sql: str, dialect: str | None) -> list[exp.Expression]:
    """The linter's parse: backtick-quoted SQL that sqlglot's duckdb reader rejects is read as
    SQLite. Raises the original error when that fallback does not parse either."""
    try:
        return [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except Exception:
        if "`" in sql and dialect == "duckdb":
            try:
                statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
            except Exception:
                statements = []
            if statements:
                return statements
        raise


def _func_name(node: exp.Func) -> str:
    if isinstance(node, (exp.Anonymous, exp.AnonymousAggFunc)):
        return str(node.name).lower()
    return node.sql_name().lower()


class DeterministicSqlAstLinter:
    """
    Executes in about 1ms for a typical query (parsing dominates) inside ADK's `before_tool_callback`,
    before touching cloud warehouse compute:
      1. Enforces strict single-statement Read-Only SELECT / WITH queries.
      2. Enforces Zero-Trust OBO RBAC (`principal.can_access_asset`).
      3. Detects `1:N` and `M:N` Join Fan-Out / Chasm Traps when computing `SUM` / `AVG` / `COUNT(*)`
         across unaggregated child base tables!
      4. Checks mandatory soft-delete / void filters mined by Auto-Ontology.
    """

    def __init__(
        self,
        ontology: EnterpriseOntologyGraph,
        enforce_mandatory_filters: bool = True,
        enforce_fanout_guard: bool = True,
        provider_dialect: Callable[[str], str | None] | None = None,
    ) -> None:
        """`provider_dialect(provider_id)` is the dialect whose name rules a provider's tables
        follow (`identifiers`); it raises KeyError for an unknown provider. Without it (or for an
        unknown provider) a table follows the dialect the SQL is linted in."""
        self._ontology = ontology
        self._provider_dialect = provider_dialect
        self._enforce_mandatory_filters = enforce_mandatory_filters
        self._enforce_fanout_guard = enforce_fanout_guard

    def lint(
        self,
        sql: str,
        principal: AuthPrincipal,
        dialect: str = "databricks",
    ) -> list[LinterIssue]:
        issues: list[LinterIssue] = []

        # 1. Parse & Multi-statement / DDL / DML Guard
        try:
            statements = parse_statements(sql, dialect)
        except Exception as exc:
            return [
                LinterIssue(
                    code="SQL_SYNTAX_ERROR",
                    severity="error",
                    message=f"SQL parse failed for dialect {dialect!r}: {exc}",
                    repair_hint="Fix SQL syntax errors matching target dialect (use double quotes \"col\" for identifiers with spaces).",
                )
            ]

        if len(statements) != 1:
            return [
                LinterIssue(
                    code="MULTI_STATEMENT_BLOCKED",
                    severity="error",
                    message="Exactly one read-only SELECT statement is permitted.",
                    repair_hint="Emit a single SELECT or WITH ... SELECT query.",
                )
            ]

        ast = statements[0]
        if (
            not isinstance(ast, exp.Query)
            or isinstance(ast, _FORBIDDEN_AST_TYPES)
            or any(isinstance(n, _FORBIDDEN_AST_TYPES) for n in ast.walk())
        ):
            return [
                LinterIssue(
                    code="WRITE_OPERATION_BLOCKED",
                    severity="error",
                    message="Mutating DDL/DML statements are strictly prohibited.",
                    repair_hint="Use read-only SELECT queries only.",
                )
            ]

        # Read-only allow-lists: table sources (`unnamed_table_read`), untyped functions must be
        # vetted (`forbidden_function`), no cast to a type that can name a table (`forbidden_type`).
        for node in ast.walk():
            if unnamed_table_read(node, dialect):
                # Snowflake TABLE('t'); Postgres `ROWS FROM (...)` has no `this`
                src = node if isinstance(node, exp.TableFromRows) else node.this or node
                return [self._blocked(f"Table function `{src.sql()}` is not allowed.")]
            if isinstance(node, exp.Func) and forbidden_function(node, dialect):
                name = _func_name(node)
                if _denied_name(name):
                    return [self._blocked(f"Function `{name}` is not allowed.")]
                return [LinterIssue(
                    code="FUNCTION_NOT_ALLOWED", severity="error",
                    message=f"Function `{name}` is not allowed: it is not a vetted function for {dialect or 'any dialect'}.",
                    repair_hint=f"Rewrite without `{name}` using a standard SQL function, or ask an admin "
                                f"to add it to {ALLOWED_FUNCTIONS_ENV}.")]
            if forbidden_type(node, dialect):
                return [LinterIssue(
                    code="TYPE_NOT_ALLOWED", severity="error",
                    message=f"Cast to type `{node.sql(dialect)}` is not allowed for "
                            f"{dialect or 'untagged SQL (Postgres rules)'}.",
                    repair_hint="Cast to a built-in type (text, numeric, date, timestamp, ...), or ask an admin "
                                f"to add an installed extension type to {ALLOWED_TYPES_ENV}.")]

        # Scope-aware CTE resolution; a query sqlglot cannot scope is denied, never guessed at.
        try:
            tables = physical_tables(ast, dialect)
        except Exception as exc:
            return [self._blocked(f"Could not resolve the query's CTE scopes ({exc}).")]
        # Each reference is named, matched and granted under its own table's provider rules.
        index = self._ontology.name_index(dialect, self._provider_dialect)
        # Only tables the caller may read feed the filter/fan-out checks: their messages describe
        # a table's columns and filters, which must never be shown for a denied table.
        physical: dict[int, str | None] = {}  # id(Table) -> its ontology asset fqn

        for _, tbl in tables:
            raw_fqn, asset_node, table_dialect = index.lookup(tbl, dialect)
            known = index.known(asset_node.provider_id) if asset_node else index.keys
            if not principal.can_access_asset(raw_fqn, dialect=table_dialect, known=known):
                issues.append(
                    LinterIssue(
                        code="RBAC_ACCESS_DENIED",
                        severity="error",
                        message=f"Principal {principal.user_id!r} is not authorized to query {raw_fqn!r}.",
                        repair_hint=self._did_you_mean(index, tbl, principal)
                        or "Remove unauthorized tables and use only permitted catalog assets.",
                    )
                )
                continue

            if asset_node is None and self._ontology.assets:
                # Only known catalog tables: blocks `FROM 'file.csv'` / URL scans and typos alike.
                written = ".".join(quote(t) if q else t for t, q in table_parts(tbl))
                issues.append(
                    LinterIssue(
                        code="UNKNOWN_TABLE",
                        severity="error",
                        message=f"{written!r} is not a known table in the ontology.",
                        repair_hint=self._did_you_mean(index, tbl, principal)
                        or "Query only tables listed in the schema context.",
                    )
                )
                continue
            if asset_node:
                if not principal.can_access_asset(asset_node.asset_fqn, dialect=table_dialect, known=known):
                    issues.append(
                        LinterIssue(
                            code="RBAC_ACCESS_DENIED",
                            severity="error",
                            # The raw name only: the resolved FQN of a hidden table is not shown.
                            message=(
                                f"Principal {principal.user_id!r} is not authorized to query "
                                f"{raw_fqn!r}."
                            ),
                            repair_hint="Use only authorized tables.",
                        )
                    )
                    continue
            physical[id(tbl)] = asset_node.asset_fqn if asset_node else None

        # 2. Check each SELECT scope for 1:N / M:N Join Fan-Out Traps!
        if self._enforce_fanout_guard:
            for select_scope in ast.find_all(exp.Select):
                issues.extend(
                    self._check_select_scope_fanout(
                        select_scope, physical
                    )
                )

        # 3. Check Mandatory Filters (e.g. soft-delete `is_deleted = FALSE` or `status != 'VOID'`):
        #    every SELECT scope that reads the table must constrain the filter column(s) in its own
        #    WHERE or JOIN ... ON. A column merely mentioned in the SELECT list does not count.
        if self._enforce_mandatory_filters:
            reported: set[tuple[str, str]] = set()
            for scope in ast.find_all(exp.Select):
                for fqn, stored in self._missing_mandatory_filters(
                        scope, physical, principal):
                    if (fqn, stored) in reported:
                        continue
                    reported.add((fqn, stored))
                    tag = self._ontology.assets[asset_key(fqn)].mandatory_filters_dialect
                    mand = render_sql(stored, tag, dialect)
                    issues.append(
                        LinterIssue(
                            code="MISSING_MANDATORY_FILTER",
                            severity="error",
                            message=(
                                f"Asset {fqn!r} requires business filter `{mand}` "
                                f"(discovered from enterprise ontology), which is missing."
                            ),
                            repair_hint=f"Add `{mand}` to the WHERE clause for `{fqn}`.",
                        )
                    )

        return issues

    def _did_you_mean(self, index: NameIndex, tbl: exp.Table, principal: AuthPrincipal) -> str | None:
        """The repair hint naming the one table the caller may see that `tbl` names with case and
        quotes ignored (else by its last part: `staging.orders` for a stored `orders`); None when
        there is not exactly one."""
        parts = table_parts(tbl)
        near = [
            a.asset_fqn for a in index.loose(parts) if self._ontology.visible(principal, [a.asset_fqn])
        ] or [
            a.asset_fqn for a in index.loose(parts[-1:]) if self._ontology.visible(principal, [a.asset_fqn])
        ]
        return (f"Did you mean {near[0]}? Write it as listed: a quoted part matches its exact case, an "
                "unquoted one folds." if len(near) == 1 else None)

    @staticmethod
    def _blocked(message: str) -> LinterIssue:
        return LinterIssue(
            code="WRITE_OPERATION_BLOCKED",
            severity="error",
            message=f"{message} Only a single read-only SELECT over catalog tables is permitted.",
            repair_hint="Use a plain SELECT / WITH query over the listed tables only.",
        )

    def _scope_sources(
        self, select_node: exp.Select, physical: dict[int, str | None]
    ) -> list[tuple[str, str, exp.Expression | None]]:
        """(alias, asset_fqn, join ON expr) for physical tables read directly by this SELECT."""
        from_clause = select_node.args.get("from_") or select_node.args.get("from")
        items: list[tuple[exp.Expression, exp.Expression | None]] = []
        if from_clause is not None:
            items.append((from_clause.this, None))
        items.extend((j.this, j.args.get("on")) for j in select_node.args.get("joins") or [])
        sources: list[tuple[str, str, exp.Expression | None]] = []
        for node, on_expr in items:
            if isinstance(node, exp.Table):
                fqn = self._resolve_physical_fqn(node, physical)
                if fqn:
                    sources.append(((node.alias or node.name).lower(), fqn, on_expr))
        return sources

    def _missing_mandatory_filters(
        self, select_node: exp.Select, physical: dict[int, str | None],
        principal: AuthPrincipal,
    ) -> list[tuple[str, str]]:
        sources = self._scope_sources(select_node, physical)
        if not sources:
            return []
        predicates = [select_node.args.get("where")] + [on for _, _, on in sources]
        pred_cols = [
            c for pred in predicates if pred is not None for c in pred.find_all(exp.Column)
        ]
        missing: list[tuple[str, str]] = []
        for alias, fqn, _ in sources:
            asset = self._ontology.assets.get(asset_key(fqn))
            if not asset or not asset.mandatory_filters:
                continue
            # Qualified by this alias, or unqualified (ambiguity would fail at execution anyway).
            filtered = {
                c.name.lower() for c in pred_cols if (c.table or "").lower() in ("", alias)
            }
            for mand in mandatory_filters_for(self._ontology, asset, principal):
                try:
                    mand_cols = {c.name.lower() for c in sqlglot.parse_one(
                        mand, read=asset.mandatory_filters_dialect).find_all(exp.Column)}
                except Exception:
                    mand_cols = set()
                if mand_cols and not mand_cols <= filtered:
                    missing.append((fqn, mand))
        return missing

    @staticmethod
    def _on_column_pairs(
        on_expr: exp.Expression | None, using: list | None, left_alias: str, right_alias: str
    ) -> list[tuple[str, str]] | None:
        """(left_col, right_col) equi-join pairs between two aliases; None if the join has no
        condition (cross/comma join), so every edge between the tables applies."""
        if using:
            return [(u.name, u.name) for u in using]
        if on_expr is None:
            return None
        pairs: list[tuple[str, str]] = []
        for eq in on_expr.find_all(exp.EQ):
            lc, rc = eq.left, eq.right
            if not (isinstance(lc, exp.Column) and isinstance(rc, exp.Column)):
                continue
            lq, rq = (lc.table or "").lower(), (rc.table or "").lower()
            if lq in (left_alias, "") and rq in (right_alias, "") and (lq or rq):
                pairs.append((lc.name, rc.name))
            if rq in (left_alias, "") and lq in (right_alias, "") and (lq or rq):
                pairs.append((rc.name, lc.name))
        return pairs

    def _check_select_scope_fanout(
        self,
        select_node: exp.Select,
        physical: dict[int, str | None],
    ) -> list[LinterIssue]:
        """
        Detects if `select_node` joins base table A to unaggregated base table B over a `1:N` or `M:N`
        ontology edge while computing `SUM(...)` or `AVG(...)` on columns of A!
        """
        joins = select_node.args.get("joins") or []
        if not joins:
            return []

        # Check if this SELECT computes additive/average aggregations (`SUM`, `AVG`)
        # Skip `SUM(DISTINCT ...)` / `AVG(DISTINCT ...)` if explicitly deduplicated, and resolve
        # unqualified column names against joined physical tables so star-schema N:1 fact sums are never false-flagged!
        agg_owner_aliases: set[str] = set()
        unqualified_agg_cols: set[str] = set()
        for agg in select_node.find_all((exp.Sum, exp.Avg)):
            if agg.find_ancestor(exp.Select) is not select_node:
                continue
            if isinstance(agg.this, exp.Distinct):
                continue
            cols = list(agg.find_all(exp.Column))
            for c in cols:
                if c.table:
                    agg_owner_aliases.add(c.table.lower())
                elif c.name:
                    unqualified_agg_cols.add(c.name.lower())

        if not agg_owner_aliases and not unqualified_agg_cols:
            return []

        from_clause = select_node.args.get("from_") or select_node.args.get("from")
        if not from_clause or not isinstance(from_clause.this, exp.Table):
            return []

        base_tbl: exp.Table = from_clause.this
        base_alias = (base_tbl.alias or base_tbl.name).lower()
        base_fqn = self._resolve_physical_fqn(base_tbl, physical)

        # Pre-collect all physical aliases in this SELECT scope to resolve unqualified column owners
        all_scope_aliases: dict[str, str] = {}
        if base_fqn:
            all_scope_aliases[base_alias] = base_fqn
        for j in joins:
            if isinstance(j.this, exp.Table):
                jf = self._resolve_physical_fqn(j.this, physical)
                if jf:
                    all_scope_aliases[(j.this.alias or j.this.name).lower()] = jf

        for ucol in unqualified_agg_cols:
            owners = [
                al
                for al, fqn in all_scope_aliases.items()
                if (asset := self._ontology.assets.get(asset_key(fqn))) is not None
                and any(col_k.lower() == ucol for col_k in asset.columns)
            ]
            agg_owner_aliases.update(owners)

        if not agg_owner_aliases:
            return []

        scope_alias_to_fqn: dict[str, str] = {}
        if base_fqn:
            scope_alias_to_fqn[base_alias] = base_fqn

        scope_issues: list[LinterIssue] = []
        for j in joins:
            if not isinstance(j.this, exp.Table):
                continue
            j_tbl: exp.Table = j.this
            j_alias = (j_tbl.alias or j_tbl.name).lower()

            j_fqn = self._resolve_physical_fqn(j_tbl, physical)
            if not j_fqn:
                continue

            # Check only the edge(s) this ON clause actually uses, against tables already joined
            for left_alias, left_fqn in list(scope_alias_to_fqn.items()):
                pairs = self._on_column_pairs(
                    j.args.get("on"), j.args.get("using"), left_alias, j_alias
                )
                edges = self._ontology.find_edges_between(left_fqn, j_fqn, on_columns=pairs)
                for edge in edges:
                    # Determine whether joining `j_fqn` multiplies rows of `left_fqn` (or vice versa)
                    multiplies_left = (
                        (
                            asset_key(edge.left_asset) == asset_key(left_fqn)
                            and edge.cardinality
                            in (JoinCardinality.ONE_TO_MANY, JoinCardinality.MANY_TO_MANY)
                        )
                        or (
                            asset_key(edge.right_asset) == asset_key(left_fqn)
                            and edge.cardinality
                            in (JoinCardinality.MANY_TO_ONE, JoinCardinality.MANY_TO_MANY)
                        )
                    )
                    multiplies_right = (
                        (
                            asset_key(edge.left_asset) == asset_key(j_fqn)
                            and edge.cardinality
                            in (JoinCardinality.ONE_TO_MANY, JoinCardinality.MANY_TO_MANY)
                        )
                        or (
                            asset_key(edge.right_asset) == asset_key(j_fqn)
                            and edge.cardinality
                            in (JoinCardinality.MANY_TO_ONE, JoinCardinality.MANY_TO_MANY)
                        )
                    )

                    if multiplies_left and left_alias in agg_owner_aliases:
                        scope_issues.append(
                            LinterIssue(
                                code="JOIN_FANOUT_TRAP",
                                severity="error",
                                message=(
                                    f"Joining `{left_fqn}` directly to `{j_fqn}` ({edge.cardinality.value} edge on "
                                    f"`{edge.left_col} = {edge.right_col}`) duplicates rows of `{left_fqn}` "
                                    f"and inflates SUM/AVG metrics!"
                                ),
                                repair_hint=(
                                    f"Pre-aggregate `{j_fqn}` by `{edge.right_col if asset_key(edge.left_asset) == asset_key(left_fqn) else edge.left_col}` "
                                    f"inside a WITH CTE (using GROUP BY) before joining to `{left_fqn}`."
                                ),
                            )
                        )
                    elif multiplies_right and j_alias in agg_owner_aliases:
                        scope_issues.append(
                            LinterIssue(
                                code="JOIN_FANOUT_TRAP",
                                severity="error",
                                message=(
                                    f"Joining `{j_fqn}` directly to `{left_fqn}` ({edge.cardinality.value}) "
                                    f"duplicates rows of `{j_fqn}` and inflates SUM/AVG metrics!"
                                ),
                                repair_hint=(
                                    f"Pre-aggregate `{left_fqn}` in a WITH CTE by its join key before joining to `{j_fqn}`."
                                ),
                            )
                        )
            scope_alias_to_fqn[j_alias] = j_fqn

        return scope_issues

    def _resolve_physical_fqn(
        self, tbl: exp.Table, physical: dict[int, str | None]
    ) -> str | None:
        return physical.get(id(tbl))  # None: a CTE read (or a table function)
