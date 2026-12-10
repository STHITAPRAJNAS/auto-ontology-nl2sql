"""The one rule for table names: how a table reference is named, split, keyed, granted and
matched to a known table, on every engine.

A name is a dotted string of parts. A part is written bare when the engine resolves the bare
spelling to it, and double-quoted (an inner `"` doubled) when it must keep its exact text: on a
case-sensitive engine (`FOLDS`: Postgres, Redshift, Snowflake; untagged SQL follows Postgres) when
it differs from its folded form, and on every engine when it holds `.` or `"`, so a part never
loses its boundary (`"a.b".t` is two parts). Engines fold ASCII letters only (Postgres and DuckDB
keep `Ä`), so every fold here is ASCII-only. Which rule applies is the dialect of the provider
that holds the table, not the dialect the SQL was written in (`NameIndex`).

Sources: PostgreSQL manual 4.1.1 "Identifiers and Key Words"; Snowflake "Identifier resolution";
DuckDB "Rules for Case-Sensitivity"; Amazon Redshift "Names and identifiers". Caveats: Redshift
folds quoted names too unless `enable_case_sensitive_identifier` is on, and Snowflake does under
`QUOTED_IDENTIFIERS_IGNORE_CASE`. Then a quoted spelling with no case twin is refused where the
engine would accept it (fails closed), but where twins exist (`"dim_customers"` beside
`DIM_CUSTOMERS`, made before the parameter was set) the engine may read a twin other than the
one the check judged (not verified on a live account). Keep that parameter off (the Snowflake SQL
API cannot set it per statement) and Redshift's on. ASCII-only folding is tested on Postgres and
DuckDB, not on Databricks, where a non-ASCII fold would make a name unknown (fails closed)."""

from __future__ import annotations

import functools
import re
import string
from collections.abc import Callable, Hashable, Iterable, Sequence

import sqlglot.expressions as exp

_TO_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_TO_UPPER = str.maketrans(string.ascii_lowercase, string.ascii_uppercase)


def ascii_lower(s: str) -> str:
    return s.translate(_TO_LOWER)


def ascii_upper(s: str) -> str:
    return s.translate(_TO_UPPER)


# Engines where a quoted identifier keeps its case and an unquoted one folds. Every other engine
# (DuckDB, Databricks, ...) folds every identifier, quoted or not.
FOLDS: dict[str | None, Callable[[str], str]] = {
    "postgres": ascii_lower, "redshift": ascii_lower, "snowflake": ascii_upper, None: ascii_lower}

Part = tuple[str, bool]  # (text, written quoted)
# (catalog or database, schema) an engine completes a short table name with, each written as a
# part of a stored name (`engine_fqn` of the engine's text, as a harvest stores it); None where
# the adapter cannot know it.
Defaults = tuple[str | None, str | None]


def case_sensitive(dialect: str | None) -> bool:
    return dialect in FOLDS


def quote(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def split_name(name: str) -> list[Part]:
    """The parts of a dotted name, quote-aware (the inverse of `render`). Raises ValueError on a
    malformed name (an unbalanced quote, text after a closing quote)."""
    parts: list[Part] = []
    i, n = 0, len(name)
    while True:
        if name.startswith('"', i):
            text, i = [], i + 1
            while True:
                k = name.find('"', i)
                if k < 0:
                    raise ValueError(f"unbalanced quote in {name!r}")
                text.append(name[i:k])
                if name.startswith('"', k + 1):
                    text.append('"')
                    i = k + 2
                else:
                    i = k + 1
                    break
            parts.append(("".join(text), True))
        else:
            k = name.find(".", i)
            k = n if k < 0 else k
            if '"' in name[i:k]:
                raise ValueError(f"misplaced quote in {name!r}")
            parts.append((name[i:k], False))
            i = k
        if i == n:
            return parts
        if name[i] != ".":
            raise ValueError(f"text after a quoted part in {name!r}")
        i += 1


def render(parts: Iterable[Part], dialect: str | None) -> str:
    """The name of a table whose parts are written as `parts` (text, quoted as written in SQL),
    as an engine of `dialect` resolves them (see the module docstring)."""
    fold = FOLDS.get(dialect)
    out = []
    for text, quoted in parts:
        if text:
            exact = fold is not None and quoted and text != fold(text)
            out.append(quote(text) if exact or "." in text or '"' in text else text)
    return ".".join(out)


def table_parts(tbl: exp.Table) -> list[Part]:
    """The (text, quoted) parts of a parsed table reference."""
    out = []
    for key, text in (("catalog", tbl.catalog), ("db", tbl.db), ("this", tbl.name)):
        if text:
            part = tbl.args.get(key)
            out.append((text, isinstance(part, exp.Identifier) and bool(part.quoted)))
    return out


_WORD = re.compile(r"[\w$]+")


def to_table(name: str) -> exp.Table:
    """A stored name as a table reference (quoted parts quoted, and a bare part that is not one
    word, such as `My Tx`, so it is not read as a name and an alias); a malformed name is one part."""
    try:
        parts = [exp.Identifier(this=t, quoted=q or not _WORD.fullmatch(t)) for t, q in split_name(name) if t]
    except ValueError:
        parts = [exp.Identifier(this=name, quoted=True)]
    *rest, this = parts or [exp.Identifier(this=name, quoted=True)]
    return exp.Table(this=this, db=rest[-1] if rest else None, catalog=rest[-2] if len(rest) > 1 else None)


def table_name(tbl: exp.Table, dialect: str | None) -> str:
    """The name of `tbl` as an engine of `dialect` resolves it."""
    return render(table_parts(tbl), dialect)


def engine_fqn(parts: Iterable[str], dialect: str | None) -> str:
    """The name of a table whose parts are spelled as the engine stores them (a harvest)."""
    return render(((p, True) for p in parts), dialect)


@functools.lru_cache(maxsize=8192)  # grant checks key the same few names on every query
def name_key(name: str, dialect: str | None = None) -> tuple[str, ...] | None:
    """What each part of `name` resolves to on an engine of `dialect`: equal keys are one table
    there. A bare part folds (ASCII); a quoted part keeps its text on a case-sensitive engine
    (so `s."docs"` is `s.docs` on Postgres, and `"dim_customers"` is not `dim_customers` on
    Snowflake). None for a malformed name, which matches nothing."""
    if case_sensitive(dialect):
        # A bare part that is not one word (`My Tx`, stored so by a DuckDB backing) can only be
        # written quoted, so it keeps its text, as `to_table` writes it.
        fold = FOLDS[dialect]
        if '"' not in name:  # fast path: the common unquoted name
            return tuple(fold(p) if _WORD.fullmatch(p) else p for p in name.split("."))
        try:
            return tuple(t if q or not _WORD.fullmatch(t) else fold(t) for t, q in split_name(name))
        except ValueError:
            return None
    if '"' not in name:
        return tuple(ascii_lower(name).split("."))
    try:
        return tuple(ascii_lower(t) for t, _ in split_name(name))
    except ValueError:
        return None


def asset_key(name: str) -> str:
    """The ontology's key for a table name as stored (`engine_fqn` form): bare parts folded
    (ASCII), quoted parts exact. For an unquoted ASCII name this is `name.lower()`."""
    if '"' not in name:
        return ascii_lower(name)
    try:
        return ".".join(quote(t) if q else ascii_lower(t) for t, q in split_name(name))
    except ValueError:
        return name


def short_name(name: str) -> str:
    """The last part of a stored name, quoted as stored (`a."B"` -> `"B"`)."""
    try:
        text, quoted = split_name(name)[-1]
    except ValueError:
        return name
    return quote(text) if quoted else text


def _loose(parts: Iterable[Part]) -> tuple[str, ...]:
    return tuple(ascii_lower(t) for t, _ in parts if t)


def loose_key(name: str) -> tuple[str, ...]:
    """`name`'s parts with quotes and (ASCII) case ignored; () for a malformed name. For finding
    candidates only, never for deciding that two names are one table."""
    try:
        return _loose(split_name(name))
    except ValueError:
        return ()


class NameIndex:
    """Known tables (name as stored, owner, the owner's dialect) matched against parsed table
    references: a reference names a known table when, under the dialect of the table's own
    provider, both resolve to the same parts (`name_key`). A reference qualified more or less than
    the stored name may also name the one known table whose trailing parts it resolves to; an
    extra leading qualifier only when it is what the owner's engine completes the stored name with
    (`defaults(scope)`, see `DataPlatformPort.default_qualifiers`; none known: never).
    `keys`: every known table's `name_key` under its own dialect (grants, `AuthPrincipal`);
    `known(scope)`: those of one provider's tables only."""

    def __init__(self, defaults: Callable[[Hashable], Defaults | None] | None = None) -> None:
        self._full: dict[tuple[str, ...], list[tuple[str, Hashable, str | None, Hashable]]] = {}
        self._short: dict[str, list[tuple[str, Hashable, str | None, Hashable]]] = {}
        self.keys: set[tuple[str, ...]] = set()
        self._scoped: dict[Hashable, set[tuple[str, ...]]] = {}
        self._defaults = defaults

    def add(self, name: str, owner: Hashable, dialect: str | None, scope: Hashable = None) -> None:
        try:
            parts = split_name(name)
        except ValueError:
            return
        entry = (name, owner, dialect, scope)
        self._full.setdefault(_loose(parts), []).append(entry)
        self._short.setdefault(ascii_lower(parts[-1][0]), []).append(entry)
        if key := name_key(name, dialect):
            self.keys.add(key)
            self._scoped.setdefault(scope, set()).add(key)

    def known(self, scope: Hashable = None) -> set[tuple[str, ...]]:
        """The keys of the tables added with `scope` (a provider); every key for None."""
        return self.keys if scope is None else self._scoped.get(scope, set())

    def loose(self, parts: Sequence[Part]) -> list[Hashable]:
        """Owners of the tables whose trailing parts `parts` names with quotes and (ASCII) case
        ignored: candidates for a hint, never a resolution."""
        want = _loose(parts)
        if not want:
            return []
        return [owner for name, owner, _, _ in self._short.get(want[-1], ()) if loose_key(name)[-len(want):] == want]

    def lookup(self, tbl: exp.Table, dialect: str | None) -> tuple[str, Hashable | None, str | None]:
        """(name, owner, dialect) for the known table `tbl` names; for an unknown table (owner
        None) the name and dialect are `dialect`'s, the SQL's own."""
        return self.lookup_parts(table_parts(tbl), dialect)

    def lookup_parts(self, parts: Sequence[Part], dialect: str | None) -> tuple[str, Hashable | None, str | None]:
        """`lookup` for a reference given as its (text, quoted) parts (`table_parts`)."""
        if not parts:
            return "", None, dialect
        hits = [(render(parts, d), owner, d) for name, owner, d, _ in self._full.get(_loose(parts), ())
                if name_key(render(parts, d), d) == name_key(name, d)]
        if not hits:
            # A reference qualified more or less than the stored name (`orders`, `main.orders`,
            # `PUBLIC.T` for `DB.PUBLIC.T`) names the known table whose trailing parts it
            # matches: a qualifier both names have must agree (`"s.h".docs` is not `s.docs`,
            # `c1.sch.t` is not a stored `c2.sch.t`), and an extra leading one must be what the
            # owner's engine completes the stored name with (`_completes`), because `pin_tables`
            # drops it: `staging.orders` or `otherdb.s.t` name no stored table.
            for name, owner, d, scope in self._short.get(ascii_lower(parts[-1][0]), ()):
                ref, known = name_key(render(parts, d), d), name_key(name, d)
                n = min(len(ref or ()), len(known or ()))
                if n and ref[-n:] == known[-n:] and (len(ref) == n or self._completes(ref[:-n], n, d, scope)):
                    hits.append((render(parts, d), owner, d))
        # Two matches (twins read under a case-insensitive rule, a short name in two schemas):
        # ambiguous, so unknown.
        return hits[0] if len(hits) == 1 else (render(parts, dialect), None, dialect)

    def _completes(self, extra: tuple[str, ...], depth: int, dialect: str | None, scope: Hashable) -> bool:
        """Whether the owner's engine completes a stored name of `depth` parts with the leading
        qualifiers `extra` (keys): (catalog, schema) for one part, (catalog,) for two. DuckDB also
        reads `catalog.t` as the default schema's `t`. An unknown default never matches. A leading
        owner provider id is the routing prefix (`b.cust` for b's `cust`), never another's."""
        if isinstance(scope, str) and ascii_lower(extra[0]) == ascii_lower(scope):
            extra = extra[1:]
            if not extra:
                return True
        cat, sch = (self._defaults(scope) if self._defaults else None) or (None, None)
        for names in [(cat, sch)[:3 - depth]] + ([(cat,)] if dialect == "duckdb" and depth == 1 else []):
            tail = names[len(names) - len(extra):] if len(names) >= len(extra) else (None,)
            if None not in tail and tuple((name_key(p, dialect) or ("",))[0] for p in tail) == extra:
                return True
        return False
