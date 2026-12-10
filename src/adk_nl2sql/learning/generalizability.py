"""AST Structural Diff, Skeleton Masking & Automatic Generalizability / De-Identification Engine."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import sqlglot
import sqlglot.expressions as exp

from ..identifiers import asset_key
from ..models import (
    ArtifactKind,
    AuthPrincipal,
    LearnedArtifact,
    ShareScope,
    ValueAliasMatch,
)
from ..ontology.ast_linter import physical_tables
from ..ontology.graph import EnterpriseOntologyGraph
from ..security import contains_personal_or_pii_literal

_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_QUARTER_RE = re.compile(r"\b(20\d{2}[-\s]?Q[1-4]|Q[1-4][-\s]?20\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")
# Structured failure codes: linter emits `[CODE] msg; [CODE] msg`, critic emits `CODE: msg`.
_BRACKET_CODE_RE = re.compile(r"(?:^|;\s*)\[([A-Z][A-Z0-9_]+)\]")
_LEADING_CODE_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]+)(?::|\s*$)")
FANOUT_FAILURE_CODES = frozenset({"JOIN_FANOUT_TRAP"})
ZERO_ROW_FAILURE_CODES = frozenset({"ZERO_ROWS"})
# Quoted values besides string literals: raw/dollar-quoted, hex, byte, national, bit and Postgres
# Unicode-escape (U&'..') strings.
QUOTED_VALUE_NODES = (exp.RawString, exp.HexString, exp.ByteString, exp.National, exp.BitString,
                      exp.UnicodeString)
# A portable playbook is rebuilt from these node types only; any other node fails closed.
_PLAYBOOK_NODES = (
    exp.Query, exp.With, exp.CTE, exp.TableAlias, exp.Table, exp.Column, exp.Identifier, exp.Alias,
    exp.Star, exp.From, exp.Join, exp.Where, exp.Group, exp.Having, exp.Qualify, exp.Order,
    exp.Ordered, exp.Limit, exp.Offset, exp.Window, exp.WindowSpec, exp.Literal, exp.Null,
    exp.Boolean, exp.DataType, exp.DataTypeParam, exp.Distinct, exp.Interval, exp.Tuple,
    exp.Binary, exp.Unary, exp.Predicate, exp.Func, exp.Var, exp.WithinGroup,
)
_PLACEHOLDER_RE = re.compile(r"__(?:TBL|CTE|ALIAS|COL)_\d+__")
_LITERAL_PLACEHOLDERS = frozenset({"__STR_LIT__", "__NUM_LIT__"})
_PLAYBOOK_FUNCS = frozenset({"TRY_DIVIDE", "DIV0NULL"})  # built-ins sqlglot leaves as Anonymous
_DATE_PARTS = frozenset({"YEAR", "QUARTER", "MONTH", "WEEK", "DAY", "HOUR", "MINUTE", "SECOND"})
# Keyword-valued text args: join side/kind, OVER, window frames.
_KEYWORD_ARGS = frozenset({"OVER", "LEFT", "RIGHT", "FULL", "INNER", "OUTER", "CROSS", "SEMI",
                           "ANTI", "NATURAL", "ROWS", "RANGE", "GROUPS", "UNBOUNDED",
                           "CURRENT ROW", "PRECEDING", "FOLLOWING"})


def _only_placeholders(tree: exp.Expression) -> bool:
    """Allow-list check of a de-identified tree: known node types, no comments, and the only text
    is a placeholder, a safe built-in function name, a date part or a join/window keyword."""
    for n in tree.walk():
        if not isinstance(n, _PLAYBOOK_NODES) or n.comments:
            return False
        if isinstance(n, exp.Identifier):
            ok = bool(_PLACEHOLDER_RE.fullmatch(n.name))
        elif isinstance(n, exp.Literal):
            ok = n.this in _LITERAL_PLACEHOLDERS
        elif isinstance(n, exp.Anonymous):
            ok = n.name.upper() in _PLAYBOOK_FUNCS
        elif isinstance(n, exp.Var):
            ok = n.name.upper() in _DATE_PARTS
        else:
            ok = all(v.upper() in _KEYWORD_ARGS for v in n.args.values() if isinstance(v, str))
        if not ok:
            return False
    return True


def failure_codes(reason: str) -> set[str]:
    """Structured codes in a failure reason; free-text message bodies are never interpreted."""
    codes = set(_BRACKET_CODE_RE.findall(reason))
    lead = _LEADING_CODE_RE.match(reason)
    if lead:
        codes.add(lead.group(1))
    return codes


@dataclass(frozen=True)
class QuestionSkeleton:
    skeleton: str
    slot_values: dict[str, str]


class GeneralizabilityEngine:
    """
    Separates personal user slices from generalizable enterprise schema/join truths and
    cross-provider portable analytical AST playbooks:
      - `PRIVATE_USER`: PII or personal slice (`owner_email = ...`) -> never leaves `user:{tenant}:{uid}`.
      - `TENANT_SHARED`: Verified `1:N` join pre-aggregation rules, factual column value mappings,
        and parameterized verified SQL templates -> immediately sharable within `tenant_id`!
      - `TENANT_CANDIDATE`: Uncorroborated semantic metric filter corrections -> quarantined until
        consensus (`k >= 2` users) or `SleepTimeFlywheel` shadow regression gate passes.
      - `PORTABLE_PLAYBOOK`: De-identified, schema-free `sqlglot` AST patterns (`WITH` pre-agg CTE,
        `QUALIFY` top-N, safe division) -> sharable globally across tenants AND database engines!
    """

    def __init__(self, ontology: EnterpriseOntologyGraph) -> None:
        self._ontology = ontology

    def extract_question_skeleton(
        self,
        question: str,
        value_matches: list[ValueAliasMatch] | None = None,
    ) -> QuestionSkeleton:
        """Normalizes a natural-language question into a slot-masked skeleton in <0.5ms."""
        masked = " ".join(question.strip().lower().split())
        slots: dict[str, str] = {}

        # Mask ISO dates first, then quarters, then standalone years
        for idx, m in enumerate(_ISO_DATE_RE.findall(masked)):
            slot = f"__SLOT_DATE_{idx}__"
            slots[slot] = m
            masked = masked.replace(m, slot, 1)

        for idx, m in enumerate(_QUARTER_RE.findall(masked)):
            slot = f"__SLOT_QUARTER_{idx}__"
            slots[slot] = m
            masked = masked.replace(m, slot, 1)

        for idx, m in enumerate(_YEAR_RE.findall(masked)):
            slot = f"__SLOT_YEAR_{idx}__"
            slots[slot] = m
            masked = masked.replace(m, slot, 1)

        # Mask matched categorical column values (e.g., "emea" / "north america" -> typed column slot!)
        if value_matches:
            # Sort longest phrase first to avoid partial replacement
            ordered = sorted(value_matches, key=lambda v: len(v.user_term), reverse=True)
            used_cols: set[str] = set()
            for vm in ordered:
                col_key = vm.column_name.lower()
                if col_key in used_cols:
                    continue
                pattern = re.compile(rf"\b{re.escape(vm.user_term.lower())}\b")
                if pattern.search(masked):
                    slot = f"__SLOT_VAL_{col_key.upper()}__"
                    slots[slot] = vm.canonical_value
                    masked = pattern.sub(slot, masked, count=1)
                    used_cols.add(col_key)

        # Normalize punctuation
        masked = re.sub(r"[?!.,;]+$", "", masked).strip()
        return QuestionSkeleton(skeleton=masked, slot_values=slots)

    def parameterize_sql_with_slots(
        self,
        canonical_sql: str,
        skeleton: QuestionSkeleton,
        dialect: str = "databricks",
    ) -> str | None:
        """Replaces concrete literal values in `canonical_sql` with matching skeleton slot tokens."""
        try:
            ast = sqlglot.parse_one(canonical_sql, read=dialect)
            out_sql = ast.sql()
        except Exception:
            return None

        # Replace matched slot values in SQL string literals or numeric years
        for slot_token, concrete_val in skeleton.slot_values.items():
            if slot_token.startswith("__SLOT_YEAR_") and re.search(rf"\b{re.escape(concrete_val)}\b", out_sql):
                out_sql = re.sub(rf"\b{re.escape(concrete_val)}\b", slot_token, out_sql)
            else:
                quoted = f"'{concrete_val}'"
                if quoted in out_sql:
                    out_sql = out_sql.replace(quoted, f"'{slot_token}'")
        # Every masked slot must map to a substituted literal; otherwise the template would
        # replay the original values for a different question (e.g. Q1's SQL for "Q2").
        if any(slot_token not in out_sql for slot_token in skeleton.slot_values):
            return None
        return out_sql

    def bind_template_slots(
        self,
        template_sql: str,
        skeleton: QuestionSkeleton,
    ) -> str | None:
        """Safely binds new user turn slot values into a verified SQL template."""
        if any(slot_token not in template_sql for slot_token in skeleton.slot_values):
            return None  # template ignores a slot the question sets -> would answer the wrong question
        bound = template_sql
        for slot_token, concrete_val in skeleton.slot_values.items():
            # Template SQL is in sqlglot's default dialect: sqlglot writes the literal in its
            # escaping, and engine_sql re-escapes it for the engine (a `\` on Databricks/Snowflake).
            safe_val = str(concrete_val)
            bound = bound.replace(f"'{slot_token}'", exp.Literal.string(safe_val).sql())
            if slot_token.startswith("__SLOT_YEAR_") and safe_val.isdigit():
                bound = bound.replace(slot_token, safe_val)
        if "__SLOT_" in bound:
            # Unbound slot remains -> template cannot safely satisfy this query
            return None
        return bound

    def deidentify_to_portable_playbook(
        self, sql: str, dialect: str = "databricks"
    ) -> tuple[str, str] | None:
        """
        Rebuilds a complex SQL AST (multi-table CTE pre-aggregation, QUALIFY ranking, safe ratio)
        with every identifier and literal replaced by a placeholder and comments dropped, so only
        the structural pattern is shared across tenants and engines. Returns
        `(pattern_name, anonymized_canonical_sql)`, or `None` for a trivial query or when anything
        outside the allow-list (`_only_placeholders`) remains (fail closed).
        """
        try:
            ast = sqlglot.parse_one(sql, read=dialect)
        except Exception:
            return None

        has_cte_group = any(cte.find(exp.Group) for cte in ast.find_all(exp.CTE))
        has_qualify_or_window = bool(ast.find(exp.Window) or ast.find(exp.Qualify))
        has_safe_ratio = "TRY_DIVIDE" in sql.upper() or "NULLIF" in sql.upper() or "DIV0NULL" in sql.upper()

        if not (has_cte_group or has_qualify_or_window or has_safe_ratio):
            return None

        pattern_tags: list[str] = []
        if has_cte_group:
            pattern_tags.append("cte_preagg_fanout_safe")
        if has_qualify_or_window:
            pattern_tags.append("window_ranking")
        if has_safe_ratio:
            pattern_tags.append("safe_ratio_division")
        pattern_name = "+".join(pattern_tags)

        cte_map: dict[str, str] = {}
        alias_map: dict[str, str] = {}
        table_map: dict[str, str] = {}
        col_map: dict[str, str] = {}

        def _ph(mapping: dict[str, str], name: str, prefix: str) -> exp.Identifier:
            placeholder = mapping.setdefault(name.lower(), f"__{prefix}_{len(mapping) + 1}__")
            return exp.Identifier(this=placeholder, quoted=False)

        anon_ast = ast.copy()
        # CTE names and table/subquery aliases are tenant vocabulary too.
        for ta in list(anon_ast.find_all(exp.TableAlias)):
            if ta.name:
                is_cte = isinstance(ta.parent, exp.CTE)
                ta.set("this", _ph(cte_map if is_cte else alias_map, ta.name, "CTE" if is_cte else "ALIAS"))
            for c in ta.args.get("columns") or []:
                c.replace(_ph(col_map, c.name, "COL"))

        for tbl in list(anon_ast.find_all(exp.Table)):
            tname = tbl.name.lower()
            ident = _ph(cte_map, tname, "CTE") if tname in cte_map else _ph(table_map, tname, "TBL")
            tbl.set("catalog", None)
            tbl.set("db", None)
            tbl.set("this", ident)

        for al in list(anon_ast.find_all(exp.Alias)):
            if al.alias:
                al.set("alias", _ph(col_map, al.alias, "COL"))

        for col in list(anon_ast.find_all(exp.Column)):
            col.set("this", _ph(col_map, col.name, "COL"))
            qual = (col.table or "").lower()
            if qual:
                mapping = next(
                    (m for m in (alias_map, cte_map, table_map) if qual in m), alias_map
                )
                col.set("table", _ph(mapping, qual, "ALIAS"))
            col.set("db", None)
            col.set("catalog", None)

        # Every other identifier too: USING columns, STRUCT keys, ...
        for ident in list(anon_ast.find_all(exp.Identifier)):
            if not _PLACEHOLDER_RE.fullmatch(ident.name):
                ident.replace(_ph(col_map, ident.name, "COL"))
        for q in list(anon_ast.find_all(*QUOTED_VALUE_NODES)):
            q.replace(exp.Literal.string("__STR_LIT__"))
        for lit in list(anon_ast.find_all(exp.Literal)):
            lit.set("this", "__STR_LIT__" if lit.is_string else "__NUM_LIT__")
        # Comments are dropped here, rejected by _only_placeholders and omitted by sql(): belt
        # and braces, keep all three.
        for node in anon_ast.walk():
            node.comments = None

        if not _only_placeholders(anon_ast):
            return None
        return pattern_name, anon_ast.sql(comments=False)

    def classify_and_extract_learnings(
        self,
        *,
        question: str,
        principal: AuthPrincipal,
        verified_sql: str,
        dialect: str,
        failed_attempts: list[tuple[str, str]] | None = None,
        user_correction_note: str | None = None,
        value_matches: list[ValueAliasMatch] | None = None,
        verified_by_execution: bool | None = None,
    ) -> list[LearnedArtifact]:
        """
        Extracts learnings from verified executions, self-repair traces (`failed_attempts`), and
        explicit user corrections, assigning each artifact its exact safe `ShareScope`.

        `verified_by_execution`: whether `verified_sql` actually executed successfully. Defaults
        to `True` only when no `user_correction_note` is given: taught (human-supplied) SQL is
        recorded as unverified until a later successful execution re-ingests it.
        """
        executed = (
            verified_by_execution
            if verified_by_execution is not None
            else user_correction_note is None
        )
        artifacts: list[LearnedArtifact] = []
        schema_hash = self._ontology.schema_version_hash()
        effective_val_matches = list(value_matches or [])
        q_skel = self.extract_question_skeleton(question, value_matches=effective_val_matches)
        ref_cols = self._extract_referenced_columns(verified_sql, dialect)

        try:
            # Comments dropped: no visibility check sees a value or table inside one.
            canonical_verified = sqlglot.transpile(verified_sql, read=dialect, comments=False)[0]
        except Exception:
            canonical_verified = verified_sql

        has_pii_or_personal = contains_personal_or_pii_literal(
            f"{question} {verified_sql} {user_correction_note or ''}", principal
        )

        # 1. If personal/PII slice detected -> strictly PRIVATE_USER preference!
        if has_pii_or_personal:
            if user_correction_note or failed_attempts:
                aid = self._make_id("priv", principal.tenant_id, principal.user_id, q_skel.skeleton)
                artifacts.append(
                    LearnedArtifact(
                        artifact_id=aid,
                        kind=ArtifactKind.USER_PREFERENCE,
                        scope=ShareScope.PRIVATE_USER,
                        tenant_id=principal.tenant_id,
                        author_user_id=principal.user_id,
                        title="Personal analytical slice preference",
                        trigger_skeleton=q_skel.skeleton,
                        rule_instruction=user_correction_note
                        or f"Apply user-specific filter logic from: {canonical_verified}",
                        canonical_sql_ast=canonical_verified,
                        referenced_columns=ref_cols,
                        corroborating_users=[principal.user_id],
                        verified_by_execution=executed,
                        schema_version_hash=schema_hash,
                    )
                )
            return self._with_dialect(artifacts, dialect)

        # 2. Analyze Self-Repair Traces (Iteration 1 failed -> Iteration k verified!)
        for failed_sql, failure_reason in failed_attempts or []:
            codes = failure_codes(failure_reason)

            # 2a. Join Fan-Out / Grain Trap Repair -> Pure Relational Truth -> TENANT_SHARED + PORTABLE_PLAYBOOK!
            if codes & FANOUT_FAILURE_CODES:
                diff_summary = self._summarize_ast_diff(failed_sql, verified_sql, dialect)
                aid = self._make_id("grain", principal.tenant_id, "shared", diff_summary)
                artifacts.append(
                    LearnedArtifact(
                        artifact_id=aid,
                        kind=ArtifactKind.GRAIN_JOIN_RULE,
                        scope=ShareScope.TENANT_SHARED,
                        tenant_id=principal.tenant_id,
                        author_user_id=principal.user_id,
                        title="Verified 1:N join pre-aggregation rule",
                        trigger_skeleton=q_skel.skeleton,
                        rule_instruction=(
                            f"Avoid 1:N fan-out trap ({diff_summary}): pre-aggregate child table "
                            f"in a WITH CTE before joining. Verified reference: `{canonical_verified}`"
                        ),
                        canonical_sql_ast=canonical_verified,
                        referenced_columns=ref_cols,
                        corroborating_users=[principal.user_id],
                        verified_by_execution=executed,
                        passed_regression_gate=True,
                        schema_version_hash=schema_hash,
                    )
                )

            # 2b. Zero-Row Literal Value Mismatch Repair -> Factual Catalog Value -> TENANT_SHARED!
            elif codes & ZERO_ROW_FAILURE_CODES:
                val_delta = self._extract_literal_replacement(failed_sql, verified_sql, dialect)
                if val_delta:
                    col_name, bad_lit, good_lit, owner_asset = val_delta
                    if owner_asset and self._ontology.visible(principal, [owner_asset]):
                        self._ontology.add_value_synonym(bad_lit, owner_asset, col_name, good_lit)
                        effective_val_matches.append(
                            ValueAliasMatch(
                                user_term=bad_lit,
                                asset_fqn=owner_asset,
                                column_name=col_name,
                                canonical_value=good_lit,
                                score=1.0,
                            )
                        )
                        q_skel = self.extract_question_skeleton(
                            question, value_matches=effective_val_matches
                        )
                    aid = self._make_id("val", principal.tenant_id, col_name, f"{bad_lit}->{good_lit}")
                    artifacts.append(
                        LearnedArtifact(
                            artifact_id=aid,
                            kind=ArtifactKind.VALUE_MAPPING,
                            scope=ShareScope.TENANT_SHARED,
                            tenant_id=principal.tenant_id,
                            author_user_id=principal.user_id,
                            title=f"Canonical value mapping {bad_lit!r} -> {good_lit!r}",
                            trigger_skeleton=q_skel.skeleton,
                            rule_instruction=(
                                f"Column `{col_name}` stores `{good_lit}` instead of `{bad_lit}`; "
                                f"always filter `{col_name} = '{good_lit}'`."
                            ),
                            # The verified SQL is the rule's table evidence: ref_cols misses
                            # unqualified columns of a multi-table query.
                            canonical_sql_ast=canonical_verified,
                            referenced_columns=ref_cols,
                            corroborating_users=[principal.user_id],
                            verified_by_execution=executed,
                            passed_regression_gate=True,
                            schema_version_hash=schema_hash,
                        )
                    )

        # 3. Explicit User Domain Correction -> Quarantined TENANT_CANDIDATE until consensus or eval gate!
        if user_correction_note:
            aid = self._make_id("rule", principal.tenant_id, "cand", user_correction_note.strip().lower())
            artifacts.append(
                LearnedArtifact(
                    artifact_id=aid,
                    kind=ArtifactKind.METRIC_FILTER_RULE,
                    scope=ShareScope.TENANT_CANDIDATE,
                    tenant_id=principal.tenant_id,
                    author_user_id=principal.user_id,
                    title=f"Candidate domain rule: {user_correction_note[:60]}",
                    trigger_skeleton=q_skel.skeleton,
                    rule_instruction=user_correction_note,
                    canonical_sql_ast=canonical_verified,
                    referenced_columns=ref_cols,
                    corroborating_users=[principal.user_id],
                    verified_by_execution=executed,
                    schema_version_hash=schema_hash,
                )
            )

        # 4. Parameterized template -> quarantined TENANT_CANDIDATE. "Executed" is not "correct": it is
        # shared (and served by the Tier-0 fast path) only after a user confirms it or a second user
        # independently reaches the same template (consensus in `ingest_artifacts`).
        if not user_correction_note and executed:
            tmpl_skel = q_skel
            param_sql = self.parameterize_sql_with_slots(canonical_verified, tmpl_skel, dialect="databricks")
            if not param_sql and effective_val_matches:
                # If a profiled column value appeared in the question text but is not a literal in
                # the SQL (e.g. a dedicated view/boolean column), fall back to date/year slots only.
                tmpl_skel = self.extract_question_skeleton(question, value_matches=None)
                param_sql = self.parameterize_sql_with_slots(canonical_verified, tmpl_skel, dialect="databricks")
            if param_sql:
                tid = self._make_id("tmpl", principal.tenant_id, "shared", tmpl_skel.skeleton)
                artifacts.append(
                    LearnedArtifact(
                        artifact_id=tid,
                        kind=ArtifactKind.VERIFIED_TEMPLATE,
                        scope=ShareScope.TENANT_CANDIDATE,
                        tenant_id=principal.tenant_id,
                        author_user_id=principal.user_id,
                        title=f"Verified SQL template for `{tmpl_skel.skeleton[:64]}`",
                        trigger_skeleton=tmpl_skel.skeleton,
                        rule_instruction="Parameterized verified canonical SQL template.",
                        canonical_sql_ast=param_sql,
                        slot_bindings=tmpl_skel.slot_values,
                        referenced_columns=ref_cols,
                        corroborating_users=[principal.user_id],
                        verified_by_execution=executed,
                        passed_regression_gate=False,
                        schema_version_hash=schema_hash,
                    )
                )

        # 5. De-identified portable playbook -> PORTABLE_PLAYBOOK, only from a guardrail-proven repair
        # (a detected fan-out the repair removed); a query that merely ran is no evidence for other tenants.
        repaired = any(a.kind == ArtifactKind.GRAIN_JOIN_RULE for a in artifacts)
        portable = (
            self.deidentify_to_portable_playbook(verified_sql, dialect=dialect)
            if executed and repaired else None
        )
        if portable is not None:
            pattern_name, anon_sql = portable
            pid = self._make_id("play", "global", pattern_name, anon_sql)
            artifacts.append(
                LearnedArtifact(
                    artifact_id=pid,
                    kind=ArtifactKind.PORTABLE_AST_PLAYBOOK,
                    scope=ShareScope.PORTABLE_PLAYBOOK,
                    tenant_id="*",
                    author_user_id="anonymized_system",
                    title=f"Portable SQL Playbook ({pattern_name})",
                    trigger_skeleton=pattern_name,
                    rule_instruction=(
                        f"Reusable dialect-neutral analytical AST skeleton ({pattern_name}): "
                        f"`{anon_sql}`"
                    ),
                    canonical_sql_ast=anon_sql,
                    verified_by_execution=executed,
                    passed_regression_gate=True,
                    schema_version_hash="*",
                )
            )

        return self._with_dialect(artifacts, dialect)

    @staticmethod
    def _with_dialect(artifacts: list[LearnedArtifact], dialect: str) -> list[LearnedArtifact]:
        for a in artifacts:
            if a.scope != ShareScope.PORTABLE_PLAYBOOK:
                a.sql_dialect = dialect
        return artifacts

    def _summarize_ast_diff(self, before_sql: str, after_sql: str, dialect: str) -> str:
        try:
            a1 = sqlglot.parse_one(before_sql, read=dialect)
            a2 = sqlglot.parse_one(after_sql, read=dialect)
            edits = sqlglot.diff(a1, a2)
            non_keep = [type(e).__name__ for e in edits if type(e).__name__ != "Keep"]
            ctes = [c.alias_or_name for c in a2.find_all(exp.CTE) if c.alias_or_name]
            return f"AST_edits={len(non_keep)}, added_CTEs={ctes}"
        except Exception:
            return "CTE_grain_repair"

    def _extract_literal_replacement(
        self, before_sql: str, after_sql: str, dialect: str
    ) -> tuple[str, str, str, str | None] | None:
        try:
            a1 = sqlglot.parse_one(before_sql, read=dialect)
            a2 = sqlglot.parse_one(after_sql, read=dialect)
            alias_map = self._alias_map(physical_tables(a2, dialect), dialect)  # CTE names are not tables
        except Exception:
            return None

        before_eqs = {
            c.name.lower(): lit.this
            for eq in a1.find_all(exp.EQ)
            for c in [eq.left if isinstance(eq.left, exp.Column) else None]
            for lit in [eq.right if isinstance(eq.right, exp.Literal) and lit_is_str(eq.right) else None]
            if c is not None and lit is not None
        }
        after_eqs = {
            c.name.lower(): (c, lit.this)
            for eq in a2.find_all(exp.EQ)
            for c in [eq.left if isinstance(eq.left, exp.Column) else None]
            for lit in [eq.right if isinstance(eq.right, exp.Literal) and lit_is_str(eq.right) else None]
            if c is not None and lit is not None
        }

        for col_lower, (col, new_val) in after_eqs.items():
            old_val = before_eqs.get(col_lower)
            if old_val and old_val != new_val:
                return col.name, str(old_val), str(new_val), self._column_owner(col, alias_map)
        return None

    def _column_owner(self, col: exp.Column, alias_map: dict[str, str]) -> str | None:
        """The table that stores `col`: its qualifier's table, or for an unqualified column the
        only table read that has a column of that name. None when unknown or ambiguous (a CTE
        or select-list alias may rename another table's column), so a value is never filed under
        a guessed table."""
        name = col.name.lower()
        if col.table:
            candidates = {alias_map.get(col.table.lower())} - {None}
        else:
            select = col.find_ancestor(exp.Select)
            if select is not None and any(
                isinstance(e, exp.Alias) and e.alias.lower() == name for e in select.expressions
            ):
                return None
            candidates = set(alias_map.values())
        owners = [
            fqn for fqn in candidates
            if any(c.lower() == name for c in self._ontology.assets[asset_key(fqn)].columns)
        ]
        return owners[0] if len(owners) == 1 else None

    def _alias_map(self, tables: list[tuple[str, exp.Table]], dialect: str | None) -> dict[str, str]:
        """alias (or table name), lower-cased -> ontology asset FQN for the tables a query reads."""
        index = self._ontology.name_index(dialect)
        alias_map: dict[str, str] = {}
        for _, tbl in tables:
            asset = index.lookup(tbl, dialect)[1]
            if asset is not None:
                alias_map[(tbl.alias or tbl.name).lower()] = asset.asset_fqn
        return alias_map

    def _extract_referenced_columns(self, sql: str, dialect: str) -> list[str]:
        try:
            ast = sqlglot.parse_one(sql, read=dialect)
            alias_map = self._alias_map(physical_tables(ast, dialect), dialect)
        except Exception:
            return []
        single_owner = next(iter(alias_map.values())) if len(set(alias_map.values())) == 1 else None
        refs: set[str] = set()
        for col in ast.find_all(exp.Column):
            owner = alias_map.get((col.table or "").lower()) or single_owner
            if owner:
                refs.add(f"{owner}.{col.name}")
        return sorted(refs)

    @staticmethod
    def _make_id(*parts: str) -> str:
        digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]
        return f"{parts[0]}_{digest}"


def lit_is_str(lit: exp.Literal) -> bool:
    return bool(lit.is_string)
