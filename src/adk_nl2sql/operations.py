"""One set of NL2SQL operations shared by the ADK assistant agent (as tools) and the FastAPI routes.

Every operation takes the caller's `AuthPrincipal`; writes that change shared state need the
`data_steward` role. Keeping the logic here means the agent and the REST API can never drift.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections.abc import Sequence
from typing import Any

import sqlglot
import yaml

from .agents.runtime import EnterpriseNL2SQLAgentEngine, boundary_refusal_message, json_safe_rows
from .evaluation.bird_harness import compute_bird_ex_and_soft_ex
from .identifiers import asset_key, table_parts, to_table
from .learning.memory_service import carries_stored_values, normalize_tree, parse_sql
from .models import (
    STEWARD_ROLE,
    ArtifactKind,
    AuthPrincipal,
    BusinessConcept,
    CanonicalMetric,
    JoinEdge,
    LearnedArtifact,
    NL2SQLResponse,
    OntologyCertStatus,
)
from .ontology import AutoOntologyInducer
from .ontology.ast_linter import (
    AccessRefusal,
    canonical_sql,
    parse_statements,
    render_sql,
    tables_as_run,
)
from .ontology.graph import mandatory_filters_for, metric_shown_to
from .security import principal_context

log = logging.getLogger(__name__)


def _log_refusal(principal: AuthPrincipal, provider_id: str, exc: AccessRefusal) -> None:
    """Operators see boundary refusals (a NOT_ENGINE_TEXT one is a caller bug)."""
    log.info("refused for %s on %s: %s", principal.user_id, provider_id, str(exc).partition(":")[0])
# Largest semantic-layer file accepted by import_semantic_layer (characters).
MAX_IMPORT_CHARS = 5_000_000


class OperationError(Exception):
    """Raised for caller errors (bad input, not found); `status` maps to an HTTP code."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _require_steward(principal: AuthPrincipal) -> None:
    if STEWARD_ROLE not in principal.roles:
        raise OperationError(f"'{STEWARD_ROLE}' role required for this operation.", status=403)


class NL2SQLOperations:
    def __init__(self, engine: EnterpriseNL2SQLAgentEngine) -> None:
        self.engine = engine

    @property
    def ontology(self):
        return self.engine.ontology

    async def _save(self, tenant_id: str, kind: str, item_id: str, body: Any, *,
                    delete: bool = False) -> None:
        """Persist one governance item when a store is attached. Callers save before they apply,
        so a Postgres failure leaves memory untouched."""
        store = self.engine.governance
        if store is None:
            return
        try:
            if delete:
                await store.delete(tenant_id, kind, item_id)
            else:
                await store.put(tenant_id, kind, item_id, body)
        except Exception as exc:
            # The driver's text can name hosts, roles or SQL: log it, return a generic message.
            log.exception("governance save failed (%s %s/%s)", kind, tenant_id, item_id)
            raise OperationError("could not save to the governance store; try again later",
                                 status=503) from exc

    # ---------------------------------------------------------------- questions
    async def ask(
        self, principal: AuthPrincipal, question: str, *, evidence: str | None = None,
        session_id: str | None = None, disable_tier0_cache: bool = False,
    ) -> NL2SQLResponse:
        if not question.strip():
            raise OperationError("question is empty")
        return await self.engine.ask(
            question, principal=principal, session_id=session_id, evidence=evidence,
            disable_tier0_cache=disable_tier0_cache,
        )

    # ---------------------------------------------------------------- catalog
    def _visible_asset(self, principal: AuthPrincipal, table: str, *, loose: bool = True):
        """The known table `table` names, as its engine resolves the name (`identifiers`), if the
        caller may see it. With `loose`, a name that names no table so (`Customers` for
        `s."Customers"` on Postgres) may still name the one visible table it matches with case
        and quotes ignored."""
        tbl = to_table(table.strip())
        index = self.ontology.name_index(None)
        hit = index.lookup(tbl, None)[1]
        if hit is not None:
            candidates = [hit]
        elif loose:
            candidates = index.loose(table_parts(tbl))
        else:
            candidates = []
        matches = [a for a in candidates if self.ontology.visible(principal, [a.asset_fqn])]
        if not matches:
            raise OperationError(f"table '{table}' not found or not accessible", status=404)
        if len(matches) > 1:
            raise OperationError(
                f"'{table}' is ambiguous: {[a.asset_fqn for a in matches]}; use the full name"
            )
        return matches[0]

    def _hide_existing(self, principal: AuthPrincipal, item_id: str, tables: Sequence[str] | None) -> None:
        # An existing item over tables the caller cannot see reads as missing, so it is neither
        # changed nor revealed.
        if tables is not None and not self.ontology.visible(principal, tables):
            raise OperationError(f"term or metric '{item_id}' not found", status=404)

    def list_tables(self, principal: AuthPrincipal) -> list[dict[str, Any]]:
        return [
            {"table": a.asset_fqn, "provider": a.provider_id, "description": a.description,
             "columns": len(a.columns), "rows_estimate": a.row_count_estimate}
            for a in self.ontology.assets.values() if self.ontology.visible(principal, [a.asset_fqn])
        ]

    def describe_table(self, principal: AuthPrincipal, table: str) -> dict[str, Any]:
        a = self._visible_asset(principal, table)
        sketches = self.ontology._sketches if self.ontology.visible(principal, [a.asset_fqn], values=True) else {}
        cols = []
        for c in a.columns.values():
            sk = sketches.get((asset_key(a.asset_fqn), c.name.lower()))
            cols.append({
                "name": c.name, "type": c.data_type, "primary_key": c.is_primary_key,
                "comment": c.comment, "sample_values": (sk.top_values[:5] if sk else []),
            })
        # Both sides must be visible, as in list_joins: an edge names the other table's column.
        edges = [self._edge_dict(e) for e in self.ontology.join_edges
                 if a.asset_fqn in (e.left_asset, e.right_asset)
                 and self.ontology.visible(principal, (e.left_asset, e.right_asset))]
        return {"table": a.asset_fqn, "description": a.description, "columns": cols,
                "mandatory_filters": [render_sql(f, a.mandatory_filters_dialect, self._dialect())
                                      for f in mandatory_filters_for(self.ontology, a, principal)],
                "joins": edges}

    @staticmethod
    def _edge_dict(e: JoinEdge) -> dict[str, Any]:
        return {"left": f"{e.left_asset}.{e.left_col}", "right": f"{e.right_asset}.{e.right_col}",
                "cardinality": e.cardinality.value, "status": e.cert_status.value,
                "provenance": e.provenance, "confidence": e.confidence}

    def list_joins(self, principal: AuthPrincipal, status: str | None = None) -> list[dict[str, Any]]:
        return [
            self._edge_dict(e) for e in self.ontology.join_edges
            if self.ontology.visible(principal, (e.left_asset, e.right_asset))
            and (status is None or e.cert_status.value == status)
        ]

    # ---------------------------------------------------------------- stewardship
    def set_join_status(
        self, principal: AuthPrincipal, left: str, right: str, status: str
    ) -> dict[str, Any]:
        """Approve (`certified`/`verified`) or reject (`deprecated`) an inferred join.
        `left`/`right` are `table.column` (table may be fully qualified)."""
        _require_steward(principal)
        try:
            new_status = OntologyCertStatus(status)
        except ValueError as exc:
            raise OperationError(
                f"status must be one of {[s.value for s in OntologyCertStatus]}"
            ) from exc
        lt, _, lc = left.rpartition(".")
        rt, _, rc = right.rpartition(".")
        la, ra = self._visible_asset(principal, lt), self._visible_asset(principal, rt)
        for e in self.ontology.join_edges:
            pair = {(e.left_asset, e.left_col.lower()), (e.right_asset, e.right_col.lower())}
            if pair == {(la.asset_fqn, lc.lower()), (ra.asset_fqn, rc.lower())}:
                e.cert_status = new_status
                self.ontology.upsert_join_edge(e)  # re-weights the graph
                return self._edge_dict(e)
        raise OperationError(f"no join between {left} and {right}", status=404)

    async def add_value_synonym(
        self, principal: AuthPrincipal, alias: str, table: str, column: str, value: str
    ) -> dict[str, Any]:
        """Teach that users say `alias` for the stored value `value` of `table.column`.
        The value must really exist in the column, so stewards can't plant nonsense."""
        _require_steward(principal)
        a = self._visible_asset(principal, table)
        col = next((c for c in a.columns if c.lower() == column.lower()), None)
        if col is None:
            raise OperationError(f"column '{column}' not in {a.asset_fqn}", status=404)
        adapter = self.engine.registry.get(a.provider_id)  # its owner, as execution routes it
        # An AST, so sqlglot writes the value as one string literal in the engine's own escaping
        # (a backslash escapes a quote on Databricks and Snowflake), then the gate as the caller.
        probe = (sqlglot.select("1").from_(to_table(a.asset_fqn))
                 .where(sqlglot.exp.column(col, quoted=True).eq(sqlglot.exp.Literal.string(value))).limit(1))
        fed = self.engine.federated_executor
        try:
            run = fed.deny_unapproved_reads(probe.sql(dialect=adapter.capabilities.sqlglot_dialect),
                                            adapter, [a.asset_fqn], principal)
            tbl = await adapter.execute_arrow(run, principal=principal, row_limit=1)
        except AccessRefusal as exc:
            _log_refusal(principal, adapter.provider_id, exc)
            raise OperationError(boundary_refusal_message(exc)) from exc
        except Exception as exc:  # engine text can quote row values (a failed cast)
            log.warning("value probe of %s.%s failed for %s: %s", a.asset_fqn, col, principal.user_id, exc)
            raise OperationError("could not check the value (details are in the server log)") from exc
        if tbl.num_rows == 0:
            raise OperationError(f"value '{value}' does not occur in {a.asset_fqn}.{col}")
        self.ontology.add_value_synonym(alias, a.asset_fqn, col, value)
        syn_id = f"{alias.strip().lower()}|{asset_key(a.asset_fqn)}.{col.lower()}"
        await self._save(
            "*",
            "synonym",
            syn_id,
            {"alias": alias, "asset_fqn": a.asset_fqn, "column": col, "value": value},
        )
        return {"alias": alias, "maps_to": f"{a.asset_fqn}.{col} = '{value}'"}

    async def refresh_ontology(self, principal: AuthPrincipal) -> dict[str, Any]:
        """Re-harvest catalogs and re-induce joins in place (picks up schema changes)."""
        _require_steward(principal)
        before = self.ontology.schema_version_hash()
        await AutoOntologyInducer(self.engine.registry).induce(graph=self.ontology)
        if self.engine.governance is not None:  # induction may overwrite steward items; restore them
            await self.engine.governance.load_into(self.engine)
        return {"schema_changed": before != self.ontology.schema_version_hash(),
                "tables": len(self.ontology.assets), "joins": len(self.ontology.join_edges)}

    # ---------------------------------------------------------------- glossary & instructions
    @staticmethod
    def _status(status: str) -> OntologyCertStatus:
        try:
            return OntologyCertStatus(status)
        except ValueError as exc:
            raise OperationError(
                f"status must be one of {[s.value for s in OntologyCertStatus]}"
            ) from exc

    def _dialect(self) -> str | None:
        return self.engine.registry.get(None).capabilities.sqlglot_dialect

    def _canonical_sql(self, fragment: str, what: str) -> str:
        """Steward SQL in the deployment's dialect, stored as `canonical_sql` tagged with it."""
        try:
            return canonical_sql(fragment, self._dialect())
        except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, sqlglot.errors.UnsupportedError) as exc:
            raise OperationError(f"{what} is not valid SQL: {exc}") from exc

    def _metric_body(self, m: CanonicalMetric) -> dict[str, Any]:
        """A metric as stewards read and post it: SQL in the deployment's dialect (`render_sql`)."""
        body = m.model_dump(mode="json", exclude={"sql_dialect"})
        body["canonical_sql_expr"] = render_sql(m.canonical_sql_expr, m.sql_dialect, self._dialect())
        body["required_filters"] = [render_sql(f, m.sql_dialect, self._dialect()) for f in m.required_filters]
        return body

    def list_glossary(self, principal: AuthPrincipal) -> dict[str, Any]:
        """Business terms whose tables the caller can see, and metrics per `metric_shown_to`."""
        return {
            "terms": [c.model_dump(mode="json") for c in self.ontology.concepts
                      if self.ontology.visible(principal, c.tables())],
            "metrics": [self._metric_body(m) for m in self.ontology.metrics
                        if metric_shown_to(self.ontology, m, principal)],
        }

    async def upsert_term(
        self, principal: AuthPrincipal, term_id: str, name: str, description: str = "",
        synonyms: Sequence[str] = (), tables: Sequence[str] = (), columns: Sequence[str] = (),
        status: str = "verified",
    ) -> dict[str, Any]:
        """Define a business term (glossary entry). Tables and `table.column` refs must exist."""
        _require_steward(principal)
        term_id = term_id.strip().lower().replace(" ", "_")
        old = self.ontology.get_concept(term_id)
        self._hide_existing(principal, term_id, old.tables() if old else None)
        assets = [self._visible_asset(principal, t).asset_fqn for t in tables]
        cols: list[str] = []
        for ref in columns:
            t, _, c = ref.rpartition(".")
            a = self._visible_asset(principal, t)
            col = next((k for k in a.columns if k.lower() == c.lower()), None)
            if col is None:
                raise OperationError(f"column '{c}' not in {a.asset_fqn}", status=404)
            cols.append(f"{a.asset_fqn}.{col}")
            if a.asset_fqn not in assets:
                assets.append(a.asset_fqn)
        term = BusinessConcept(
            concept_id=term_id, name=name,
            description=description, synonyms=[s.lower() for s in synonyms],
            mapped_assets=assets, mapped_columns=cols, cert_status=self._status(status),
        )
        body = term.model_dump(mode="json")
        await self._save("*", "term", term.concept_id, body)
        self.ontology.upsert_concept(term)
        return body

    async def upsert_metric(
        self, principal: AuthPrincipal, metric_id: str, display_name: str, sql_expr: str,
        tables: Sequence[str], description: str = "", synonyms: Sequence[str] = (),
        required_filters: Sequence[str] = (), status: str = "certified",
    ) -> dict[str, Any]:
        """Define a governed metric: one SQL expression the agent must reuse for this measure."""
        _require_steward(principal)
        metric_id = metric_id.strip().lower().replace(" ", "_")
        old = self.ontology.get_metric(metric_id)
        self._hide_existing(principal, metric_id, old.source_assets if old else None)
        if not tables:
            raise OperationError("a metric needs at least one source table")
        sql_expr = self._canonical_sql(sql_expr, "sql_expr")
        required_filters = [self._canonical_sql(f, "required filter") for f in required_filters]
        metric = CanonicalMetric(
            metric_id=metric_id, display_name=display_name,
            canonical_sql_expr=sql_expr, description=description,
            synonyms=[s.lower() for s in synonyms],
            source_assets=[self._visible_asset(principal, t).asset_fqn for t in tables],
            required_filters=list(required_filters), sql_dialect=self._dialect(),
            cert_status=self._status(status),
        )
        await self._save("*", "metric", metric.metric_id, metric.model_dump(mode="json"))
        self.ontology.upsert_metric(metric)
        return self._metric_body(metric)

    async def certify_term(self, principal: AuthPrincipal, term_id: str, status: str) -> dict[str, Any]:
        """Set a term's or metric's status; `deprecated` hides it from retrieval."""
        _require_steward(principal)
        new_status = self._status(status)
        term_id = term_id.strip().lower().replace(" ", "_")  # same id rule as upsert
        # Same lookup order as ontology.certify_term: metrics first.
        item = self.ontology.get_metric(term_id)
        kind = "metric" if item is not None else "term"
        item = item or self.ontology.get_concept(term_id)
        if item is None:
            raise OperationError(f"term or metric '{term_id}' not found", status=404)
        self._hide_existing(principal, term_id,
                            item.source_assets if kind == "metric" else item.tables())
        item_id = item.metric_id if kind == "metric" else item.concept_id
        await self._save("*", kind, item_id,
                         item.model_copy(update={"cert_status": new_status}).model_dump(mode="json"))
        self.ontology.certify_term(term_id, new_status)
        return {"term_id": term_id, "status": status}

    async def import_semantic_layer(
        self, principal: AuthPrincipal, fmt: str, content: str, status: str = "verified"
    ) -> dict[str, Any]:
        """Load descriptions, joins and metrics from a Wren AI MDL (`wren_mdl`, JSON), dbt
        MetricFlow (`metricflow`, YAML), Snowflake Cortex Analyst semantic model (`cortex_yaml`),
        Databricks Genie space export (`genie_space`, JSON) or LookML (`lookml`) file. Tables
        missing from the catalog are skipped. Curated question/SQL pairs are linted and executed
        as the steward, then stored like `teach`; Genie text instructions join the tenant's."""
        _require_steward(principal)
        from .adapters import semantic_importers as si

        dialect = self.engine.registry.get(None).capabilities.sqlglot_dialect
        formats = ("cortex_yaml", "genie_space", "lookml", "wren_mdl", "metricflow")
        if fmt not in formats:
            raise OperationError(f"format must be one of {sorted(formats)}")
        if len(content) > MAX_IMPORT_CHARS:
            raise OperationError(f"file is larger than {MAX_IMPORT_CHARS} characters")
        self._status(status)
        importer = getattr(si, f"import_{fmt}")
        try:
            # Wren MDL expressions are ANSI-quoted ("col" is a column), whatever the deployment.
            res = importer(self.ontology, content, status=status, can_access=lambda fqn: self.ontology.visible(principal, [fqn]),
                           dialect=None if fmt == "wren_mdl" else dialect)
        except (ValueError, KeyError, TypeError, AttributeError, SyntaxError, RecursionError,
                yaml.YAMLError) as exc:
            # Bad file. AttributeError: a list entry that is not a mapping; RecursionError: deep
            # LookML nesting recurses in lkml.
            raise OperationError(f"could not read {fmt} file: {exc}") from exc
        # shortcut: import applies before it saves; make importers return objects and apply after
        # save if partial imports matter.
        for mid in res.pop("metric_ids", []):
            await self._save("*", "metric", mid, self.ontology.get_metric(mid).model_dump(mode="json"))
        curated, instructions = res.pop("curated", []), res.pop("instructions", [])
        if fmt == "genie_space":
            res["instructions"] = await self._merge_instructions(principal, instructions, res["skipped"])
        if fmt in ("cortex_yaml", "genie_space"):
            res["verified_queries"] = 0
            for name, question, sql in curated:
                try:
                    ids = set((await self.teach(principal, question, sql))["learned"])
                except OperationError as exc:
                    res["skipped"].append(f"verified query '{name}': {exc}")
                    continue
                if any(a.artifact_id in ids and a.kind == ArtifactKind.VERIFIED_TEMPLATE
                       for a in self.engine.memory.all_artifacts()):
                    res["verified_queries"] += 1
                else:
                    res["skipped"].append(f"{name}: no shareable template")
        return res

    async def _merge_instructions(
        self, principal: AuthPrincipal, new: Sequence[str], skipped: list[str]
    ) -> int:
        """Append imported lines to the tenant's instructions (deduped); returns how many were added."""
        current = self.get_instructions(principal)
        added = [t.strip() for t in new if t.strip() and t.strip() not in current]
        if not added:
            return 0
        try:
            await self.set_instructions(principal, current + added)
        except OperationError as exc:  # a limit error is reported, not fatal to the import
            skipped.append(f"instructions: {exc}")
            return 0
        return len(added)

    def get_instructions(self, principal: AuthPrincipal) -> list[str]:
        return list(self.engine.tenant_instructions.get(principal.tenant_id, []))

    async def set_instructions(self, principal: AuthPrincipal, instructions: Sequence[str]) -> list[str]:
        """Replace the caller's tenant's standing instructions (added to every prompt)."""
        _require_steward(principal)
        clean = [t.strip() for t in instructions if t and t.strip()]
        if len(clean) > 50 or any(len(t) > 1000 for t in clean):
            raise OperationError("at most 50 instructions of up to 1000 characters each")
        await self._save(principal.tenant_id, "instructions", "all", clean)
        self.engine.tenant_instructions[principal.tenant_id] = clean
        return clean

    # ---------------------------------------------------------------- learning
    async def _run_checked_sql(self, principal: AuthPrincipal, sql: str) -> list[dict[str, Any]]:
        """Lint then execute `sql` as the caller; raise OperationError on either failure."""
        dialect = self.engine.registry.get(None).capabilities.sqlglot_dialect
        errors = [i for i in self.engine.linter.lint(sql, principal=principal, dialect=dialect)
                  if i.severity == "error"]
        if errors:
            raise OperationError("; ".join(f"[{e.code}] {e.message}" for e in errors))
        with principal_context(principal):
            try:
                tbl, _ = await self.engine.federated_executor.execute_federated_sql(
                    sql, principal=principal, source_dialect=dialect
                )
            except AccessRefusal as exc:  # a gate refusal names only the caller's own SQL
                _log_refusal(principal, "federated", exc)
                raise OperationError(boundary_refusal_message(exc)) from exc
            except Exception as exc:
                # Warehouse error text can quote row values; the caller gets a generic message.
                log.warning("SQL failed to execute for %s: %s", principal.user_id, exc)
                raise OperationError("SQL failed to execute (details are in the server log)") from exc
        return json_safe_rows(tbl)

    # ---------------------------------------------------------------- benchmarks
    async def add_benchmark(self, principal: AuthPrincipal, question: str, expected_sql: str) -> dict[str, Any]:
        """Add a question with its known-good SQL to the tenant's benchmark set (checked first)."""
        _require_steward(principal)
        if not question.strip():
            raise OperationError("question is empty")
        dialect = self.engine.registry.get(None).capabilities.sqlglot_dialect
        try:  # the linter's parse (DuckDB backtick SQL reads as SQLite); stored in `dialect`
            (tree,) = parse_statements(expected_sql, dialect)  # so list_benchmarks can read it back
        except Exception as exc:
            raise OperationError("expected_sql must be one SQL statement that parses") from exc
        # Comment-free: a comment can hide a value or table from the visibility check.
        expected_sql = tree.sql(dialect=dialect, comments=False)
        await self._run_checked_sql(principal, expected_sql)
        item = {"benchmark_id": f"b_{uuid.uuid4().hex[:10]}",
                "question": question.strip(), "expected_sql": expected_sql}
        await self._save(principal.tenant_id, "benchmark", item["benchmark_id"], item)
        self.engine.tenant_benchmarks.setdefault(principal.tenant_id, {})[item["benchmark_id"]] = item
        return item

    def list_benchmarks(self, principal: AuthPrincipal) -> list[dict[str, Any]]:
        """The tenant's benchmarks whose expected SQL reads only tables the caller can see
        (run_benchmarks runs this list). SQL with a comment (stored before comments were dropped
        at add) is shown only to unrestricted callers: a comment may hold a value or table."""
        dialect = self.engine.registry.get(None).capabilities.sqlglot_dialect
        full = "*" in principal.allowed_catalogs and not principal.row_filter_attributes
        return [b for b in self.engine.tenant_benchmarks.get(principal.tenant_id, {}).values()
                if self._visible_normalized_sql(principal, b["expected_sql"], dialect) is not None
                and (full or not any(n.comments for n in parse_sql(b["expected_sql"], dialect).walk()))]

    async def delete_benchmark(self, principal: AuthPrincipal, benchmark_id: str) -> dict[str, Any]:
        _require_steward(principal)
        bench = self.engine.tenant_benchmarks.get(principal.tenant_id, {})
        # A benchmark over tables the caller cannot see reads as missing (as in list_benchmarks).
        if benchmark_id not in {b["benchmark_id"] for b in self.list_benchmarks(principal)}:
            raise OperationError(f"benchmark '{benchmark_id}' not found", status=404)
        await self._save(principal.tenant_id, "benchmark", benchmark_id, None, delete=True)
        bench.pop(benchmark_id, None)  # a concurrent delete may have removed it already
        return {"deleted": benchmark_id}

    # shortcut: re-harvests history per call; cache per provider if history grows large.
    async def list_benchmark_candidates(self, principal: AuthPrincipal) -> list[dict[str, Any]]:
        """Draft benchmarks: certified BI queries from harvested history whose tables the steward
        can see, deduped by normalized SQL. Approve one with a question to add it."""
        _require_steward(principal)
        found: dict[str, dict[str, Any]] = {}
        for adapter in self.engine.registry.all_providers():
            dialect = adapter.capabilities.sqlglot_dialect
            for e in await adapter.harvest_query_history():
                norm = self._visible_normalized_sql(principal, e.sql, dialect) if e.is_certified_bi else None
                if norm is None:
                    continue
                cid = "c_" + hashlib.sha256(norm.encode()).hexdigest()[:12]
                if cid in found:
                    found[cid]["execution_count"] += e.execution_count
                else:
                    found[cid] = {"candidate_id": cid, "provider_id": adapter.provider_id,
                                  # Comment-free: a comment can hide a value or table from the check.
                                  "sql": sqlglot.parse_one(e.sql, read=dialect).sql(dialect=dialect, comments=False),
                                  "execution_count": e.execution_count}
        return sorted(found.values(), key=lambda c: -c["execution_count"])

    async def approve_benchmark_candidate(
        self, principal: AuthPrincipal, candidate_id: str, question: str
    ) -> dict[str, Any]:
        """Turn a candidate into a benchmark; the steward supplies the question it answers."""
        cand = next((c for c in await self.list_benchmark_candidates(principal)
                     if c["candidate_id"] == candidate_id), None)
        if cand is None:
            raise OperationError(f"candidate '{candidate_id}' not found", status=404)
        return await self.add_benchmark(principal, question, cand["sql"])

    def _visible_normalized_sql(self, principal: AuthPrincipal, sql: str, dialect: str) -> str | None:
        """Normalized SQL when every table it reads is visible to the caller, else None. Same rule
        as the linter: the name as written must be granted, and it must resolve to a known table
        the caller can see. The SQL is someone else's (benchmarks, harvested history), so SQL that
        carries stored values is withheld from row-filtered callers."""
        tree = parse_sql(sql, dialect)
        if tree is None:
            return None
        try:
            if not self.ontology.sql_tables_visible(principal, tables_as_run(tree, dialect), dialect):
                return None
        except Exception:
            return None
        if not principal.can_see((), values=carries_stored_values(tree)):
            return None
        return normalize_tree(tree)

    async def run_benchmarks(self, principal: AuthPrincipal) -> dict[str, Any]:
        """Ask every benchmark question as the caller and compare result sets with the expected
        SQL's (BIRD execution accuracy). Use after changing instructions, terms or metrics."""
        items = []
        for b in self.list_benchmarks(principal):
            row: dict[str, Any] = {"benchmark_id": b["benchmark_id"], "question": b["question"]}
            try:
                gold = await self._run_checked_sql(principal, b["expected_sql"])
                resp = await self.engine.ask(b["question"], principal=principal)
                row.update(correct=bool(compute_bird_ex_and_soft_ex(resp.rows, gold)[0]),
                           sql=resp.sql, trusted=resp.trusted)
            except OperationError as exc:  # one broken item must not sink the whole run
                row.update(correct=False, error=str(exc))
            except Exception:
                log.exception("benchmark %s failed", b["benchmark_id"])
                row.update(correct=False, error="benchmark failed (details are in the server log)")
            items.append(row)
        correct = sum(r["correct"] for r in items)
        return {"total": len(items), "correct": correct,
                "accuracy": round(correct / len(items), 4) if items else None, "items": items}

    async def teach(
        self, principal: AuthPrincipal, question: str, sql: str, note: str = ""
    ) -> dict[str, Any]:
        """Store a human-approved SQL answer. It is linted and executed first; SQL that fails
        either check is rejected instead of being remembered as 'verified'."""
        steward = STEWARD_ROLE in principal.roles
        dialect = self.engine.registry.get(None).capabilities.sqlglot_dialect
        await self._run_checked_sql(principal, sql)
        learned = await self.engine.teach_feedback(
            question=question, principal=principal, accepted_sql=sql,
            # Analysts' teachings stay tenant candidates until another user corroborates them;
            # a steward's executed SQL is trusted and shared at once.
            correction_note=note, dialect=dialect, verified_by_execution=steward,
            may_replace_shared=steward,
        )
        return {"learned": [a.artifact_id for a in learned]}

    def list_learnings(self, principal: AuthPrincipal, limit: int = 50) -> list[dict[str, Any]]:
        visible = self.engine.memory.list_visible(principal)
        return [self._learning_view(a, principal) for a in visible[:limit]]

    @staticmethod
    def _learning_view(a: LearnedArtifact, principal: AuthPrincipal) -> dict[str, Any]:
        # Voter and corroborator ids are `AuthPrincipal.key`s / user ids: other tenants (and every
        # tenant, for portable playbooks) get the lists blanked. Every row carries both counts.
        view = a.model_dump(mode="json")
        view.update(feedback_count=len(a.feedback_by), corroboration_count=len(a.corroborating_users))
        if a.tenant_id != principal.tenant_id:
            view.update(feedback_by=[], corroborating_users=[])
        return view

    async def answer_feedback(
        self, principal: AuthPrincipal, learning_id: str, correct: bool
    ) -> dict[str, Any]:
        """Mark an answer that came from a learned template as right or wrong; wrong answers
        demote the template and enough of them retire it."""
        try:
            art = await self.engine.memory.record_feedback(learning_id, principal, correct=correct)
        except PermissionError as exc:
            raise OperationError(str(exc), status=403) from exc
        if art is None:
            raise OperationError(f"learning '{learning_id}' not found", status=404)
        return {"learning_id": learning_id, "recorded": "correct" if correct else "wrong"}

    async def delete_learning(self, principal: AuthPrincipal, learning_id: str) -> dict[str, Any]:
        """Delete a learning: its author, a tenant admin, or a platform admin for playbooks."""
        try:
            deleted = await self.engine.memory.delete_artifact(learning_id, principal)
        except PermissionError as exc:
            raise OperationError(str(exc), status=403) from exc
        if not deleted:
            raise OperationError(f"learning '{learning_id}' not found", status=404)
        return {"deleted": learning_id}

    def health(self) -> dict[str, Any]:
        return {"tables": len(self.ontology.assets), "joins": len(self.ontology.join_edges),
                "schema_version_hash": self.ontology.schema_version_hash(),
                "learnings": len(self.engine.memory.all_artifacts())}
