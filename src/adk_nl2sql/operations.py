"""One set of NL2SQL operations shared by the ADK assistant agent (as tools) and the FastAPI routes.

Every operation takes the caller's `AuthPrincipal`; writes that change shared state need the
`data_steward` role. Keeping the logic here means the agent and the REST API can never drift.
"""

from __future__ import annotations

from typing import Any

from .agents.runtime import EnterpriseNL2SQLAgentEngine
from .models import AuthPrincipal, JoinEdge, NL2SQLResponse, OntologyCertStatus
from .ontology import AutoOntologyInducer
from .security import principal_context

STEWARD_ROLE = "data_steward"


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
    def _visible_asset(self, principal: AuthPrincipal, table: str):
        key = table.strip().lower()
        matches = [
            a for fqn, a in self.ontology.assets.items()
            if (fqn.lower() == key or fqn.lower().split(".")[-1] == key)
            and principal.can_access_asset(a.asset_fqn)
        ]
        if not matches:
            raise OperationError(f"table '{table}' not found or not accessible", status=404)
        if len(matches) > 1:
            raise OperationError(
                f"'{table}' is ambiguous: {[a.asset_fqn for a in matches]}; use the full name"
            )
        return matches[0]

    def list_tables(self, principal: AuthPrincipal) -> list[dict[str, Any]]:
        return [
            {"table": a.asset_fqn, "provider": a.provider_id, "description": a.description,
             "columns": len(a.columns), "rows_estimate": a.row_count_estimate}
            for a in self.ontology.assets.values() if principal.can_access_asset(a.asset_fqn)
        ]

    def describe_table(self, principal: AuthPrincipal, table: str) -> dict[str, Any]:
        a = self._visible_asset(principal, table)
        # Sketches are profiled without row filters: never show them to row-filtered callers.
        sketches = {} if principal.row_filter_attributes else self.ontology._sketches
        cols = []
        for c in a.columns.values():
            sk = sketches.get((a.asset_fqn.lower(), c.name.lower()))
            cols.append({
                "name": c.name, "type": c.data_type, "primary_key": c.is_primary_key,
                "comment": c.comment, "sample_values": (sk.top_values[:5] if sk else []),
            })
        edges = [self._edge_dict(e) for e in self.ontology.join_edges
                 if a.asset_fqn in (e.left_asset, e.right_asset)]
        return {"table": a.asset_fqn, "description": a.description, "columns": cols,
                "mandatory_filters": a.mandatory_filters, "joins": edges}

    @staticmethod
    def _edge_dict(e: JoinEdge) -> dict[str, Any]:
        return {"left": f"{e.left_asset}.{e.left_col}", "right": f"{e.right_asset}.{e.right_col}",
                "cardinality": e.cardinality.value, "status": e.cert_status.value,
                "provenance": e.provenance, "confidence": e.confidence}

    def list_joins(self, principal: AuthPrincipal, status: str | None = None) -> list[dict[str, Any]]:
        return [
            self._edge_dict(e) for e in self.ontology.join_edges
            if principal.can_access_asset(e.left_asset) and principal.can_access_asset(e.right_asset)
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
        adapter = self.engine.registry.resolve_for_asset(a.asset_fqn)
        lit = value.replace("'", "''")
        q_col = '"' + col.replace('"', '""') + '"'
        tbl = await adapter.execute_arrow(
            f"SELECT 1 FROM {a.asset_fqn} WHERE {q_col} = '{lit}' LIMIT 1",
            principal=principal, row_limit=1,
        )
        if tbl.num_rows == 0:
            raise OperationError(f"value '{value}' does not occur in {a.asset_fqn}.{col}")
        self.ontology.add_value_synonym(alias, a.asset_fqn, col, value)
        return {"alias": alias, "maps_to": f"{a.asset_fqn}.{col} = '{value}'"}

    async def refresh_ontology(self, principal: AuthPrincipal) -> dict[str, Any]:
        """Re-harvest catalogs and re-induce joins in place (picks up schema changes)."""
        _require_steward(principal)
        before = self.ontology.schema_version_hash()
        await AutoOntologyInducer(self.engine.registry).induce(graph=self.ontology)
        return {"schema_changed": before != self.ontology.schema_version_hash(),
                "tables": len(self.ontology.assets), "joins": len(self.ontology.join_edges)}

    # ---------------------------------------------------------------- learning
    async def teach(
        self, principal: AuthPrincipal, question: str, sql: str, note: str = ""
    ) -> dict[str, Any]:
        """Store a human-approved SQL answer. It is linted and executed first; SQL that fails
        either check is rejected instead of being remembered as 'verified'."""
        steward = STEWARD_ROLE in principal.roles
        adapter = self.engine.registry.get(None)
        dialect = adapter.capabilities.sqlglot_dialect
        errors = [i for i in self.engine.linter.lint(sql, principal=principal, dialect=dialect)
                  if i.severity == "error"]
        if errors:
            raise OperationError("; ".join(f"[{e.code}] {e.message}" for e in errors))
        with principal_context(principal):
            try:
                await self.engine.federated_executor.execute_federated_sql(
                    sql, principal=principal, source_dialect=dialect
                )
            except Exception as exc:
                raise OperationError(f"SQL failed to execute: {exc}") from exc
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
        return [a.model_dump(mode="json") for a in visible[:limit]]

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
