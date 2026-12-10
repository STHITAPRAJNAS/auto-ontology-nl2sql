"""FastAPI service: NL2SQL questions, the conversational assistant agent, and platform management.

Callers authenticate with `Authorization: Bearer <api key>`. Each key maps to a fixed identity
(user, tenant, roles, catalogs) configured server-side, so callers can no longer claim their own
roles or tenant in the request body. Keys come from `create_app(api_keys=...)` or the JSON file
named by `NL2SQL_API_KEYS_FILE`:

    {"<key>": {"user_id": "ana", "tenant_id": "acme", "roles": ["analyst", "data_steward"],
               "allowed_catalogs": ["*"]}}
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from .adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter
from .agents.assistant import NL2SQLAssistant
from .agents.runtime import EnterpriseNL2SQLAgentEngine
from .models import AuthPrincipal, NL2SQLResponse
from .operations import STEWARD_ROLE, NL2SQLOperations, OperationError


class AskRequest(BaseModel):
    question: str
    evidence: str | None = None
    session_id: str | None = None
    disable_tier0_cache: bool = False


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class TeachRequest(BaseModel):
    question: str
    sql: str
    note: str = ""


class FeedbackRequest(BaseModel):
    correct: bool


class JoinStatusRequest(BaseModel):
    left: str
    right: str
    status: str


class SynonymRequest(BaseModel):
    alias: str
    table: str
    column: str
    value: str


class TermRequest(BaseModel):
    term_id: str
    name: str
    description: str = ""
    synonyms: list[str] = []
    tables: list[str] = []
    columns: list[str] = []
    status: str = "verified"


class MetricRequest(BaseModel):
    metric_id: str
    display_name: str
    sql_expr: str
    tables: list[str]
    description: str = ""
    synonyms: list[str] = []
    required_filters: list[str] = []
    status: str = "certified"


class StatusRequest(BaseModel):
    status: str


class BenchmarkRequest(BaseModel):
    question: str
    expected_sql: str


class ImportRequest(BaseModel):
    format: str  # wren_mdl | metricflow | cortex_yaml | genie_space | lookml
    content: str
    status: str = "verified"


class ApproveCandidateRequest(BaseModel):
    question: str


class InstructionsRequest(BaseModel):
    instructions: list[str]


def load_api_keys(path: str | None = None) -> dict[str, AuthPrincipal]:
    path = path or os.environ.get("NL2SQL_API_KEYS_FILE")
    if not path:
        return {}
    raw: dict[str, dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        key: AuthPrincipal(
            user_id=v["user_id"], tenant_id=v.get("tenant_id", "default_enterprise"),
            roles=tuple(v.get("roles", ["analyst"])),
            allowed_catalogs=tuple(v.get("allowed_catalogs", [])),  # none listed: no table
            row_filter_attributes=v.get("row_filter_attributes", {}),
        )
        for key, v in raw.items()
    }


def create_app(
    engine: EnterpriseNL2SQLAgentEngine,
    *,
    api_keys: dict[str, AuthPrincipal] | None = None,
    assistant: NL2SQLAssistant | None = None,
) -> FastAPI:
    keys = api_keys if api_keys is not None else load_api_keys()
    if not keys:
        raise RuntimeError("No API keys configured: pass api_keys= or set NL2SQL_API_KEYS_FILE.")
    ops = NL2SQLOperations(engine)
    bot = assistant or NL2SQLAssistant(ops)
    osi = OsiSemanticInterchangeAdapter(engine.ontology)
    bearer = HTTPBearer(auto_error=False)

    def caller(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> AuthPrincipal:
        token = cred.credentials if cred else ""
        for key, principal in keys.items():
            if token and hmac.compare_digest(token, key):
                return principal
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    app = FastAPI(title="ADK Auto-Ontology NL2SQL", version="0.2.0")

    @app.exception_handler(OperationError)
    async def _op_error(_: Request, exc: OperationError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", **ops.health()}

    # ---- questions & assistant
    @app.post("/v1/ask", response_model=NL2SQLResponse)
    async def ask(req: AskRequest, p: AuthPrincipal = Depends(caller)) -> NL2SQLResponse:
        return await ops.ask(p, req.question, evidence=req.evidence,
                             session_id=req.session_id, disable_tier0_cache=req.disable_tier0_cache)

    @app.post("/v1/agent/chat")
    async def chat(req: ChatRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await bot.chat(p, req.message, session_id=req.session_id)

    # ---- catalog
    @app.get("/v1/tables")
    async def tables(p: AuthPrincipal = Depends(caller)) -> list[dict[str, Any]]:
        return ops.list_tables(p)

    @app.get("/v1/tables/{table}")
    async def table(table: str, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return ops.describe_table(p, table)

    @app.get("/v1/joins")
    async def joins(status: str | None = None, p: AuthPrincipal = Depends(caller)) -> list[dict[str, Any]]:
        return ops.list_joins(p, status)

    @app.get("/v1/ontology/osi")
    async def export_osi(p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        # Catalog dump (assets, filters, metrics): stewards only, limited to their granted tables.
        if STEWARD_ROLE not in p.roles:
            raise HTTPException(status_code=403, detail=f"'{STEWARD_ROLE}' role required")
        return osi.export_dict(p)

    # ---- stewardship (data_steward role enforced in operations)
    @app.post("/v1/joins/status")
    async def join_status(req: JoinStatusRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return ops.set_join_status(p, req.left, req.right, req.status)

    @app.post("/v1/synonyms")
    async def synonym(req: SynonymRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.add_value_synonym(p, req.alias, req.table, req.column, req.value)

    @app.post("/v1/ontology/refresh")
    async def refresh(p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.refresh_ontology(p)

    # ---- glossary, metrics, instructions (writes need data_steward)
    @app.get("/v1/glossary")
    async def glossary(p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return ops.list_glossary(p)

    @app.post("/v1/glossary/terms")
    async def upsert_term(req: TermRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.upsert_term(p, **req.model_dump())

    @app.post("/v1/glossary/metrics")
    async def upsert_metric(req: MetricRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.upsert_metric(p, **req.model_dump())

    @app.post("/v1/glossary/{term_id}/status")
    async def certify(term_id: str, req: StatusRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.certify_term(p, term_id, req.status)

    @app.post("/v1/ontology/import")
    async def import_semantic(req: ImportRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.import_semantic_layer(p, req.format, req.content, req.status)

    @app.get("/v1/instructions")
    async def get_instructions(p: AuthPrincipal = Depends(caller)) -> list[str]:
        return ops.get_instructions(p)

    @app.put("/v1/instructions")
    async def set_instructions(req: InstructionsRequest, p: AuthPrincipal = Depends(caller)) -> list[str]:
        return await ops.set_instructions(p, req.instructions)

    # ---- benchmarks (adding/removing needs data_steward; anyone in the tenant can run them)
    @app.get("/v1/benchmarks")
    async def list_benchmarks(p: AuthPrincipal = Depends(caller)) -> list[dict[str, Any]]:
        return ops.list_benchmarks(p)

    @app.post("/v1/benchmarks")
    async def add_benchmark(req: BenchmarkRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.add_benchmark(p, req.question, req.expected_sql)

    @app.delete("/v1/benchmarks/{benchmark_id}")
    async def delete_benchmark(benchmark_id: str, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.delete_benchmark(p, benchmark_id)

    @app.get("/v1/benchmarks/candidates")
    async def benchmark_candidates(p: AuthPrincipal = Depends(caller)) -> list[dict[str, Any]]:
        return await ops.list_benchmark_candidates(p)

    @app.post("/v1/benchmarks/candidates/{candidate_id}/approve")
    async def approve_candidate(
        candidate_id: str, req: ApproveCandidateRequest, p: AuthPrincipal = Depends(caller)
    ) -> dict[str, Any]:
        return await ops.approve_benchmark_candidate(p, candidate_id, req.question)

    @app.post("/v1/benchmarks/run")
    async def run_benchmarks(p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.run_benchmarks(p)

    # ---- learning
    @app.post("/v1/teach")
    async def teach(req: TeachRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.teach(p, req.question, req.sql, req.note)

    @app.get("/v1/learnings")
    async def learnings(limit: int = 50, p: AuthPrincipal = Depends(caller)) -> list[dict[str, Any]]:
        return ops.list_learnings(p, limit)

    @app.post("/v1/learnings/{learning_id}/feedback")
    async def feedback(learning_id: str, req: FeedbackRequest, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.answer_feedback(p, learning_id, req.correct)

    @app.delete("/v1/learnings/{learning_id}")
    async def delete_learning(learning_id: str, p: AuthPrincipal = Depends(caller)) -> dict[str, Any]:
        return await ops.delete_learning(p, learning_id)

    app.state.ops = ops
    app.state.assistant = bot
    return app
