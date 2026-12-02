"""FastAPI REST Service for Enterprise Auto-Ontology & Self-Learning NL2SQL on Google ADK."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .adapters.osi_yaml_adapter import OsiSemanticInterchangeAdapter
from .agents.runtime import EnterpriseNL2SQLAgentEngine
from .models import AuthPrincipal, NL2SQLResponse


class AskRequest(BaseModel):
    question: str
    user_id: str = "analyst"
    tenant_id: str = "default_enterprise"
    roles: list[str] = Field(default_factory=lambda: ["analyst"])
    allowed_catalogs: list[str] = Field(default_factory=lambda: ["*"])
    obo_token: str | None = None
    session_id: str | None = None
    disable_tier0_cache: bool = False


class TeachRequest(BaseModel):
    question: str
    accepted_sql: str
    correction_note: str
    dialect: str = "databricks"
    user_id: str = "analyst"
    tenant_id: str = "default_enterprise"


def create_app(engine: EnterpriseNL2SQLAgentEngine) -> FastAPI:
    app = FastAPI(
        title="Enterprise Auto-Ontology & Self-Learning NL2SQL (Google ADK 2.15+)",
        version="0.1.0",
    )

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "assets_indexed": len(engine.ontology.assets),
            "join_edges": len(engine.ontology.join_edges),
            "canonical_metrics": len(engine.ontology.metrics),
            "schema_version_hash": engine.ontology.schema_version_hash(),
            "active_learnings": len(engine.memory.all_artifacts()),
        }

    @app.post("/v1/ask", response_model=NL2SQLResponse)
    async def ask(req: AskRequest) -> NL2SQLResponse:
        principal = AuthPrincipal(
            user_id=req.user_id,
            tenant_id=req.tenant_id,
            roles=tuple(req.roles),
            allowed_catalogs=tuple(req.allowed_catalogs),
            obo_token=req.obo_token,
        )
        return await engine.ask(
            req.question,
            principal=principal,
            session_id=req.session_id,
            disable_tier0_cache=req.disable_tier0_cache,
        )

    @app.post("/v1/teach")
    async def teach(req: TeachRequest) -> dict[str, object]:
        principal = AuthPrincipal(user_id=req.user_id, tenant_id=req.tenant_id)
        learned = await engine.teach_feedback(
            question=req.question,
            principal=principal,
            accepted_sql=req.accepted_sql,
            correction_note=req.correction_note,
            dialect=req.dialect,
        )
        return {
            "ingested": [a.model_dump() for a in learned],
        }

    @app.get("/v1/ontology/summary")
    async def ontology_summary() -> dict[str, object]:
        return {
            "schema_version_hash": engine.ontology.schema_version_hash(),
            "assets": [a.model_dump() for a in engine.ontology.assets.values()],
            "join_edges": [e.model_dump() for e in engine.ontology.join_edges],
            "metrics": [m.model_dump() for m in engine.ontology.metrics],
        }

    @app.get("/v1/memory/shared")
    async def shared_memory(tenant_id: str = "default_enterprise") -> dict[str, object]:
        items = [
            a.model_dump()
            for a in engine.memory.all_artifacts()
            if a.tenant_id in (tenant_id, "*") and a.scope.value != "private_user"
        ]
        return {"count": len(items), "artifacts": items}

    @app.get("/v1/flywheel/datasets")
    async def flywheel_datasets() -> dict[str, object]:
        return {
            "dpo_pairs": len(engine.flywheel.dpo_dataset),
            "retriever_contrastive_pairs": len(engine.flywheel.retriever_dataset),
        }

    osi_adapter = OsiSemanticInterchangeAdapter(engine.ontology)

    @app.get("/v1/ontology/osi")
    async def export_osi_model() -> dict[str, object]:
        return osi_adapter.export_dict()

    return app
