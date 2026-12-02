"""Open Semantic Interchange (OSI / NVIDIA Auto-Ontology YAML & JSON) Metadata Adapter."""

from __future__ import annotations

from typing import Any

import httpx
import yaml

from ..models import (
    AssetTier,
    BusinessConcept,
    CanonicalMetric,
    ColumnMetadata,
    JoinCardinality,
    JoinEdge,
    OntologyCertStatus,
    PhysicalAssetNode,
)
from ..ontology.graph import EnterpriseOntologyGraph


class OsiSemanticInterchangeAdapter:
    """
    Boundary metadata interchange adapter for importing/exporting `EnterpriseOntologyGraph`
    models in Open Semantic Interchange (OSI / `NVIDIA/auto-ontology`) YAML & JSON format,
    parallel to Unity Catalog Metric Views YAML and Snowflake Cortex YAML sync.
    """

    def __init__(self, ontology: EnterpriseOntologyGraph) -> None:
        self._ontology = ontology

    def export_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "format": "osi_semantic_interchange",
            "tables": [
                {
                    "asset_fqn": a.asset_fqn,
                    "provider_id": a.provider_id,
                    "tier": a.tier.value,
                    "description": a.description,
                    "primary_keys": a.primary_keys,
                    "mandatory_filters": a.mandatory_filters,
                    "columns": [c.model_dump() for c in a.columns.values()],
                }
                for a in self._ontology.assets.values()
            ],
            "terms": [
                {
                    "term_id": c.concept_id,
                    "name": c.name,
                    "synonyms": c.synonyms,
                    "description": c.description,
                    "mapped_assets": c.mapped_assets,
                    "mapped_columns": c.mapped_columns,
                    "cert_status": c.cert_status.value,
                }
                for c in self._ontology.concepts
            ],
            "metrics": [
                {
                    "metric_id": m.metric_id,
                    "display_name": m.display_name,
                    "synonyms": m.synonyms,
                    "description": m.description,
                    "sql_expr": m.canonical_sql_expr,
                    "source_assets": m.source_assets,
                    "required_filters": m.required_filters,
                    "default_grain": m.default_grain,
                    "cert_status": m.cert_status.value,
                }
                for m in self._ontology.metrics
            ],
            "relationships": [
                {
                    "left_asset": e.left_asset,
                    "left_col": e.left_col,
                    "right_asset": e.right_asset,
                    "right_col": e.right_col,
                    "cardinality": e.cardinality.value,
                    "confidence": e.confidence,
                    "provenance": e.provenance,
                    "cert_status": e.cert_status.value,
                }
                for e in self._ontology.join_edges
            ],
        }

    def export_yaml(self) -> str:
        return yaml.safe_dump(self.export_dict(), sort_keys=False)

    def import_dict(
        self, payload: dict[str, Any], default_provider_id: str = "databricks_lakehouse"
    ) -> dict[str, int]:
        t_cnt = c_cnt = m_cnt = r_cnt = 0

        for tbl in payload.get("tables", []):
            cols = {
                c["name"]: ColumnMetadata(**c) if isinstance(c, dict) else c
                for c in tbl.get("columns", [])
            }
            self._ontology.upsert_asset(
                PhysicalAssetNode(
                    asset_fqn=str(tbl["asset_fqn"]),
                    provider_id=str(tbl.get("provider_id") or default_provider_id),
                    tier=AssetTier(tbl.get("tier") or "gold"),
                    description=str(tbl.get("description") or ""),
                    primary_keys=list(tbl.get("primary_keys") or []),
                    mandatory_filters=list(tbl.get("mandatory_filters") or []),
                    columns=cols,
                )
            )
            t_cnt += 1

        for term in payload.get("terms", []):
            self._ontology.upsert_concept(
                BusinessConcept(
                    concept_id=str(term["term_id"]),
                    name=str(term.get("name") or term["term_id"]),
                    synonyms=list(term.get("synonyms") or []),
                    description=str(term.get("description") or ""),
                    mapped_assets=list(term.get("mapped_assets") or []),
                    mapped_columns=list(term.get("mapped_columns") or []),
                    cert_status=OntologyCertStatus(term.get("cert_status") or "draft"),
                )
            )
            c_cnt += 1

        for msr in payload.get("metrics", []):
            self._ontology.upsert_metric(
                CanonicalMetric(
                    metric_id=str(msr["metric_id"]),
                    display_name=str(msr.get("display_name") or msr["metric_id"]),
                    synonyms=list(msr.get("synonyms") or []),
                    description=str(msr.get("description") or ""),
                    canonical_sql_expr=str(msr.get("sql_expr") or msr.get("canonical_sql_expr")),
                    source_assets=list(msr.get("source_assets") or []),
                    required_filters=list(msr.get("required_filters") or []),
                    default_grain=list(msr.get("default_grain") or []),
                    cert_status=OntologyCertStatus(msr.get("cert_status") or "certified"),
                )
            )
            m_cnt += 1

        for rel in payload.get("relationships", []):
            self._ontology.upsert_join_edge(
                JoinEdge(
                    left_asset=str(rel["left_asset"]),
                    left_col=str(rel["left_col"]),
                    right_asset=str(rel["right_asset"]),
                    right_col=str(rel["right_col"]),
                    cardinality=JoinCardinality(rel.get("cardinality") or "N:1"),
                    confidence=float(rel.get("confidence") or 0.9),
                    provenance="nvidia_auto_ontology",
                    cert_status=OntologyCertStatus(rel.get("cert_status") or "verified"),
                )
            )
            r_cnt += 1

        return {
            "tables_imported": t_cnt,
            "terms_imported": c_cnt,
            "metrics_imported": m_cnt,
            "relationships_imported": r_cnt,
        }

    def import_yaml(
        self, yaml_text: str, default_provider_id: str = "databricks_lakehouse"
    ) -> dict[str, int]:
        doc = yaml.safe_load(yaml_text) or {}
        return self.import_dict(doc, default_provider_id=default_provider_id)

    async def sync_from_remote_api(
        self,
        base_url: str = "http://localhost:3000",
        api_key: str | None = None,
        default_provider_id: str = "databricks_lakehouse",
    ) -> dict[str, int]:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(f"{base_url.rstrip('/')}/api/model/export", headers=headers)
            resp.raise_for_status()
            return self.import_dict(resp.json(), default_provider_id=default_provider_id)
