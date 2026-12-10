"""Open Semantic Interchange (OSI / NVIDIA Auto-Ontology YAML & JSON) Metadata Adapter."""

from __future__ import annotations

from typing import Any

import httpx
import yaml
from sqlglot.errors import ParseError, TokenError, UnsupportedError

from ..models import (
    AssetTier,
    AuthPrincipal,
    BusinessConcept,
    CanonicalMetric,
    ColumnMetadata,
    JoinCardinality,
    JoinEdge,
    OntologyCertStatus,
    PhysicalAssetNode,
)
from ..ontology.ast_linter import canonical_sql, render_sql
from ..ontology.graph import EnterpriseOntologyGraph, mandatory_filters_for, metric_shown_to


class OsiSemanticInterchangeAdapter:
    """
    Boundary metadata interchange adapter for importing/exporting `EnterpriseOntologyGraph`
    models in Open Semantic Interchange (OSI / `NVIDIA/auto-ontology`) YAML & JSON format,
    parallel to Unity Catalog Metric Views YAML and Snowflake Cortex YAML sync.
    """

    def __init__(self, ontology: EnterpriseOntologyGraph) -> None:
        self._ontology = ontology

    def export_dict(self, principal: AuthPrincipal | None = None) -> dict[str, Any]:
        """`principal` limits the export to the caller's tables: a term or relationship is kept
        only if every table it touches is visible; metrics follow `metric_shown_to` and mandatory
        filters `mandatory_filters_for` (both may hold stored values mined from history). SQL is
        exported in sqlglot's default dialect, the form `import_dict(dialect=None)` reads back."""
        onto = self._ontology
        granted = (lambda fqn: onto.visible(principal, [fqn])) if principal else (lambda _fqn: True)
        ok = lambda assets: all(granted(a) for a in assets)  # noqa: E731

        def col(c: ColumnMetadata) -> dict[str, Any]:
            d = c.model_dump()
            fk = d.get("foreign_key_target")
            if fk and not granted(fk.rpartition(".")[0]):
                d["foreign_key_target"] = None  # names a hidden table's column
            return d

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
                    "mandatory_filters": [render_sql(f, a.mandatory_filters_dialect, None) for f in (
                        mandatory_filters_for(onto, a, principal) if principal is not None else a.mandatory_filters)],
                    "columns": [col(c) for c in a.columns.values()],
                }
                for a in self._ontology.assets.values() if granted(a.asset_fqn)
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
                for c in self._ontology.concepts if ok(c.tables())
            ],
            "metrics": [
                {
                    "metric_id": m.metric_id,
                    "display_name": m.display_name,
                    "synonyms": m.synonyms,
                    "description": m.description,
                    "sql_expr": render_sql(m.canonical_sql_expr, m.sql_dialect, None),
                    "source_assets": m.source_assets,
                    "required_filters": [render_sql(f, m.sql_dialect, None) for f in m.required_filters],
                    "default_grain": m.default_grain,
                    "cert_status": m.cert_status.value,
                }
                for m in self._ontology.metrics
                if principal is None or metric_shown_to(onto, m, principal)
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
                for e in self._ontology.join_edges if ok((e.left_asset, e.right_asset))
            ],
        }

    def export_yaml(self) -> str:
        return yaml.safe_dump(self.export_dict(), sort_keys=False)

    def import_dict(
        self, payload: dict[str, Any], default_provider_id: str = "databricks_lakehouse",
        dialect: str | None = None,
    ) -> dict[str, Any]:
        """`dialect`: the file's SQL dialect (None: this adapter's own export, sqlglot default).
        Filters and metric SQL are stored as `canonical_sql`; a table or metric whose SQL does not
        parse is skipped and listed in `skipped` (the rest still imports). A table without its
        own `provider_id` is (re)assigned to `default_provider_id`: pass the id of the provider
        that holds it, or a table of a provider the engine does not know is hidden and refused."""
        t_cnt = c_cnt = m_cnt = r_cnt = 0
        skipped: list[str] = []

        for tbl in payload.get("tables", []):
            try:
                filters = [canonical_sql(f, dialect) for f in tbl.get("mandatory_filters") or []]
            except (ParseError, TokenError, UnsupportedError) as exc:
                skipped.append(f"table '{tbl.get('asset_fqn')}': unparseable mandatory filter ({exc})")
                continue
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
                    mandatory_filters=filters,
                    mandatory_filters_dialect=dialect,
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
            try:
                expr = canonical_sql(str(msr.get("sql_expr") or msr.get("canonical_sql_expr")), dialect)
                req = [canonical_sql(f, dialect) for f in msr.get("required_filters") or []]
            except (ParseError, TokenError, UnsupportedError) as exc:
                skipped.append(f"metric '{msr.get('metric_id')}': unparseable SQL ({exc})")
                continue
            self._ontology.upsert_metric(
                CanonicalMetric(
                    metric_id=str(msr["metric_id"]),
                    display_name=str(msr.get("display_name") or msr["metric_id"]),
                    synonyms=list(msr.get("synonyms") or []),
                    description=str(msr.get("description") or ""),
                    canonical_sql_expr=expr,
                    source_assets=list(msr.get("source_assets") or []),
                    required_filters=req,
                    sql_dialect=dialect,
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
            "skipped": skipped,
        }

    def import_yaml(
        self, yaml_text: str, default_provider_id: str = "databricks_lakehouse"
    ) -> dict[str, Any]:
        """`import_dict` for YAML text (see its note on `default_provider_id`)."""
        doc = yaml.safe_load(yaml_text) or {}
        return self.import_dict(doc, default_provider_id=default_provider_id)

    async def sync_from_remote_api(
        self,
        base_url: str = "http://localhost:3000",
        api_key: str | None = None,
        default_provider_id: str = "databricks_lakehouse",
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(f"{base_url.rstrip('/')}/api/model/export", headers=headers)
            resp.raise_for_status()
            return self.import_dict(resp.json(), default_provider_id=default_provider_id)
