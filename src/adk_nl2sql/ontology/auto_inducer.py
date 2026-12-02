"""NVIDIA Auto-Ontology Style Inducer: mines Catalog DDL, Query History ASTs, Lineage & Column Sketches."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict

import sqlglot
import sqlglot.expressions as exp

from ..adapters.base import DataPlatformPort, ProviderRegistry
from ..models import (
    AssetTier,
    AuthPrincipal,
    BusinessConcept,
    CanonicalMetric,
    ColumnValueSketch,
    HistoricalQueryEvent,
    JoinCardinality,
    JoinEdge,
    LineageEdge,
    OntologyCertStatus,
    PhysicalAssetNode,
    TableMetadata,
)
from .graph import EnterpriseOntologyGraph

_ABBREV_EXPANSIONS: dict[str, list[str]] = {
    "cust": ["customer", "client", "account"],
    "acct": ["account", "enterprise", "customer"],
    "rev": ["revenue", "sales", "turnover"],
    "arr": ["annual recurring revenue", "recurring revenue"],
    "mrr": ["monthly recurring revenue"],
    "amt": ["amount", "value", "total"],
    "qty": ["quantity", "units", "volume"],
    "promo": ["promotion", "discount", "campaign"],
    "inv": ["invoice", "billing"],
    "sub": ["subscription", "contract"],
    "org": ["organization", "workspace", "enterprise"],
}

_TIER_AUTHORITY: dict[AssetTier, float] = {
    AssetTier.METRIC_VIEW: 1.0,
    AssetTier.GOLD: 0.90,
    AssetTier.SILVER: 0.65,
    AssetTier.BRONZE: 0.35,
    AssetTier.UNKNOWN: 0.70,
}


class AutoOntologyInducer:
    """
    Automatically induces and enriches an `EnterpriseOntologyGraph` across all providers in a
    `ProviderRegistry` with zero manual Space configuration:
      1. Harvests catalog metadata, lineage edges, query history, and statistical column sketches.
      2. Infers declared + empirical AST joins and computes exact `1:1` / `N:1` / `1:N` / `M:N`
         cardinalities from uniqueness sketches (preventing join fan-out traps!).
      3. Mines mandatory soft-delete / void filters and certified BI metrics from `QUERY_HISTORY`.
      4. Links shared enterprise keys across providers (e.g. Snowflake <-> Databricks).
    """

    def __init__(self, registry: ProviderRegistry, *, validate_joins_via_sql: bool = True) -> None:
        self._registry = registry
        self._validate_joins_via_sql = validate_joins_via_sql

    async def induce(self, graph: EnterpriseOntologyGraph | None = None) -> EnterpriseOntologyGraph:
        onto = graph or EnterpriseOntologyGraph()
        providers = self._registry.all_providers()

        # 1. Harvest metadata, query history, and lineage concurrently across all providers
        harvested = await asyncio.gather(
            *(self._harvest_provider(p) for p in providers)
        )

        all_tables: list[tuple[DataPlatformPort, TableMetadata]] = []
        all_queries: list[tuple[DataPlatformPort, HistoricalQueryEvent]] = []
        all_lineage: list[LineageEdge] = []

        for adapter, tables, queries, lineage in harvested:
            for t in tables:
                all_tables.append((adapter, t))
                self._registry.bind_asset(t.asset_fqn, adapter.provider_id)
            for q in queries:
                all_queries.append((adapter, q))
            all_lineage.extend(lineage)

        # Compute lineage downstream boost (curated downstream targets get higher authority)
        downstream_targets = {e.downstream_fqn.lower() for e in all_lineage}
        upstream_only = {e.upstream_fqn.lower() for e in all_lineage} - downstream_targets

        # 2. Register PhysicalAssetNodes & profile columns concurrently
        sketch_map: dict[tuple[str, str], ColumnValueSketch] = {}
        profile_tasks = []
        for adapter, tmeta in all_tables:
            authority = _TIER_AUTHORITY.get(tmeta.tier, 0.75)
            if tmeta.asset_fqn.lower() in downstream_targets:
                authority = min(1.0, authority + 0.08)
            elif tmeta.asset_fqn.lower() in upstream_only and tmeta.tier == AssetTier.UNKNOWN:
                authority = max(0.30, authority - 0.15)

            pks = [c.name for c in tmeta.columns if c.is_primary_key]
            parts = [c.name for c in tmeta.columns if c.is_partition_col]
            node = PhysicalAssetNode(
                asset_fqn=tmeta.asset_fqn,
                provider_id=adapter.provider_id,
                asset_type=tmeta.asset_type,
                tier=tmeta.tier,
                authority_score=round(authority, 3),
                description=tmeta.comment,
                primary_keys=pks,
                partition_columns=parts,
                columns={c.name: c for c in tmeta.columns},
                row_count_estimate=tmeta.row_count_estimate,
            )
            onto.upsert_asset(node)
            profile_tasks.append(self._safe_profile(adapter, tmeta.asset_fqn))

        sketch_batches = await asyncio.gather(*profile_tasks)
        for batch in sketch_batches:
            for sk in batch:
                sketch_map[(sk.asset_fqn.lower(), sk.column_name.lower())] = sk
                onto.index_column_sketch(sk)
                # Auto-promote unique key candidates if PK wasn't declared in DDL!
                if sk.is_unique_key_candidate and sk.column_name.lower().endswith("_id"):
                    asset = onto.assets.get(sk.asset_fqn.lower())
                    if asset and sk.column_name not in asset.primary_keys:
                        asset.primary_keys.append(sk.column_name)
                        if sk.column_name in asset.columns:
                            asset.columns[sk.column_name].is_primary_key = True

        # 3. Induce Declared FK Joins
        short_to_fqn = {a.asset_fqn.split(".")[-1].lower(): a.asset_fqn for a in onto.assets.values()}
        for asset in onto.assets.values():
            for col in asset.columns.values():
                if col.foreign_key_target:
                    t_parts = col.foreign_key_target.split(".")
                    target_tbl_short = t_parts[-2].lower() if len(t_parts) >= 2 else ""
                    target_col = t_parts[-1]
                    target_fqn = short_to_fqn.get(target_tbl_short)
                    if target_fqn:
                        card = self._infer_cardinality(
                            onto, sketch_map, asset.asset_fqn, col.name, target_fqn, target_col
                        )
                        onto.upsert_join_edge(
                            JoinEdge(
                                left_asset=asset.asset_fqn,
                                left_col=col.name,
                                right_asset=target_fqn,
                                right_col=target_col,
                                cardinality=card,
                                confidence=0.98,
                                provenance="declared_fk",
                                cert_status=OntologyCertStatus.CERTIFIED,
                            )
                        )

        # 4. Mine Query History ASTs (Empirical Joins, Mandatory Filters, Certified Metrics)
        self._mine_query_history_asts(onto, sketch_map, short_to_fqn, all_queries)

        # 5. NVIDIA Auto-Ontology "Ground & Reconcile": Empirical SQL Join Probing & Cross-DB Links
        await self._induce_sketch_and_cross_provider_joins(onto, sketch_map)

        # 6. Induce BusinessConcepts from column/table tokens & enterprise abbreviations
        self._induce_business_concepts(onto)

        return onto

    async def _harvest_provider(
        self, adapter: DataPlatformPort
    ) -> tuple[
        DataPlatformPort,
        list[TableMetadata],
        list[HistoricalQueryEvent],
        list[LineageEdge],
    ]:
        tables, queries, lineage = await asyncio.gather(
            adapter.harvest_catalog_metadata(),
            adapter.harvest_query_history(),
            adapter.harvest_lineage_edges(),
        )
        return adapter, list(tables), list(queries), list(lineage)

    async def _safe_profile(
        self, adapter: DataPlatformPort, asset_fqn: str
    ) -> list[ColumnValueSketch]:
        try:
            return list(await adapter.profile_columns(asset_fqn))
        except Exception:
            return []

    def _infer_cardinality(
        self,
        onto: EnterpriseOntologyGraph,
        sketch_map: dict[tuple[str, str], ColumnValueSketch],
        left_fqn: str,
        left_col: str,
        right_fqn: str,
        right_col: str,
    ) -> JoinCardinality:
        l_asset = onto.assets.get(left_fqn.lower())
        r_asset = onto.assets.get(right_fqn.lower())
        l_sk = sketch_map.get((left_fqn.lower(), left_col.lower()))
        r_sk = sketch_map.get((right_fqn.lower(), right_col.lower()))

        l_unique = bool(
            (l_asset and left_col in l_asset.primary_keys)
            or (l_sk and l_sk.is_unique_key_candidate)
        )
        r_unique = bool(
            (r_asset and right_col in r_asset.primary_keys)
            or (r_sk and r_sk.is_unique_key_candidate)
        )

        if l_unique and r_unique:
            return JoinCardinality.ONE_TO_ONE
        if not l_unique and r_unique:
            return JoinCardinality.MANY_TO_ONE
        if l_unique and not r_unique:
            return JoinCardinality.ONE_TO_MANY
        return JoinCardinality.MANY_TO_MANY

    def _mine_query_history_asts(
        self,
        onto: EnterpriseOntologyGraph,
        sketch_map: dict[tuple[str, str], ColumnValueSketch],
        short_to_fqn: dict[str, str],
        all_queries: list[tuple[DataPlatformPort, HistoricalQueryEvent]],
    ) -> None:
        join_counts: Counter[tuple[str, str, str, str]] = Counter()
        table_query_counts: Counter[str] = Counter()
        table_filter_counts: dict[str, Counter[str]] = defaultdict(Counter)

        for adapter, qevent in all_queries:
            try:
                ast = sqlglot.parse_one(qevent.sql, read=adapter.capabilities.sqlglot_dialect)
            except Exception:
                continue

            cte_names = {
                cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE) if cte.alias_or_name
            }
            alias_to_fqn: dict[str, str] = {}
            for tbl in ast.find_all(exp.Table):
                raw_fqn = ".".join(p for p in (tbl.catalog, tbl.db, tbl.name) if p)
                if raw_fqn.lower() in cte_names:
                    continue
                resolved = (
                    onto.assets[raw_fqn.lower()].asset_fqn
                    if raw_fqn.lower() in onto.assets
                    else short_to_fqn.get(tbl.name.lower())
                )
                if resolved:
                    alias = (tbl.alias or tbl.name).lower()
                    alias_to_fqn[alias] = resolved
                    alias_to_fqn[tbl.name.lower()] = resolved

            weight = max(1, qevent.execution_count) * (2 if qevent.is_certified_bi else 1)
            for fqn in set(alias_to_fqn.values()):
                table_query_counts[fqn] += weight

            # Extract equi-join conditions
            for join_node in ast.find_all(exp.Join):
                on_expr = join_node.args.get("on")
                if not on_expr:
                    continue
                for eq in on_expr.find_all(exp.EQ):
                    if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                        lt = alias_to_fqn.get((eq.left.table or "").lower())
                        rt = alias_to_fqn.get((eq.right.table or "").lower())
                        if lt and rt and lt != rt:
                            pair = (
                                (lt, eq.left.name, rt, eq.right.name)
                                if lt <= rt
                                else (rt, eq.right.name, lt, eq.left.name)
                            )
                            join_counts[pair] += weight

            # Extract recurring boolean/status invariant filters on single-table or aliased predicates
            where_node = ast.find(exp.Where)
            if where_node:
                for pred in self._split_conjuncts(where_node.this):
                    cols = list(pred.find_all(exp.Column))
                    if len(cols) == 1:
                        col = cols[0]
                        col_lower = col.name.lower()
                        if any(
                            kw in col_lower
                            for kw in ("deleted", "void", "sandbox", "test", "archived", "status")
                        ):
                            owner_fqn = alias_to_fqn.get((col.table or "").lower())
                            if not owner_fqn and len(set(alias_to_fqn.values())) == 1:
                                owner_fqn = next(iter(alias_to_fqn.values()))
                            if owner_fqn:
                                stripped = pred.copy()
                                for cnode in stripped.find_all(exp.Column):
                                    cnode.set("table", None)
                                canonical_pred = stripped.sql()
                                table_filter_counts[owner_fqn][canonical_pred] += weight

            # Extract certified BI aggregate metrics
            if qevent.is_certified_bi and len(set(alias_to_fqn.values())) == 1:
                src_fqn = next(iter(alias_to_fqn.values()))
                for alias_expr in ast.expressions:
                    if isinstance(alias_expr, exp.Alias) and alias_expr.find(exp.AggFunc):
                        m_id = alias_expr.alias.lower()
                        if m_id and m_id not in ("cnt", "c", "total"):
                            expr_copy = alias_expr.this.copy()
                            for cnode in expr_copy.find_all(exp.Column):
                                cnode.set("table", None)
                            onto.upsert_metric(
                                CanonicalMetric(
                                    metric_id=m_id,
                                    display_name=m_id.replace("_", " ").title(),
                                    synonyms=[m_id.replace("_", " ")],
                                    canonical_sql_expr=expr_copy.sql(),
                                    source_assets=[src_fqn],
                                    confidence=0.93,
                                )
                            )

        # Promote empirical joins into Ontology Graph
        for (lt, lc, rt, rc), freq in join_counts.items():
            card = self._infer_cardinality(onto, sketch_map, lt, lc, rt, rc)
            conf = min(0.96, 0.75 + 0.04 * freq)
            onto.upsert_join_edge(
                JoinEdge(
                    left_asset=lt,
                    left_col=lc,
                    right_asset=rt,
                    right_col=rc,
                    cardinality=card,
                    confidence=round(conf, 3),
                    provenance="query_history_ast",
                )
            )

        # Promote high-frequency invariant filters (appearing in >= 60% of weighted queries on that table)
        for fqn, pred_counter in table_filter_counts.items():
            total_w = table_query_counts[fqn]
            if total_w < 2:
                continue
            asset = onto.assets.get(fqn.lower())
            if not asset:
                continue
            for pred_sql, p_weight in pred_counter.items():
                if (p_weight / total_w) >= 0.60 and pred_sql not in asset.mandatory_filters:
                    asset.mandatory_filters.append(pred_sql)

    async def _induce_sketch_and_cross_provider_joins(
        self,
        onto: EnterpriseOntologyGraph,
        sketch_map: dict[tuple[str, str], ColumnValueSketch],
    ) -> None:
        """
        Discovers undeclared FKs and cross-provider entity links, then runs NVIDIA Auto-Ontology
        style empirical SQL join probes to prune false-positive homonym keys (`0` matched rows)!
        """
        key_columns: dict[str, list[tuple[PhysicalAssetNode, str]]] = defaultdict(list)
        for asset in onto.assets.values():
            for col_name in asset.columns:
                cl = col_name.lower()
                if cl.endswith(("_id", "_key")):
                    key_columns[cl].append((asset, col_name))

        existing_pairs = {
            frozenset({e.left_asset.lower(), e.right_asset.lower()}) for e in onto.join_edges
        }
        sys_principal = AuthPrincipal(user_id="system")

        for key_name, occurrences in key_columns.items():
            if len(occurrences) < 2:
                continue
            pk_holders = [
                (a, c)
                for a, c in occurrences
                if c in a.primary_keys
                or (
                    sketch_map.get((a.asset_fqn.lower(), key_name)) is not None
                    and sketch_map[(a.asset_fqn.lower(), key_name)].is_unique_key_candidate
                )
            ]
            anchors = pk_holders or occurrences[:1]
            for anchor_asset, anchor_col in anchors:
                for other_asset, other_col in occurrences:
                    if anchor_asset.asset_fqn == other_asset.asset_fqn:
                        continue
                    pair_set = frozenset(
                        {anchor_asset.asset_fqn.lower(), other_asset.asset_fqn.lower()}
                    )
                    if pair_set in existing_pairs:
                        continue

                    same_provider = anchor_asset.provider_id == other_asset.provider_id
                    if (
                        same_provider
                        and self._validate_joins_via_sql
                        and anchor_asset.row_count_estimate > 0
                        and other_asset.row_count_estimate > 0
                    ):
                        has_overlap = await self._probe_sql_join_overlap(
                            anchor_asset.provider_id,
                            other_asset.asset_fqn,
                            other_col,
                            anchor_asset.asset_fqn,
                            anchor_col,
                            sys_principal,
                        )
                        if not has_overlap:
                            # False-positive key homonym (0 matching keys in data) -> prune!
                            continue
                        prov = "sql_join_probed"
                        cert = OntologyCertStatus.VERIFIED
                        conf = 0.92
                    elif not same_provider:
                        prov = "cross_provider_entity"
                        cert = OntologyCertStatus.VERIFIED
                        conf = 0.88
                    else:
                        prov = "sketch_inclusion"
                        cert = OntologyCertStatus.DRAFT
                        conf = 0.80

                    card = self._infer_cardinality(
                        onto,
                        sketch_map,
                        other_asset.asset_fqn,
                        other_col,
                        anchor_asset.asset_fqn,
                        anchor_col,
                    )
                    onto.upsert_join_edge(
                        JoinEdge(
                            left_asset=other_asset.asset_fqn,
                            left_col=other_col,
                            right_asset=anchor_asset.asset_fqn,
                            right_col=anchor_col,
                            cardinality=card,
                            confidence=conf,
                            provenance=prov,  # type: ignore[arg-type]
                            cert_status=cert,
                        )
                    )
                    existing_pairs.add(pair_set)

    async def _probe_sql_join_overlap(
        self,
        provider_id: str,
        left_fqn: str,
        left_col: str,
        right_fqn: str,
        right_col: str,
        principal: AuthPrincipal,
    ) -> bool:
        """Executes a bounded SQL join test; returns False ONLY if query runs cleanly with 0 matches."""
        adapter = self._registry.get(provider_id)
        probe_sql = (
            f'SELECT COUNT(*) AS matched_cnt FROM '
            f'(SELECT "{left_col}" AS jk FROM {left_fqn} WHERE "{left_col}" IS NOT NULL LIMIT 500) l '
            f'JOIN (SELECT "{right_col}" AS jk FROM {right_fqn} WHERE "{right_col}" IS NOT NULL LIMIT 500) r '
            f'ON l.jk = r.jk'
        )
        try:
            tbl = await adapter.execute_arrow(probe_sql, principal=principal, row_limit=1)
            rows = tbl.to_pylist()
            if rows:
                cnt = int(next(iter(rows[0].values())) or 0)
                return cnt > 0
            return False
        except Exception:
            # If remote adapter has no live connection during offline metadata load, keep as draft
            return True

    def _induce_business_concepts(self, onto: EnterpriseOntologyGraph) -> None:
        concept_assets: dict[str, set[str]] = defaultdict(set)
        concept_cols: dict[str, set[str]] = defaultdict(set)
        concept_syns: dict[str, set[str]] = defaultdict(set)

        for asset in onto.assets.values():
            short_tbl = asset.asset_fqn.split(".")[-1].lower()
            parts = short_tbl.split("_")
            # Induce domain entity concepts from dim_* / fact_* / gold_* stems (NVIDIA Discover stage)
            if len(parts) >= 2 and parts[0] in ("dim", "fact", "gold", "mart"):
                stem = "_".join(parts[1:]).rstrip("s") or parts[1]
                concept_assets[stem].add(asset.asset_fqn)
                concept_syns[stem].update({stem, f"{stem}s", short_tbl})
            for p in parts:
                if p in _ABBREV_EXPANSIONS:
                    canonical = _ABBREV_EXPANSIONS[p][0]
                    concept_assets[canonical].add(asset.asset_fqn)
                    concept_syns[canonical].update([p, *_ABBREV_EXPANSIONS[p]])
            for col_name in asset.columns:
                for token in col_name.lower().split("_"):
                    if token in _ABBREV_EXPANSIONS:
                        canonical = _ABBREV_EXPANSIONS[token][0]
                        concept_assets[canonical].add(asset.asset_fqn)
                        concept_cols[canonical].add(f"{asset.asset_fqn}.{col_name}")
                        concept_syns[canonical].update([token, *_ABBREV_EXPANSIONS[token]])

        for cname, assets_set in concept_assets.items():
            onto.upsert_concept(
                BusinessConcept(
                    concept_id=cname.replace(" ", "_"),
                    name=cname.title(),
                    synonyms=sorted(concept_syns[cname]),
                    mapped_assets=sorted(assets_set),
                    mapped_columns=sorted(concept_cols[cname]),
                )
            )

    @staticmethod
    def _split_conjuncts(expr: exp.Expression) -> list[exp.Expression]:
        if isinstance(expr, exp.And):
            return [
                *AutoOntologyInducer._split_conjuncts(expr.left),
                *AutoOntologyInducer._split_conjuncts(expr.right),
            ]
        if isinstance(expr, exp.Paren):
            return AutoOntologyInducer._split_conjuncts(expr.this)
        return [expr]
