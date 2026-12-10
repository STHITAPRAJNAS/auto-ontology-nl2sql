"""NVIDIA Auto-Ontology Style Inducer: mines Catalog DDL, Query History ASTs, Lineage & Column Sketches."""

from __future__ import annotations

import asyncio
import re
from collections import Counter, defaultdict

import sqlglot
import sqlglot.expressions as exp

from ..adapters.base import DataPlatformPort, ProviderRegistry
from ..identifiers import NameIndex, asset_key, quote, short_name, split_name
from ..models import (
    SYSTEM_PRINCIPAL,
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
from .ast_linter import canonical_sql, physical_tables
from .graph import EnterpriseOntologyGraph


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


_TIER_AUTHORITY: dict[AssetTier, float] = {
    AssetTier.METRIC_VIEW: 1.0,
    AssetTier.GOLD: 0.90,
    AssetTier.SILVER: 0.65,
    AssetTier.BRONZE: 0.35,
    AssetTier.UNKNOWN: 0.70,
}


_INVARIANT_WORDS = frozenset({"deleted", "void", "voided", "sandbox", "test", "archived", "status"})


def _name_tokens(name: str) -> set[str]:
    """Whole name tokens, split on case changes and any non-alphanumeric: `IsDeleted`,
    `deletedAt`, `Order Status` and `is_test` match; `latest_reviewer`, `fastestLapTime` do not."""
    return set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()))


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

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        validate_joins_via_sql: bool = True,
        abbreviation_expansions: dict[str, list[str]] | None = None,
    ) -> None:
        """`abbreviation_expansions` (e.g. {"cust": ["customer", "client"]}) is deployment config;
        the first expansion names the concept. No business vocabulary is built in."""
        self._registry = registry
        self._validate_joins_via_sql = validate_joins_via_sql
        self._abbrev = {k.lower(): v for k, v in (abbreviation_expansions or {}).items() if v}

    async def induce(self, graph: EnterpriseOntologyGraph | None = None) -> EnterpriseOntologyGraph:
        onto = graph or EnterpriseOntologyGraph()
        onto.provider_dialect = self._registry.dialect_of
        onto.provider_defaults = self._registry.defaults_of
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
        downstream_targets = {asset_key(e.downstream_fqn) for e in all_lineage}
        upstream_only = {asset_key(e.upstream_fqn) for e in all_lineage} - downstream_targets

        # 2. Register PhysicalAssetNodes & profile columns concurrently
        sketch_map: dict[tuple[str, str], ColumnValueSketch] = {}
        profile_tasks = []
        for adapter, tmeta in all_tables:
            authority = _TIER_AUTHORITY.get(tmeta.tier, 0.75)
            if asset_key(tmeta.asset_fqn) in downstream_targets:
                authority = min(1.0, authority + 0.08)
            elif asset_key(tmeta.asset_fqn) in upstream_only and tmeta.tier == AssetTier.UNKNOWN:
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
                sketch_map[(asset_key(sk.asset_fqn), sk.column_name.lower())] = sk
                onto.index_column_sketch(sk)
                # Promote a data-unique `*_id` column to PK only when no PK was declared, so a
                # declared PK is never widened into a fake composite key.
                if sk.is_unique_key_candidate and sk.column_name.lower().endswith("_id"):
                    asset = onto.assets.get(asset_key(sk.asset_fqn))
                    if asset and not asset.primary_keys:
                        asset.primary_keys.append(sk.column_name)
                        if sk.column_name in asset.columns:
                            asset.columns[sk.column_name].is_primary_key = True

        # 3. Induce Declared FK Joins
        # Short-name fallback only for unambiguous names (same table name in 2 schemas -> no entry)
        short_counts = Counter(asset_key(short_name(a.asset_fqn)) for a in onto.assets.values())
        short_to_fqn = {
            asset_key(short_name(a.asset_fqn)): a.asset_fqn
            for a in onto.assets.values()
            if short_counts[asset_key(short_name(a.asset_fqn))] == 1
        }
        for asset in onto.assets.values():
            for col in asset.columns.values():
                if col.foreign_key_target:
                    try:  # `engine_fqn` of the table, then the column
                        *t_parts, (target_col, _) = split_name(col.foreign_key_target)
                    except ValueError:
                        continue
                    target_tbl = asset_key(".".join(quote(t) if q else t for t, q in t_parts))
                    # Exact FQN first; short-name fallback only when the target isn't an asset key.
                    target_fqn = (
                        onto.assets[target_tbl].asset_fqn
                        if target_tbl in onto.assets
                        else short_to_fqn.get(asset_key(short_name(target_tbl)))
                    )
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
        self._mine_query_history_asts(onto, sketch_map, all_queries)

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

    @staticmethod
    def _is_unique(
        asset: PhysicalAssetNode | None, col: str, sketch: ColumnValueSketch | None
    ) -> bool:
        """Only a single-column PK (or a data-unique column) implies uniqueness.
        A member of a composite PK, e.g. order_items(order_id, product_id), is not unique."""
        single_pk = bool(
            asset and len(asset.primary_keys) == 1 and asset.primary_keys[0].lower() == col.lower()
        )
        return single_pk or bool(sketch and sketch.is_unique_key_candidate)

    def _infer_cardinality(
        self,
        onto: EnterpriseOntologyGraph,
        sketch_map: dict[tuple[str, str], ColumnValueSketch],
        left_fqn: str,
        left_col: str,
        right_fqn: str,
        right_col: str,
    ) -> JoinCardinality:
        l_asset = onto.assets.get(asset_key(left_fqn))
        r_asset = onto.assets.get(asset_key(right_fqn))
        l_sk = sketch_map.get((asset_key(left_fqn), left_col.lower()))
        r_sk = sketch_map.get((asset_key(right_fqn), right_col.lower()))

        l_unique = self._is_unique(l_asset, left_col, l_sk)
        r_unique = self._is_unique(r_asset, right_col, r_sk)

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
        all_queries: list[tuple[DataPlatformPort, HistoricalQueryEvent]],
    ) -> None:
        join_counts: Counter[tuple[str, str, str, str]] = Counter()
        table_query_counts: Counter[str] = Counter()
        table_filter_counts: dict[str, Counter[tuple[str, str | None]]] = defaultdict(Counter)

        index = NameIndex(self._registry.defaults_of)  # each asset under its own provider's name rules
        for a in onto.assets.values():
            try:
                index.add(a.asset_fqn, a.asset_fqn, self._registry.dialect_of(a.provider_id), a.provider_id)
            except KeyError:
                index.add(a.asset_fqn, a.asset_fqn, None)
        for adapter, qevent in all_queries:
            dialect = adapter.capabilities.sqlglot_dialect  # mined SQL is stored tagged with it
            try:
                ast = sqlglot.parse_one(qevent.sql, read=dialect)
                tables = physical_tables(ast, dialect)
            except Exception:
                continue

            alias_to_fqn: dict[str, str] = {}
            for _, tbl in tables:
                resolved = index.lookup(tbl, dialect)[1]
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
                    # A subquery would carry SQL over another (maybe ungranted) table.
                    if len(cols) == 1 and not pred.find(exp.Query, exp.Table):
                        col = cols[0]
                        if _INVARIANT_WORDS & _name_tokens(col.name):
                            owner_fqn = alias_to_fqn.get((col.table or "").lower())
                            if not owner_fqn and len(set(alias_to_fqn.values())) == 1:
                                owner_fqn = next(iter(alias_to_fqn.values()))
                            if owner_fqn:
                                stripped = pred.copy()
                                for cnode in stripped.find_all(exp.Column):
                                    cnode.set("table", None)
                                try:
                                    canonical_pred = canonical_sql(stripped, dialect)
                                except Exception:  # no faithful same-dialect form: not mined
                                    continue
                                table_filter_counts[owner_fqn][(canonical_pred, dialect)] += weight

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
                            try:
                                expr_sql = canonical_sql(expr_copy, dialect)
                            except Exception:  # no faithful same-dialect form: not mined
                                continue
                            onto.upsert_metric(
                                CanonicalMetric(
                                    metric_id=m_id,
                                    display_name=m_id.replace("_", " ").title(),
                                    synonyms=[m_id.replace("_", " ")],
                                    canonical_sql_expr=expr_sql,
                                    sql_dialect=dialect,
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
            asset = onto.assets.get(asset_key(fqn))
            if not asset:
                continue
            for (pred_sql, dialect), p_weight in pred_counter.items():
                # shortcut: one dialect tag per asset; a filter in another dialect (an OSI-imported
                # asset, or history from a second provider) is not added. Tag per filter if needed.
                if asset.mandatory_filters and asset.mandatory_filters_dialect != dialect:
                    continue
                if (p_weight / total_w) >= 0.60 and pred_sql not in asset.mandatory_filters:
                    asset.mandatory_filters.append(pred_sql)
                    asset.mandatory_filters_dialect = dialect

    async def _induce_sketch_and_cross_provider_joins(
        self,
        onto: EnterpriseOntologyGraph,
        sketch_map: dict[tuple[str, str], ColumnValueSketch],
    ) -> None:
        """
        Discovers undeclared FKs and cross-provider entity links, then runs NVIDIA Auto-Ontology
        style empirical SQL join probes to prune false-positive homonym keys (`0` matched rows)!
        """
        non_key_id_words = {
            "paid", "void", "valid", "solid", "fluid", "grid", "guid", "uuid",
            "hybrid", "rapid", "vivid", "acid", "arid", "candid", "humid", "liquid",
            "lucid", "rigid", "stupid", "timid", "bid", "lid", "kid", "mid", "rid",
        }
        key_columns: dict[str, list[tuple[PhysicalAssetNode, str]]] = defaultdict(list)
        for asset in onto.assets.values():
            for col_name in asset.columns:
                cl = col_name.lower()
                is_key_like = (
                    cl.endswith(("_id", "_key", "_code"))
                    or (
                        len(col_name) >= 4
                        and (
                            col_name.endswith(("ID", "Id", "Key", "Code"))
                            or (cl.endswith("id") and cl not in non_key_id_words)
                        )
                    )
                )
                if is_key_like:
                    key_columns[cl].append((asset, col_name))

        existing_pairs = {
            frozenset({asset_key(e.left_asset), asset_key(e.right_asset)}) for e in onto.join_edges
        }
        sys_principal = SYSTEM_PRINCIPAL

        for key_name, occurrences in key_columns.items():
            if len(occurrences) < 2:
                continue
            pk_holders = [
                (a, c)
                for a, c in occurrences
                if self._is_unique(a, c, sketch_map.get((asset_key(a.asset_fqn), key_name)))
            ]
            anchors = pk_holders or occurrences[:1]
            for anchor_asset, anchor_col in anchors:
                for other_asset, other_col in occurrences:
                    if anchor_asset.asset_fqn == other_asset.asset_fqn:
                        continue
                    pair_set = frozenset(
                        {asset_key(anchor_asset.asset_fqn), asset_key(other_asset.asset_fqn)}
                    )
                    if pair_set in existing_pairs:
                        continue

                    same_provider = anchor_asset.provider_id == other_asset.provider_id
                    has_overlap: bool | None = None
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
                        if has_overlap is False:
                            # False-positive key homonym (0 matching keys in data) -> prune!
                            continue
                    if same_provider and has_overlap:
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
    ) -> bool | None:
        """
        Probes whether sampled child (`left`) key values exist in the FULL parent (`right`) key set.
        Returns False only if the probe ran cleanly with 0 matches; None if it could not run.
        """
        adapter = self._registry.get(provider_id)
        q_left = ".".join(_quote_ident(t) for t, _ in split_name(left_fqn))
        q_right = ".".join(_quote_ident(t) for t, _ in split_name(right_fqn))
        lc, rc = _quote_ident(left_col), _quote_ident(right_col)
        # Sampling only the child side is safe: every sampled value is checked against all parents.
        probe_sql = (
            f"SELECT COUNT(*) AS matched_cnt FROM "
            f"(SELECT DISTINCT {lc} AS jk FROM {q_left} WHERE {lc} IS NOT NULL LIMIT 500) c "
            f"WHERE EXISTS (SELECT 1 FROM {q_right} p WHERE p.{rc} = c.jk)"
        )
        try:
            native = adapter.engine_sql(probe_sql, source_dialect="postgres")
            tbl = await adapter.execute_arrow(native, principal=principal, row_limit=1)
            rows = tbl.to_pylist()
            if rows:
                cnt = int(next(iter(rows[0].values())) or 0)
                return cnt > 0
            return False
        except Exception:
            # No live connection / type mismatch: unknown, so the caller keeps the edge as DRAFT.
            return None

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
                if p in self._abbrev:
                    canonical = self._abbrev[p][0]
                    concept_assets[canonical].add(asset.asset_fqn)
                    concept_syns[canonical].update([p, *self._abbrev[p]])
            for col_name in asset.columns:
                for token in col_name.lower().split("_"):
                    if token in self._abbrev:
                        canonical = self._abbrev[token][0]
                        concept_assets[canonical].add(asset.asset_fqn)
                        concept_cols[canonical].add(f"{asset.asset_fqn}.{col_name}")
                        concept_syns[canonical].update([token, *self._abbrev[token]])

        for cname, assets_set in concept_assets.items():
            prior = onto.get_concept(cname.replace(" ", "_"))
            if prior is not None and prior.cert_status != OntologyCertStatus.DRAFT:
                continue  # a steward reviewed this term; re-induction must not overwrite it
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
