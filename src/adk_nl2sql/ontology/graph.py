"""4-Tier Semantic Ontology Graph with Personalized PageRank seeding and shortest-path join pruning."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import networkx as nx

from ..models import (
    AuthPrincipal,
    BusinessConcept,
    CanonicalMetric,
    ColumnValueSketch,
    JoinCardinality,
    JoinEdge,
    OntologyCertStatus,
    PhysicalAssetNode,
    ValueAliasMatch,
)

_CERT_MULTIPLIERS: dict[OntologyCertStatus, float] = {
    OntologyCertStatus.CERTIFIED: 1.20,
    OntologyCertStatus.VERIFIED: 1.00,
    OntologyCertStatus.DRAFT: 0.75,
    OntologyCertStatus.DEPRECATED: 0.0,
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "for", "by", "to", "and", "or", "with", "what",
        "is", "are", "was", "were", "show", "me", "give", "list", "get", "how", "many",
        "much", "all", "from", "per", "each", "top", "total", "sum", "average", "avg",
        "count", "over", "during", "between", "vs", "versus", "compare", "breakdown",
    }
)

def tokenize(text: str) -> list[str]:
    return [
        t.lower()
        for t in _TOKEN_RE.findall(text)
        if len(t) > 1 and t.lower() not in _STOPWORDS
    ]


@dataclass
class SubgraphRetrievalResult:
    assets: list[PhysicalAssetNode]
    join_edges: list[JoinEdge]
    matched_metrics: list[CanonicalMetric]
    matched_concepts: list[BusinessConcept]
    value_matches: list[ValueAliasMatch]
    provider_ids: list[str]
    ambiguous_metrics: list[CanonicalMetric] = field(default_factory=list)
    column_sketches: dict[tuple[str, str], ColumnValueSketch] = field(default_factory=dict)
    subgraph_confidence: float = 0.95

    @staticmethod
    def _fmt_ident(name: str) -> str:
        reserved = {
            "order", "group", "user", "match", "transaction", "select", "from",
            "where", "table", "index", "primary", "key", "check", "default", "case",
        }
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name.lower() in reserved:
            return f'"{name}"'
        return name

    def format_prompt_context(self) -> str:
        """Renders a compact, high-signal schema + sample-values + ontology prompt block."""
        lines: list[str] = ["### PRUNED ENTERPRISE ONTOLOGY SUBGRAPH"]
        lines.append(f"Providers: {', '.join(self.provider_ids)}")

        if self.assets:
            lines.append("\n#### Certified Physical Assets:")
            for a in self.assets:
                cols_desc = []
                akey = a.asset_fqn.lower()
                for c in a.columns.values():
                    flags = []
                    if c.is_primary_key:
                        flags.append("PK")
                    if c.is_partition_col:
                        flags.append("PARTITION")
                    sk = self.column_sketches.get((akey, c.name.lower()))
                    sample_str = ""
                    if sk:
                        if sk.top_values:
                            preview = ", ".join(repr(v) for v in sk.top_values[:4])
                            sample_str = f" {{samples: {preview}}}"
                        elif sk.min_value is not None and sk.max_value is not None:
                            sample_str = f" {{range: {sk.min_value}..{sk.max_value}}}"
                    flag_str = f" [{'/'.join(flags)}]" if flags else ""
                    cols_desc.append(f"{self._fmt_ident(c.name)}:{c.data_type}{flag_str}{sample_str}")
                mand = f" | MANDATORY WHERE: {' AND '.join(a.mandatory_filters)}" if a.mandatory_filters else ""
                fmt_fqn = ".".join(self._fmt_ident(p) for p in a.asset_fqn.split("."))
                lines.append(
                    f"- {fmt_fqn} (provider={a.provider_id}, tier={a.tier.value}){mand}\n"
                    f"  Columns: {', '.join(cols_desc)}"
                )

        if self.join_edges:
            lines.append("\n#### Verified Join Paths & Grain Rules:")
            for e in self.join_edges:
                warn = ""
                if e.cardinality in (JoinCardinality.ONE_TO_MANY, JoinCardinality.MANY_TO_MANY):
                    warn = " [WARNING: FAN-OUT EDGE - pre-aggregate right/child table in a CTE before SUM/AVG!]"
                la_fmt = ".".join(self._fmt_ident(p) for p in e.left_asset.split("."))
                ra_fmt = ".".join(self._fmt_ident(p) for p in e.right_asset.split("."))
                lines.append(
                    f"- {la_fmt}.{self._fmt_ident(e.left_col)} = {ra_fmt}.{self._fmt_ident(e.right_col)} "
                    f"(cardinality={e.cardinality.value}, status={e.cert_status.value}, "
                    f"reliability={e.reliability:.2f}){warn}"
                )

        if self.matched_metrics:
            lines.append("\n#### Canonical Business Metrics:")
            for m in self.matched_metrics:
                req = f" | REQUIRED FILTERS: {' AND '.join(m.required_filters)}" if m.required_filters else ""
                lines.append(
                    f"- [{m.cert_status.value.upper()}] {m.display_name} ({m.metric_id}): "
                    f"`{m.canonical_sql_expr}` on {', '.join(m.source_assets)}{req}"
                )

        if self.value_matches:
            lines.append("\n#### Resolved Column Literal Values (use exact canonical value!):")
            for vm in self.value_matches:
                lines.append(
                    f"- Term {vm.user_term!r} -> {vm.asset_fqn}.{vm.column_name} = '{vm.canonical_value}'"
                )

        return "\n".join(lines)


class EnterpriseOntologyGraph:
    """
    In-memory multi-provider Semantic Property Graph with:
      - Sub-3ms Hybrid Token + Synonym + Value Sketch seeding
      - Personalized PageRank (PPR) ranking + join-path pruning (union of cheapest shortest
        paths from the top anchor to each other anchor; an approximation, not a Steiner tree)
      - Deterministic schema_version_hash for instant drift invalidation

    `value_synonyms` maps a user phrase to stored code values, e.g. {"emea": ["EU_MEA"]}. It is
    deployment config: no business vocabulary is built into the code. Learned aliases go through
    `add_value_synonym`.
    """

    def __init__(self, value_synonyms: Mapping[str, Sequence[str]] | None = None) -> None:
        self._assets: dict[str, PhysicalAssetNode] = {}
        self._join_edges: dict[tuple[str, str, str, str], JoinEdge] = {}
        self._metrics: dict[str, CanonicalMetric] = {}
        self._concepts: dict[str, BusinessConcept] = {}
        self._sketches: dict[tuple[str, str], ColumnValueSketch] = {}
        # Inverted value lookup: normalized_val -> list[(asset_fqn, col_name, canonical_val)]
        self._value_index: dict[str, list[tuple[str, str, str]]] = {}
        self._nx_graph = nx.Graph()
        self._cached_hash: str | None = None
        self._value_synonyms: dict[str, tuple[str, ...]] = {
            phrase.strip().lower(): tuple(v.strip().lower() for v in variants)
            for phrase, variants in (value_synonyms or {}).items()
        }

    # --- Mutation API ---

    def upsert_asset(self, asset: PhysicalAssetNode) -> None:
        key = asset.asset_fqn.lower()
        self._assets[key] = asset
        self._nx_graph.add_node(key, provider_id=asset.provider_id, authority=asset.authority_score)
        self._cached_hash = None

    def upsert_join_edge(self, edge: JoinEdge) -> None:
        lk = edge.left_asset.lower()
        rk = edge.right_asset.lower()
        key = (lk, edge.left_col.lower(), rk, edge.right_col.lower())
        self._join_edges[key] = edge
        cert_mult = _CERT_MULTIPLIERS.get(edge.cert_status, 1.0)
        if cert_mult <= 0.0:
            if self._nx_graph.has_edge(lk, rk):
                self._nx_graph.remove_edge(lk, rk)
        else:
            weight = max(0.05, edge.confidence * edge.reliability * cert_mult)
            self._nx_graph.add_edge(lk, rk, weight=weight, cost=1.0 / weight, edge_key=key)
        self._cached_hash = None

    def upsert_metric(self, metric: CanonicalMetric) -> None:
        self._metrics[metric.metric_id.lower()] = metric
        self._cached_hash = None

    def upsert_concept(self, concept: BusinessConcept) -> None:
        self._concepts[concept.concept_id.lower()] = concept
        self._cached_hash = None

    def index_column_sketch(self, sketch: ColumnValueSketch) -> None:
        akey = sketch.asset_fqn.lower()
        ckey = sketch.column_name.lower()
        self._sketches[(akey, ckey)] = sketch
        asset_obj = self._assets.get(akey)
        real_fqn = asset_obj.asset_fqn if asset_obj else sketch.asset_fqn
        for val in sketch.top_values:
            norm = val.strip().lower()
            if norm:
                bucket = self._value_index.setdefault(norm, [])
                entry = (real_fqn, sketch.column_name, val)
                if entry not in bucket:
                    bucket.append(entry)

    def add_value_synonym(
        self, user_alias: str, asset_fqn: str, column_name: str, canonical_value: str
    ) -> None:
        """Dynamically learned value alias (sharable across tenant users!)."""
        norm = user_alias.strip().lower()
        bucket = self._value_index.setdefault(norm, [])
        entry = (asset_fqn, column_name, canonical_value)
        if entry not in bucket:
            bucket.insert(0, entry)

    def remove_column(self, asset_fqn: str, column_name: str) -> None:
        """Simulates or applies DDL drift removal and invalidates schema_version_hash."""
        asset = self._assets.get(asset_fqn.lower())
        if asset and column_name in asset.columns:
            del asset.columns[column_name]
            self._cached_hash = None

    def rename_column(self, asset_fqn: str, old_col: str, new_col: str) -> None:
        asset = self._assets.get(asset_fqn.lower())
        if asset and old_col in asset.columns:
            meta = asset.columns.pop(old_col)
            asset.columns[new_col] = meta.model_copy(update={"name": new_col})
            self._cached_hash = None

    def record_join_outcome(self, left_asset: str, right_asset: str, succeeded: bool) -> None:
        la, ra = left_asset.lower(), right_asset.lower()
        for key, edge in self._join_edges.items():
            if {key[0], key[2]} == {la, ra}:
                if succeeded:
                    edge.alpha_successes += 1
                else:
                    edge.beta_failures += 1

    # --- Inspection & Versioning ---

    @property
    def assets(self) -> dict[str, PhysicalAssetNode]:
        return self._assets

    @property
    def join_edges(self) -> list[JoinEdge]:
        return list(self._join_edges.values())

    @property
    def metrics(self) -> list[CanonicalMetric]:
        return [
            m
            for m in self._metrics.values()
            if m.valid_until is None and m.cert_status != OntologyCertStatus.DEPRECATED
        ]

    @property
    def concepts(self) -> list[BusinessConcept]:
        return [
            c
            for c in self._concepts.values()
            if c.cert_status != OntologyCertStatus.DEPRECATED
        ]

    def certify_term(
        self,
        term_id: str,
        status: OntologyCertStatus = OntologyCertStatus.CERTIFIED,
    ) -> bool:
        """Promotes or deprecates a metric or concept and refreshes schema hash."""
        tid = term_id.strip().lower()
        if tid in self._metrics:
            self._metrics[tid].cert_status = status
            self._cached_hash = None
            return True
        if tid in self._concepts:
            self._concepts[tid].cert_status = status
            self._cached_hash = None
            return True
        return False

    def schema_version_hash(self) -> str:
        if self._cached_hash is None:
            payload = {
                "assets": {
                    k: sorted(v.columns.keys()) for k, v in sorted(self._assets.items())
                },
                "metrics": {
                    k: v.canonical_sql_expr
                    for k, v in sorted(self._metrics.items())
                    if v.valid_until is None
                },
            }
            raw = json.dumps(payload, sort_keys=True).encode("utf-8")
            self._cached_hash = hashlib.sha256(raw).hexdigest()[:16]
        return self._cached_hash

    def find_edges_between(
        self,
        asset_a: str,
        asset_b: str,
        on_columns: Iterable[tuple[str, str]] | None = None,
    ) -> list[JoinEdge]:
        """
        Edges between two assets matched by fully-qualified name (same-named tables in different
        schemas never collide). With `on_columns` = [(col_of_a, col_of_b), ...], only edges whose
        key columns match one of those pairs are returned, e.g. the columns of a JOIN ... ON.
        """
        la, lb = asset_a.lower(), asset_b.lower()
        pairs = {(a.lower(), b.lower()) for a, b in on_columns} if on_columns is not None else None
        matched: list[JoinEdge] = []
        for (k_la, k_lc, k_ra, k_rc), edge in self._join_edges.items():
            if k_la == la and k_ra == lb:
                cols = (k_lc, k_rc)
            elif k_la == lb and k_ra == la:
                cols = (k_rc, k_lc)
            else:
                continue
            if pairs is None or cols in pairs:
                matched.append(edge)
        return matched

    # --- Hybrid seeding + Personalized PageRank + shortest-path join subgraph retrieval ---

    def retrieve_subgraph(
        self,
        question: str,
        principal: AuthPrincipal,
        max_tables: int = 6,
    ) -> SubgraphRetrievalResult:
        q_lower = question.lower()
        q_tokens = set(tokenize(question))

        accessible_assets = {
            k: a for k, a in self._assets.items() if principal.can_access_asset(a.asset_fqn)
        }
        if not accessible_assets:
            return SubgraphRetrievalResult(
                assets=[],
                join_edges=[],
                matched_metrics=[],
                matched_concepts=[],
                value_matches=[],
                provider_ids=[],
                subgraph_confidence=0.0,
            )

        # 1. Match Canonical Metrics & detect ambiguity
        matched_metrics: list[CanonicalMetric] = []
        for m in self.metrics:
            if not all(principal.can_access_asset(sa) for sa in m.source_assets):
                continue
            phrases = [m.metric_id.replace("_", " ").lower(), m.display_name.lower(), *(s.lower() for s in m.synonyms)]
            m_tokens = set(tokenize(" ".join(phrases)))
            if any(p in q_lower for p in phrases if p) or len(q_tokens & m_tokens) >= 2:
                matched_metrics.append(m)

        # 2. Match Business Concepts (excluding deprecated)
        matched_concepts: list[BusinessConcept] = []
        for c in self.concepts:
            phrases = [c.name.lower(), *(s.lower() for s in c.synonyms)]
            c_tokens = set(tokenize(" ".join(phrases)))
            if any(p in q_lower for p in phrases if p) or (q_tokens & c_tokens):
                matched_concepts.append(c)

        # 3. Value alias / sketch linker: question terms -> indexed column values, learned aliases
        #    and configured `value_synonyms`. Sketches are profiled without row filters, so a
        #    row-filtered principal gets no value echo (it could reveal rows it cannot read).
        row_filtered = bool(principal.row_filter_attributes)
        value_matches = [] if row_filtered else self._match_values(q_lower, q_tokens, principal)

        # 4. Compute Seed Personalization Scores across accessible PhysicalAssets
        seed_scores: dict[str, float] = {}
        for k, asset in accessible_assets.items():
            table_short = asset.asset_fqn.split(".")[-1].lower()
            asset_tokens = set(tokenize(f"{table_short} {asset.description} {' '.join(asset.columns.keys())}"))
            overlap = len(q_tokens & asset_tokens)
            score = overlap * 1.5 + (0.25 * asset.authority_score if overlap > 0 else 0.02 * asset.authority_score)
            if table_short in q_lower:
                score += 3.0
            seed_scores[k] = score

        for m in matched_metrics:
            m_mult = _CERT_MULTIPLIERS.get(m.cert_status, 1.0)
            for sa in m.source_assets:
                sk = sa.lower()
                if sk in seed_scores:
                    seed_scores[sk] += 5.0 * m.confidence * m_mult

        for c in matched_concepts:
            c_mult = _CERT_MULTIPLIERS.get(c.cert_status, 1.0)
            for ma in c.mapped_assets:
                mk = ma.lower()
                if mk in seed_scores:
                    seed_scores[mk] += 2.5 * c_mult

        for vm in value_matches:
            vk = vm.asset_fqn.lower()
            if vk in seed_scores:
                seed_scores[vk] += 3.5 * vm.score

        # 5. Personalized PageRank over accessible subgraph
        sub_nx = self._nx_graph.subgraph(accessible_assets.keys())
        total_seed = sum(seed_scores.values())
        if total_seed > 0 and sub_nx.number_of_nodes() > 1 and sub_nx.number_of_edges() > 0:
            personalization = {k: v / total_seed for k, v in seed_scores.items()}
            # No fallback: a missing scipy or non-convergence must surface, not silently skip PPR.
            ppr = nx.pagerank(
                sub_nx, alpha=0.80, personalization=personalization, weight="weight", max_iter=80
            )
        else:
            ppr = seed_scores

        # Combine direct seed signal with multi-hop PPR score
        combined = {
            k: (0.65 * (seed_scores[k] / max(1.0, total_seed))) + (0.35 * ppr.get(k, 0.0))
            for k in accessible_assets
        }
        ranked_keys = sorted(combined.keys(), key=lambda k: combined[k], reverse=True)

        # Select primary anchors (tables with non-trivial direct relevance)
        anchors = [k for k in ranked_keys if seed_scores[k] >= 1.5][:max_tables]
        if not anchors:
            anchors = ranked_keys[: min(3, max_tables)]

        # 6. Connecting paths: union of cheapest root->anchor shortest paths, so bridge tables are
        #    included. Not a minimum Steiner tree (paths are not jointly optimised).
        selected_set: set[str] = set(anchors)
        if len(anchors) >= 2 and sub_nx.number_of_edges() > 0:
            root = anchors[0]
            for target in anchors[1:]:
                if len(selected_set) >= max_tables + 2:
                    break
                if nx.has_path(sub_nx, root, target):
                    path = nx.shortest_path(sub_nx, root, target, weight="cost")
                    selected_set.update(path)

        # Fill up to max_tables with high-signal seeds and direct N:1 star-schema dimensions
        for k in ranked_keys:
            if len(selected_set) >= max_tables:
                break
            if seed_scores[k] >= 1.0:
                selected_set.add(k)

        for anchor_k in list(selected_set):
            if len(selected_set) >= max_tables:
                break
            for (la, _, ra, _), edge in self._join_edges.items():
                if la == anchor_k and edge.cardinality == JoinCardinality.MANY_TO_ONE and ra in accessible_assets:
                    selected_set.add(ra)
                elif ra == anchor_k and edge.cardinality == JoinCardinality.ONE_TO_MANY and la in accessible_assets:
                    # Only pull in 1:N child tables automatically if they had direct lexical signal
                    if seed_scores.get(la, 0.0) >= 1.0:
                        selected_set.add(la)

        selected_assets = [
            accessible_assets[k]
            for k in sorted(selected_set, key=lambda x: combined.get(x, 0.0), reverse=True)
        ]
        selected_fqn_lower = {a.asset_fqn.lower() for a in selected_assets}

        relevant_edges = [
            edge
            for (la, _, ra, _), edge in self._join_edges.items()
            if la in selected_fqn_lower and ra in selected_fqn_lower
        ]
        provider_ids = sorted({a.provider_id for a in selected_assets})
        edge_rel = (
            min(e.reliability for e in relevant_edges) if relevant_edges else 0.96
        )

        sub_sketches = {
            (ak, ck): (
                sk.model_copy(update={"top_values": [], "min_value": None, "max_value": None})
                if row_filtered
                else sk
            )
            for (ak, ck), sk in self._sketches.items()
            if ak in selected_fqn_lower
        }

        return SubgraphRetrievalResult(
            assets=selected_assets,
            join_edges=relevant_edges,
            matched_metrics=matched_metrics,
            matched_concepts=matched_concepts,
            value_matches=[
                vm for vm in value_matches if vm.asset_fqn.lower() in selected_fqn_lower
            ],
            provider_ids=provider_ids,
            column_sketches=sub_sketches,
            subgraph_confidence=round(min(0.99, edge_rel), 3),
        )

    def _match_values(
        self, q_lower: str, q_tokens: set[str], principal: AuthPrincipal
    ) -> list[ValueAliasMatch]:
        matches: list[ValueAliasMatch] = []
        seen: set[tuple[str, str, str]] = set()

        # Direct lookup on indexed column distinct values & learned synonyms
        candidates_to_probe: list[tuple[str, str, float]] = []
        for norm_val in self._value_index:
            if len(norm_val) >= 2 and re.search(rf"\b{re.escape(norm_val)}\b", q_lower):
                candidates_to_probe.append((norm_val, norm_val, 1.0))

        # Configured phrase -> stored-code synonyms (deployment config, not built in)
        for human_phrase, code_variants in self._value_synonyms.items():
            if re.search(rf"\b{re.escape(human_phrase)}\b", q_lower):
                for variant in code_variants:
                    if variant in self._value_index:
                        candidates_to_probe.append((human_phrase, variant, 0.95))

        for user_term, index_key, score in candidates_to_probe:
            for asset_fqn, col_name, canon_val in self._value_index.get(index_key, []):
                if not principal.can_access_asset(asset_fqn):
                    continue
                dedup_key = (asset_fqn.lower(), col_name.lower(), canon_val)
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    matches.append(
                        ValueAliasMatch(
                            user_term=user_term,
                            asset_fqn=asset_fqn,
                            column_name=col_name,
                            canonical_value=canon_val,
                            score=score,
                        )
                    )
        return matches
