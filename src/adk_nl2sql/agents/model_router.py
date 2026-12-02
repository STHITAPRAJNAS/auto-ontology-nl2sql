"""Adaptive Model Router & Ontology-Driven Reactive BaseLlm for Google ADK 2.15+."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncGenerator, Callable

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def _usage() -> types.GenerateContentResponseUsageMetadata:
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=120,
        candidates_token_count=32,
        total_token_count=152,
    )


def make_function_call_response(tool_name: str, **kwargs: object) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=tool_name, args=dict(kwargs)))],
        ),
        usage_metadata=_usage(),
    )


def make_text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        usage_metadata=_usage(),
    )


class OntologyAwareDeterministicLlm(BaseLlm):
    """
    Native Google ADK 2.15 `BaseLlm` implementation for deterministic, offline-capable NL2SQL
    synthesis and reproducible ADK pipeline benchmarking without requiring external API keys.

    Reads the exact `system_instruction` (pruned Ontology Subgraph, Dialect Idioms, Shared
    Learnings, Portable Playbooks, and Critic Repair Feedback) plus tool call history that ADK
    passes in `LlmRequest`, so every callback, guardrail, and memory promotion is exercised
    through the real ADK `Runner`!
    """

    model: str = "ontology-deterministic-adk"
    custom_policy: Callable[[LlmRequest, str, list[dict]], LlmResponse] | None = None

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_inst = self._extract_system_instruction(llm_request)
        user_question = self._extract_latest_user_text(llm_request)
        tool_results = self._extract_tool_results(llm_request)

        if self.custom_policy is not None:
            yield self.custom_policy(llm_request, sys_inst, tool_results)
            return

        # Summarize once the latest tool call in this step returned OK/ABSTAINED and no urgent repair is pending
        last_is_terminal_tool = (
            bool(tool_results)
            and tool_results[-1].get("status") in ("OK", "ABSTAINED")
            and "### URGENT REPAIR REQUIRED:" not in sys_inst
        )
        if last_is_terminal_tool:
            last_res = tool_results[-1]
            if last_res.get("status") == "ABSTAINED":
                yield make_text_response(f"Abstained: {last_res.get('reason', 'Out of domain.')}")
                return
            rows = last_res.get("rows", [])
            sql_used = last_res.get("sql", "")
            yield make_text_response(
                f"Verified {len(rows)} row(s) via `{sql_used}`."
            )
            return

        # Bound inner tool error retries to prevent runaway LLM call loops
        if len(tool_results) >= 4 and all(r.get("status") != "OK" for r in tool_results[-3:]):
            yield make_text_response("Halting SQL retries after repeated guardrail rejections.")
            return

        # Semantic out-of-domain check: if zero domain token overlap with ontology & no repair/evidence
        if not tool_results and "### DOMAIN EVIDENCE" not in sys_inst:
            from ..ontology.graph import tokenize

            q_toks = [t for t in tokenize(user_question) if not t.isdigit()]
            onto_section = sys_inst.split("### PRUNED ENTERPRISE ONTOLOGY SUBGRAPH")[-1]
            onto_toks = set(tokenize(onto_section))
            if q_toks and not (set(q_toks) & onto_toks):
                yield make_function_call_response(
                    "abstain_unanswerable",
                    missing_concepts=q_toks[:4],
                    reason=f"Requested concepts {q_toks[:4]} are not present in the ontology.",
                )
                return

        sql = self._synthesize_sql_from_context(user_question, sys_inst, tool_results)
        yield make_function_call_response("execute_verified_sql", sql=sql)

    @staticmethod
    def _extract_system_instruction(llm_request: LlmRequest) -> str:
        if not llm_request.config or not llm_request.config.system_instruction:
            return ""
        si = llm_request.config.system_instruction
        if isinstance(si, str):
            return si
        if isinstance(si, types.Content) and si.parts:
            return "\n".join(p.text for p in si.parts if p.text)
        return str(si)

    @staticmethod
    def _extract_latest_user_text(llm_request: LlmRequest) -> str:
        for content in reversed(llm_request.contents or []):
            if content.role == "user" and content.parts:
                texts = [p.text for p in content.parts if p.text]
                if texts:
                    return "\n".join(texts)
        return ""

    @staticmethod
    def _extract_tool_results(llm_request: LlmRequest) -> list[dict]:
        out: list[dict] = []
        for content in llm_request.contents or []:
            for part in content.parts or []:
                if part.function_response and part.function_response.response:
                    resp = part.function_response.response
                    if isinstance(resp, dict):
                        out.append(resp)
                    else:
                        try:
                            out.append(json.loads(str(resp)))
                        except Exception:
                            out.append({"raw": str(resp)})
        return out

    def _synthesize_sql_from_context(
        self, question: str, sys_inst: str, tool_results: list[dict]
    ) -> str:
        """
        Synthesizes dialect-aware SQL grounded in the injected Ontology Subgraph, Shared Learnings,
        and any Guardrail / Semantic Critic feedback from earlier attempts.
        """
        q_lower = question.lower()
        repair_context = "\n".join(json.dumps(r) for r in tool_results) + "\n" + sys_inst

        # Parse assets & mandatory filters from the injected Ontology Subgraph block
        assets = self._parse_assets_from_prompt(sys_inst)
        resolved_vals = self._parse_resolved_values(sys_inst)
        canonical_metrics = self._parse_metrics(sys_inst)

        # Check if Critic or Shared Memory instructed a specific value replacement (e.g. 'EU_MEA')
        learned_val_match = re.search(
            r"always filter `([a-zA-Z0-9_]+)\s*=\s*'([^']+)'`",
            repair_context,
        )
        critic_val_hint = re.search(
            r"RETRY_VALUE_HINT:\s*([a-zA-Z0-9_.]+)\s*=\s*'([^']+)'",
            repair_context,
        )

        # Check if Shared Learning / Portable Playbook OR Guardrail instructed CTE pre-aggregation!
        needs_cte_preagg = (
            "JOIN_FANOUT_TRAP" in repair_context
            or "Avoid 1:N fan-out trap" in sys_inst
            or "cte_preagg_fanout_safe" in sys_inst
        )

        # Check for year filter in question
        year_match = re.search(r"\b(20[1-3]\d)\b", question)
        year_val = year_match.group(1) if year_match else None

        # Identify primary fact, dimension, and child fan-out tables if present
        fact_tbl = next((a for a in assets if "fact_" in a["fqn"].lower() or "inv" in a["fqn"].lower() or "order" in a["fqn"].lower()), assets[0] if assets else {"fqn": "dual", "cols": [], "mandatory": []})
        dim_cust = next((a for a in assets if "cust" in a["fqn"].lower() or "acct" in a["fqn"].lower() or "account" in a["fqn"].lower()), None)
        promo_or_child = next((a for a in assets if ("promo" in a["fqn"].lower() or "discount" in a["fqn"].lower() or "line" in a["fqn"].lower()) and a["fqn"] != fact_tbl["fqn"]), None)
        usage_tbl = next((a for a in assets if ("usage" in a["fqn"].lower() or "telemetry" in a["fqn"].lower() or "consumption" in a["fqn"].lower()) and a["fqn"] != fact_tbl["fqn"]), None)

        # Collect mandatory filters ONLY if already discovered in Ontology OR taught via Shared Learning / Guardrail!
        where_clauses: list[str] = []
        for mand in fact_tbl["mandatory"]:
            where_clauses.append(f"f.{mand}")

        if "sandbox" in sys_inst.lower() and "is_sandbox" in " ".join(fact_tbl["cols"] + (dim_cust["cols"] if dim_cust else [])):
            if dim_cust and "is_sandbox" in dim_cust["cols"]:
                where_clauses.append("c.is_sandbox = FALSE")
            elif "is_sandbox" in fact_tbl["cols"]:
                where_clauses.append("f.is_sandbox = FALSE")

        # Value filter resolution
        if critic_val_hint:
            col_ref, good_lit = critic_val_hint.group(1).split(".")[-1], critic_val_hint.group(2)
            alias_prefix = "c." if (dim_cust and col_ref in dim_cust["cols"]) else "f."
            where_clauses.append(f"{alias_prefix}{col_ref} = '{good_lit}'")
        elif learned_val_match:
            col_ref, good_lit = learned_val_match.group(1), learned_val_match.group(2)
            alias_prefix = "c." if (dim_cust and col_ref in dim_cust["cols"]) else "f."
            where_clauses.append(f"{alias_prefix}{col_ref} = '{good_lit}'")
        elif resolved_vals:
            col_ref, good_lit = resolved_vals[0]
            alias_prefix = "c." if (dim_cust and col_ref in dim_cust["cols"]) else "f."
            where_clauses.append(f"{alias_prefix}{col_ref} = '{good_lit}'")
        else:
            # Unresolved literal mentioned in quotes or uppercase code (e.g. 'APJ_WEST' / 'DACH')
            raw_code = re.search(r"\b(DACH|LATAM_SOUTH|BENELUX|NORDICS)\b", question)
            if raw_code:
                region_col = "region_code" if (dim_cust and "region_code" in dim_cust["cols"]) else "region"
                alias_prefix = "c." if dim_cust else "f."
                where_clauses.append(f"{alias_prefix}{region_col} = '{raw_code.group(1)}'")

        # Date / Year filter
        date_col = next((c for c in fact_tbl["cols"] if "date" in c.lower() or c.lower().endswith("_dt")), None)
        if year_val and date_col:
            where_clauses.append(
                f"f.{date_col} >= '{year_val}-01-01' AND f.{date_col} <= '{year_val}-12-31'"
            )

        # Case A: Cross-provider / Multi-fact Federated Query (e.g. Invoices/Revenue + Product Usage/DBUs)
        if usage_tbl and any(w in q_lower for w in ("usage", "dbu", "consumption", "telemetry", "compute")):
            join_key = next(
                (c for c in fact_tbl["cols"] if c in usage_tbl["cols"] and c.endswith("_id")),
                "enterprise_id",
            )
            fact_val_col = next(
                (c for c in fact_tbl["cols"] if any(k in c.lower() for k in ("net_amount", "invoice_amount", "arr", "amount", "revenue"))),
                fact_tbl["cols"][-1],
            )
            usage_val_col = next(
                (c for c in usage_tbl["cols"] if any(k in c.lower() for k in ("dbu", "credits", "compute_units", "usage_units"))),
                usage_tbl["cols"][-1],
            )
            fact_mand = f"WHERE {' AND '.join(fact_tbl['mandatory'])}" if fact_tbl["mandatory"] else ""
            return (
                f"WITH fin_agg AS ("
                f"SELECT {join_key}, SUM({fact_val_col}) AS total_invoiced "
                f"FROM {fact_tbl['fqn']} {fact_mand} GROUP BY {join_key}"
                f"), usage_agg AS ("
                f"SELECT {join_key}, SUM({usage_val_col}) AS total_usage_units "
                f"FROM {usage_tbl['fqn']} GROUP BY {join_key}"
                f") "
                f"SELECT fin_agg.{join_key}, fin_agg.total_invoiced, usage_agg.total_usage_units "
                f"FROM fin_agg JOIN usage_agg ON fin_agg.{join_key} = usage_agg.{join_key} "
                f"ORDER BY fin_agg.total_invoiced DESC"
            )

        # Determine primary metric expression
        metric_expr = None
        if canonical_metrics:
            raw_m = canonical_metrics[0]
            # Qualify column refs inside metric expression with `f.`
            metric_expr = self._qualify_columns(raw_m, fact_tbl["cols"], "f")
        if not metric_expr:
            amt_col = next(
                (c for c in fact_tbl["cols"] if any(k in c.lower() for k in ("net_amount", "revenue", "amount", "arr", "mrr"))),
                fact_tbl["cols"][-1] if fact_tbl["cols"] else "1",
            )
            metric_expr = f"SUM(f.{amt_col})"

        # Determine grouping dimension if requested ("by region", "by segment", "by tier", "per customer")
        group_col_sql: str | None = None
        group_alias: str | None = None
        if "by region" in q_lower or "per region" in q_lower:
            rcol = "region_code" if (dim_cust and "region_code" in dim_cust["cols"]) else "region"
            group_col_sql = f"c.{rcol}" if dim_cust else f"f.{rcol}"
            group_alias = rcol
        elif "by segment" in q_lower or "by tier" in q_lower:
            scol = next((c for c in (dim_cust["cols"] if dim_cust else fact_tbl["cols"]) if "segment" in c or "tier" in c), "segment")
            group_col_sql = f"c.{scol}" if (dim_cust and scol in dim_cust["cols"]) else f"f.{scol}"
            group_alias = scol

        # Case B: Query touches BOTH Fact Orders AND 1:N Promotions/Discounts!
        if promo_or_child and any(w in q_lower for w in ("promo", "promotion", "discount", "campaign")):
            join_key = next(
                (c for c in fact_tbl["cols"] if c in promo_or_child["cols"] and c.endswith("_id")),
                "order_id",
            )
            disc_col = next(
                (c for c in promo_or_child["cols"] if any(k in c.lower() for k in ("discount", "promo_amt", "amount"))),
                promo_or_child["cols"][-1],
            )
            joins_sql = ""
            if dim_cust:
                cust_key = next((c for c in fact_tbl["cols"] if c in dim_cust["cols"] and c.endswith("_id")), "customer_id")
                joins_sql = f" JOIN {dim_cust['fqn']} c ON f.{cust_key} = c.{cust_key}"

            where_str = f" WHERE {' AND '.join(dict.fromkeys(where_clauses))}" if where_clauses else ""
            grp_select = f"{group_col_sql} AS {group_alias}, " if group_col_sql else ""
            grp_by = f" GROUP BY {group_col_sql} ORDER BY net_revenue DESC" if group_col_sql else ""

            if needs_cte_preagg:
                # Fan-out-safe CTE pre-aggregation!
                return (
                    f"WITH promo_agg AS ("
                    f"SELECT {join_key}, SUM({disc_col}) AS total_discount "
                    f"FROM {promo_or_child['fqn']} GROUP BY {join_key}"
                    f") "
                    f"SELECT {grp_select}{metric_expr} AS net_revenue, "
                    f"COALESCE(SUM(p.total_discount), 0) AS total_discount "
                    f"FROM {fact_tbl['fqn']} f"
                    f"{joins_sql}"
                    f" LEFT JOIN promo_agg p ON f.{join_key} = p.{join_key}"
                    f"{where_str}{grp_by}"
                )
            else:
                # Naive direct 1:N join (will be caught deterministically by before_tool_callback!)
                return (
                    f"SELECT {grp_select}{metric_expr} AS net_revenue, "
                    f"SUM(p.{disc_col}) AS total_discount "
                    f"FROM {fact_tbl['fqn']} f"
                    f"{joins_sql}"
                    f" JOIN {promo_or_child['fqn']} p ON f.{join_key} = p.{join_key}"
                    f"{where_str}{grp_by}"
                )

        # Case C: Top-N Ranking Query (uses QUALIFY on Databricks/Snowflake/DuckDB, transpiled on Postgres!)
        if "top " in q_lower and dim_cust:
            cust_key = next((c for c in fact_tbl["cols"] if c in dim_cust["cols"] and c.endswith("_id")), "customer_id")
            name_col = next((c for c in dim_cust["cols"] if "name" in c.lower()), cust_key)
            rcol = next((c for c in dim_cust["cols"] if "region" in c.lower()), name_col)
            top_k_m = re.search(r"\btop\s+(\d+)\b", q_lower)
            k_val = int(top_k_m.group(1)) if top_k_m else 3
            where_str = f" WHERE {' AND '.join(dict.fromkeys(where_clauses))}" if where_clauses else ""
            if "PostgreSQL" in sys_inst:
                return (
                    f"WITH ranked AS ("
                    f"SELECT c.{rcol}, c.{name_col}, {metric_expr} AS net_revenue, "
                    f"ROW_NUMBER() OVER (PARTITION BY c.{rcol} ORDER BY {metric_expr} DESC) AS rn "
                    f"FROM {fact_tbl['fqn']} f JOIN {dim_cust['fqn']} c ON f.{cust_key} = c.{cust_key}"
                    f"{where_str} GROUP BY c.{rcol}, c.{name_col}"
                    f") SELECT {rcol}, {name_col}, net_revenue FROM ranked WHERE rn <= {k_val} ORDER BY {rcol}, net_revenue DESC"
                )
            return (
                f"SELECT c.{rcol}, c.{name_col}, {metric_expr} AS net_revenue "
                f"FROM {fact_tbl['fqn']} f JOIN {dim_cust['fqn']} c ON f.{cust_key} = c.{cust_key}"
                f"{where_str} GROUP BY c.{rcol}, c.{name_col} "
                f"QUALIFY ROW_NUMBER() OVER (PARTITION BY c.{rcol} ORDER BY {metric_expr} DESC) <= {k_val} "
                f"ORDER BY c.{rcol}, net_revenue DESC"
            )

        # Case D: Standard Fact (+ optional Dimension) Analytical Query
        joins_sql = ""
        if dim_cust and (
            any(w.startswith("c.") for w in where_clauses)
            or (group_col_sql and group_col_sql.startswith("c."))
        ):
            cust_key = next((c for c in fact_tbl["cols"] if c in dim_cust["cols"] and c.endswith("_id")), "customer_id")
            joins_sql = f" JOIN {dim_cust['fqn']} c ON f.{cust_key} = c.{cust_key}"

        where_str = f" WHERE {' AND '.join(dict.fromkeys(where_clauses))}" if where_clauses else ""
        if group_col_sql:
            return (
                f"SELECT {group_col_sql} AS {group_alias}, {metric_expr} AS net_revenue "
                f"FROM {fact_tbl['fqn']} f{joins_sql}{where_str} "
                f"GROUP BY {group_col_sql} ORDER BY net_revenue DESC"
            )
        return f"SELECT {metric_expr} AS net_revenue FROM {fact_tbl['fqn']} f{joins_sql}{where_str}"

    @staticmethod
    def _parse_assets_from_prompt(sys_inst: str) -> list[dict]:
        assets: list[dict] = []
        lines = sys_inst.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("- ") and "(provider=" in line:
                fqn = line[2:].split(" (provider=")[0].strip()
                mandatory: list[str] = []
                if "MANDATORY WHERE:" in line:
                    mand_part = line.split("MANDATORY WHERE:", 1)[1].strip()
                    mandatory = [m.strip() for m in mand_part.split(" AND ") if m.strip()]
                cols: list[str] = []
                if i + 1 < len(lines) and "Columns:" in lines[i + 1]:
                    col_raw = lines[i + 1].split("Columns:", 1)[1].strip()
                    # Strip `{samples: ...}` or `{range: ...}` blocks before splitting on commas!
                    col_clean = re.sub(r"\{[^{}]*\}", "", col_raw)
                    for item in col_clean.split(","):
                        cname = item.strip().split(":")[0].strip()
                        if cname:
                            cols.append(cname)
                assets.append({"fqn": fqn, "cols": cols, "mandatory": mandatory})
        return assets

    @staticmethod
    def _parse_resolved_values(sys_inst: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for m in re.finditer(r"->\s*[a-zA-Z0-9_.]+\.([a-zA-Z0-9_]+)\s*=\s*'([^']+)'", sys_inst):
            out.append((m.group(1), m.group(2)))
        return out

    @staticmethod
    def _parse_metrics(sys_inst: str) -> list[str]:
        out: list[str] = []
        for m in re.finditer(r":\s*`([^`]+)`\s*on\s+", sys_inst):
            out.append(m.group(1))
        return out

    @staticmethod
    def _qualify_columns(expr_sql: str, known_cols: list[str], alias: str) -> str:
        out = expr_sql
        for col in sorted(known_cols, key=len, reverse=True):
            out = re.sub(rf"(?<!\.)\b{re.escape(col)}\b", f"{alias}.{col}", out)
        return out


def anthropic_client():
    """AsyncAnthropic with benchmark-grade retries; adds the workspace header for org-level keys."""
    from anthropic import AsyncAnthropic

    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    return AsyncAnthropic(
        max_retries=8, default_headers={"anthropic-workspace-id": ws} if ws else None
    )


def resolve_adk_model(model: str | BaseLlm | None = None) -> str | BaseLlm:
    """
    Returns a live Gemini / LiteLLM model handle when configured, or falls back cleanly to
    `OntologyAwareDeterministicLlm` for zero-key local/CI execution.
    """
    if isinstance(model, BaseLlm):
        return model
    if (not model or model == "auto") and os.environ.get("ANTHROPIC_API_KEY"):
        model = os.environ.get("ADK_NL2SQL_MODEL", "claude-opus-5-5")
    if model and model.startswith("claude-"):
        from google.adk.models.anthropic_llm import AnthropicLlm

        # Benchmarks fire hundreds of calls; ride out 429s instead of scoring them as wrong answers.
        return AnthropicLlm(model=model, max_tokens=16000, client=anthropic_client())
    if model and model != "auto":
        return model
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return os.environ.get("ADK_NL2SQL_MODEL", "gemini-2.5-flash")
    # No silent fallback to the rule-based test double: it returns confident nonsense on real data.
    raise RuntimeError(
        "No LLM configured: set ANTHROPIC_API_KEY (or ANTHROPIC_KEY_FILE) or GOOGLE_API_KEY, "
        "or pass model=... explicitly (tests use OntologyAwareDeterministicLlm)."
    )
