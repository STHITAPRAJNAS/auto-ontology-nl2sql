"""Adaptive Model Router & Ontology-Driven Reactive BaseLlm for Google ADK 2.15+."""

from __future__ import annotations

import os
from pathlib import Path

from google.adk.models.base_llm import BaseLlm


def load_anthropic_key_file() -> None:
    """Populate ANTHROPIC_API_KEY from ANTHROPIC_KEY_FILE (with ~ expansion) when unset."""
    keyfile = os.environ.get("ANTHROPIC_KEY_FILE")
    if not os.environ.get("ANTHROPIC_API_KEY") and keyfile:
        expanded = Path(keyfile).expanduser()
        if expanded.is_file():
            os.environ["ANTHROPIC_API_KEY"] = expanded.read_text(encoding="utf-8").strip()


def anthropic_client():
    """AsyncAnthropic with benchmark-grade retries; adds the workspace header for org-level keys."""
    from anthropic import AsyncAnthropic

    load_anthropic_key_file()
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    return AsyncAnthropic(
        max_retries=8, default_headers={"anthropic-workspace-id": ws} if ws else None
    )


def resolve_adk_model(model: str | BaseLlm | None = None) -> str | BaseLlm:
    """
    Returns a live Gemini / Anthropic / Ollama model handle when configured.
    """
    if isinstance(model, BaseLlm):
        return model
    if (not model or model == "auto") and os.environ.get("ADK_NL2SQL_MODEL"):
        model = os.environ["ADK_NL2SQL_MODEL"]
    if model and model.startswith(("ollama/", "ollama:")):
        from .ollama_llm import OllamaAdkLlm, strip_ollama_prefix

        return OllamaAdkLlm(model=f"ollama/{strip_ollama_prefix(model)}")
    load_anthropic_key_file()
    if (not model or model == "auto") and os.environ.get("ANTHROPIC_API_KEY"):
        model = os.environ.get("ADK_NL2SQL_MODEL", "claude-opus-5-5")
    if model and model.startswith("claude-"):
        from google.adk.models.anthropic_llm import AnthropicLlm

        # Benchmarks fire hundreds of calls; ride out 429s instead of scoring them as wrong answers.
        return AnthropicLlm(model=model, max_tokens=16000, client=anthropic_client())
    if (not model or model == "auto") and (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        model = os.environ.get("ADK_NL2SQL_MODEL", "gemini-3.5-flash-lite")
    if model and model.startswith("gemini"):
        from google.adk.models.google_llm import Gemini
        from google.genai import types

        # Same reason as above; free-tier keys allow only ~15 requests a minute.
        return Gemini(model=model, retry_options=types.HttpRetryOptions(attempts=10, initial_delay=5, max_delay=65))
    if model and model != "auto":
        return model
    # No silent fallback to the rule-based test double: it returns confident nonsense on real data.
    raise RuntimeError(
        "No LLM configured: set ANTHROPIC_API_KEY (or ANTHROPIC_KEY_FILE) or GOOGLE_API_KEY, "
        "or pass model=... explicitly (tests pass a fake model)."
    )
