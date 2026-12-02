"""Zero-Trust OBO identity propagation, tenant isolation, and PII/slice literal guards."""

from __future__ import annotations

import contextvars
import re
from collections.abc import Iterator
from contextlib import contextmanager

from .models import AuthPrincipal

_CURRENT_PRINCIPAL: contextvars.ContextVar[AuthPrincipal | None] = contextvars.ContextVar(
    "adk_nl2sql_current_principal",
    default=None,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_OR_CARD_RE = re.compile(r"\b(?:\d{3}-\d{2}-\d{4}|\d{13,19})\b")
_USER_SLICE_COL_RE = re.compile(
    r"\b(user_id|owner_id|email|rep_email|employee_id|ssn|phone|assigned_to)\b",
    re.IGNORECASE,
)


def get_current_principal() -> AuthPrincipal:
    current = _CURRENT_PRINCIPAL.get()
    if current is None:
        return AuthPrincipal(user_id="anonymous", tenant_id="default_enterprise")
    return current


def set_current_principal(principal: AuthPrincipal) -> contextvars.Token[AuthPrincipal | None]:
    return _CURRENT_PRINCIPAL.set(principal)


@contextmanager
def principal_context(principal: AuthPrincipal) -> Iterator[AuthPrincipal]:
    token = _CURRENT_PRINCIPAL.set(principal)
    try:
        yield principal
    finally:
        _CURRENT_PRINCIPAL.reset(token)


def contains_personal_or_pii_literal(text_or_sql: str, principal: AuthPrincipal | None = None) -> bool:
    """Returns True if an expression contains PII or user-specific slice filters unsafe to share."""
    if _EMAIL_RE.search(text_or_sql) or _SSN_OR_CARD_RE.search(text_or_sql):
        return True
    if _USER_SLICE_COL_RE.search(text_or_sql):
        return True
    if principal and principal.user_id not in ("anonymous", "analyst", "system"):
        if re.search(rf"'{re.escape(principal.user_id)}'", text_or_sql, re.IGNORECASE):
            return True
    return False
