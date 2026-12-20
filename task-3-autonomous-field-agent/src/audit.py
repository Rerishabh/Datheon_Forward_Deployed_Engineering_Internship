"""Append-only, tenant-isolated structured audit logger with recursive redaction."""

from __future__ import annotations

import threading
import uuid
from typing import Any, Optional

from src.models import ApprovalStatus, AuditEvent, AuthContext, RiskLevel, utc_now

_SENSITIVE_KEY_FRAGMENTS: frozenset[str] = frozenset(
    {
        "password",
        "secret",
        "token",
        "jwt",
        "api_key",
        "apikey",
        "authorization",
        "auth_header",
        "bearer",
        "private_key",
        "credential",
    }
)


def redact_sensitive_data(value: Any) -> Any:
    """Recursively redact sensitive keys and bearer/JWT-like strings."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            lower_k = key_str.lower()
            if any(frag in lower_k for frag in _SENSITIVE_KEY_FRAGMENTS):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = redact_sensitive_data(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower().startswith("bearer "):
            return "Bearer [REDACTED]"
        # Redact compact JWT-shaped strings (header.payload.sig)
        if stripped.count(".") == 2 and len(stripped) > 40 and " " not in stripped:
            return "[REDACTED_JWT]"
        return value
    return value


class AuditLogger:
    """Thread-safe, append-only audit logger partitioned by tenant_id."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events: list[AuditEvent] = []

    def log_event(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        action: str,
        policy_decision: str,
        approval_status: ApprovalStatus,
        execution_result: str,
        correlation_id: str,
        summary: str,
        idempotency_key: Optional[str] = None,
        risk_level: Optional[RiskLevel] = None,
    ) -> AuditEvent:
        """Append an immutable, redacted AuditEvent."""
        safe_summary = str(redact_sensitive_data(summary))[:500]
        event = AuditEvent(
            event_id=f"evt_{uuid.uuid4().hex[:16]}",
            timestamp=utc_now(),
            tenant_id=tenant_id,
            actor_id=actor_id,
            action=action,
            idempotency_key=idempotency_key,
            risk_level=risk_level,
            policy_decision=policy_decision,
            approval_status=approval_status,
            execution_result=execution_result,
            correlation_id=correlation_id,
            summary=safe_summary,
        )
        with self._lock:
            self._events.append(event)
        return event

    def get_events(self, user: AuthContext) -> tuple[AuditEvent, ...]:
        """Return an immutable tuple of audit events strictly for user.tenant_id."""
        with self._lock:
            return tuple(
                ev for ev in self._events if ev.tenant_id == user.tenant_id
            )
