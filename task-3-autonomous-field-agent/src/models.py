"""Strongly typed Pydantic models and enums for the Autonomous Field Agent."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _validate_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    stripped = value.strip()
    if not stripped or not _IDENTIFIER_RE.match(stripped):
        raise ValueError(f"{field_name} is empty or contains invalid characters.")
    return stripped


def _validate_positive_decimal(value: object, field_name: str) -> Decimal:
    if isinstance(value, (float, bool)):
        raise ValueError(f"{field_name} must be a Decimal or string, not float.")
    try:
        dec = Decimal(str(value)) if not isinstance(value, Decimal) else value
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid decimal amount.") from exc
    if not dec.is_finite() or dec <= Decimal("0"):
        raise ValueError(f"{field_name} must be strictly greater than zero.")
    return dec.quantize(Decimal("0.01"))


class ActionType(str, Enum):
    """Allowlisted ERP/CRM tool actions."""

    # Read-only (LOW)
    GET_CUSTOMER = "get_customer"
    LIST_OPEN_ORDERS = "list_open_orders"
    CHECK_INVENTORY = "check_inventory"

    # Bounded writes (MEDIUM)
    CREATE_CRM_NOTE = "create_crm_note"
    UPDATE_TICKET_STATUS = "update_ticket_status"

    # High-impact writes (HIGH)
    ISSUE_REFUND = "issue_refund"
    CREATE_PURCHASE_ORDER = "create_purchase_order"
    UPDATE_CREDIT_LIMIT = "update_credit_limit"


MUTATING_ACTIONS: frozenset[ActionType] = frozenset(
    {
        ActionType.CREATE_CRM_NOTE,
        ActionType.UPDATE_TICKET_STATUS,
        ActionType.ISSUE_REFUND,
        ActionType.CREATE_PURCHASE_ORDER,
        ActionType.UPDATE_CREDIT_LIMIT,
    }
)


class RiskLevel(str, Enum):
    """Deterministic risk classification for tool actions."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ApprovalStatus(str, Enum):
    """Lifecycle status of an approval or execution."""

    NOT_REQUIRED = "NOT_REQUIRED"
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"


class AgentRole(str, Enum):
    """RBAC roles for the Autonomous Field Agent."""

    VIEWER = "viewer"
    FIELD_AGENT = "field_agent"
    SUPERVISOR = "supervisor"
    TENANT_ADMIN = "tenant_admin"


class AuthContext(BaseModel):
    """Verified authentication context derived from JWT claims."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1, max_length=128)
    email: str = Field(..., min_length=3, max_length=254)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    role: AgentRole
    departments: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        return _validate_identifier(value, "user_id")

    @field_validator("tenant_id")
    @classmethod
    def validate_tenant_id(cls, value: str) -> str:
        return _validate_identifier(value, "tenant_id")

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        stripped = value.strip()
        if not _EMAIL_RE.match(stripped):
            raise ValueError("email must be valid.")
        return stripped.lower()

    @field_validator("departments", mode="before")
    @classmethod
    def validate_departments(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError("departments must be a list or tuple.")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Department names must be non-empty strings.")
            dept = item.strip().lower()
            if dept in seen:
                raise ValueError(f"Duplicate department: '{dept}'.")
            seen.add(dept)
            normalized.append(dept)
        return tuple(normalized)


# --- Strict ERP/CRM Tool Argument Schemas (extra="forbid", no tenant_id) ---


class GetCustomerArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    customer_id: str

    @field_validator("customer_id")
    @classmethod
    def validate_cid(cls, v: str) -> str:
        return _validate_identifier(v, "customer_id")


class ListOpenOrdersArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    customer_id: Optional[str] = None

    @field_validator("customer_id")
    @classmethod
    def validate_optional_cid(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _validate_identifier(v, "customer_id")


class CheckInventoryArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    sku: str

    @field_validator("sku")
    @classmethod
    def validate_sku(cls, v: str) -> str:
        return _validate_identifier(v, "sku")


class CreateCRMNoteArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    customer_id: str
    note: str = Field(..., min_length=1, max_length=2000)

    @field_validator("customer_id")
    @classmethod
    def validate_cid(cls, v: str) -> str:
        return _validate_identifier(v, "customer_id")


class UpdateTicketStatusArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    ticket_id: str
    new_status: Literal["open", "in_progress", "resolved", "closed"]

    @field_validator("ticket_id")
    @classmethod
    def validate_tid(cls, v: str) -> str:
        return _validate_identifier(v, "ticket_id")


class IssueRefundArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    order_id: str
    amount: Decimal
    currency: str = Field(default="USD")
    reason: str = Field(..., min_length=1, max_length=500)

    @field_validator("order_id")
    @classmethod
    def validate_oid(cls, v: str) -> str:
        return _validate_identifier(v, "order_id")

    @field_validator("amount", mode="before")
    @classmethod
    def validate_amount(cls, v: object) -> Decimal:
        return _validate_positive_decimal(v, "amount")

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str) -> str:
        cur = v.strip().upper()
        if not _CURRENCY_RE.match(cur):
            raise ValueError("currency must be a 3-letter ISO code.")
        return cur


class CreatePurchaseOrderArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    vendor_id: str
    sku: str
    quantity: int = Field(..., ge=1, le=100_000)
    unit_price: Decimal
    currency: str = Field(default="USD")

    @field_validator("vendor_id", "sku")
    @classmethod
    def validate_ids(cls, v: str) -> str:
        return _validate_identifier(v, "identifier")

    @field_validator("unit_price", mode="before")
    @classmethod
    def validate_price(cls, v: object) -> Decimal:
        return _validate_positive_decimal(v, "unit_price")

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str) -> str:
        cur = v.strip().upper()
        if not _CURRENCY_RE.match(cur):
            raise ValueError("currency must be a 3-letter ISO code.")
        return cur


class UpdateCreditLimitArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    customer_id: str
    new_limit: Decimal
    currency: str = Field(default="USD")
    reason: str = Field(..., min_length=1, max_length=500)

    @field_validator("customer_id")
    @classmethod
    def validate_cid(cls, v: str) -> str:
        return _validate_identifier(v, "customer_id")

    @field_validator("new_limit", mode="before")
    @classmethod
    def validate_limit(cls, v: object) -> Decimal:
        return _validate_positive_decimal(v, "new_limit")

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str) -> str:
        cur = v.strip().upper()
        if not _CURRENCY_RE.match(cur):
            raise ValueError("currency must be a 3-letter ISO code.")
        return cur


TOOL_ARG_MODELS: dict[ActionType, type[BaseModel]] = {
    ActionType.GET_CUSTOMER: GetCustomerArgs,
    ActionType.LIST_OPEN_ORDERS: ListOpenOrdersArgs,
    ActionType.CHECK_INVENTORY: CheckInventoryArgs,
    ActionType.CREATE_CRM_NOTE: CreateCRMNoteArgs,
    ActionType.UPDATE_TICKET_STATUS: UpdateTicketStatusArgs,
    ActionType.ISSUE_REFUND: IssueRefundArgs,
    ActionType.CREATE_PURCHASE_ORDER: CreatePurchaseOrderArgs,
    ActionType.UPDATE_CREDIT_LIMIT: UpdateCreditLimitArgs,
}


class ToolCall(BaseModel):
    """Validated, immutable proposal for an ERP/CRM tool invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    tool_name: ActionType
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = Field(default=None, min_length=1, max_length=128)
    rationale: str = Field(default="", max_length=500)

    @field_validator("idempotency_key")
    @classmethod
    def validate_idem_key(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _validate_identifier(v, "idempotency_key")

    @model_validator(mode="after")
    def validate_tool_contract(self) -> "ToolCall":
        if self.tool_name in MUTATING_ACTIONS and not self.idempotency_key:
            raise ValueError(
                f"Mutating action '{self.tool_name.value}' requires an idempotency_key."
            )
        arg_model = TOOL_ARG_MODELS[self.tool_name]
        validated = arg_model.model_validate(self.arguments)
        # Store normalized JSON-safe dict back on frozen model via object.__setattr__
        object.__setattr__(self, "arguments", validated.model_dump(mode="json"))
        return self

    def canonical_digest(self) -> str:
        """Compute tamper-evident SHA-256 digest of the tool call."""
        payload = json.dumps(
            {
                "tool_name": self.tool_name.value,
                "arguments": self.arguments,
                "idempotency_key": self.idempotency_key,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ToolResult(BaseModel):
    """Structured outcome of a single proposed tool call."""

    model_config = ConfigDict(frozen=True)

    tool_name: ActionType
    success: bool
    risk_level: RiskLevel
    approval_status: ApprovalStatus
    approval_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    data: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class AgentRequest(BaseModel):
    """Client request to run the autonomous field agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(..., min_length=1, max_length=4000)
    correlation_id: Optional[str] = Field(default=None, min_length=1, max_length=128)

    @field_validator("correlation_id")
    @classmethod
    def validate_corr_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _validate_identifier(v, "correlation_id")


class AgentRunResponse(BaseModel):
    """Structured response from POST /agent/run."""

    model_config = ConfigDict(frozen=True)

    correlation_id: str
    results: list[ToolResult] = Field(default_factory=list)
    status: str = Field(default="completed")


class ApprovalDecision(BaseModel):
    """Human approver decision payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Literal["approve", "reject"]
    reason: Optional[str] = Field(default=None, max_length=500)


class ApprovalRequest(BaseModel):
    """Immutable snapshot of a pending or decided approval request."""

    model_config = ConfigDict(frozen=True)

    approval_id: str
    tenant_id: str
    requested_by: str
    tool_call: ToolCall
    tool_call_digest: str
    risk_level: RiskLevel
    status: ApprovalStatus
    created_at: datetime
    decided_at: Optional[datetime] = None
    decided_by: Optional[str] = None
    decision_reason: Optional[str] = None
    execution_result: Optional[ToolResult] = None

    @field_validator("created_at", "decided_at")
    @classmethod
    def ensure_utc_aware(cls, v: Optional[datetime]) -> Optional[datetime]:
        if v is None:
            return None
        if v.tzinfo is None:
            raise ValueError("Timestamps must be timezone-aware.")
        return v.astimezone(timezone.utc)


class AuditEvent(BaseModel):
    """Immutable, redacted audit trail event."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    tenant_id: str
    actor_id: str
    action: str
    idempotency_key: Optional[str] = None
    risk_level: Optional[RiskLevel] = None
    policy_decision: str
    approval_status: ApprovalStatus
    execution_result: str
    correlation_id: str
    summary: str

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_timestamp(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("AuditEvent timestamp must be timezone-aware.")
        return v.astimezone(timezone.utc)


class TokenRequest(BaseModel):
    """Development/test-only token issuance request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1, max_length=128)
    email: str = Field(..., min_length=3, max_length=254)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    role: AgentRole
    departments: list[str] = Field(default_factory=list)


class TokenResponse(BaseModel):
    """OAuth2 bearer token response."""

    model_config = ConfigDict(frozen=True)

    access_token: str
    token_type: str = "bearer"
    expires_in: int
