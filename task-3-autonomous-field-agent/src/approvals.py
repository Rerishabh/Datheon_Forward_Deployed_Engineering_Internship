"""Deterministic policy engine and thread-safe human approval store."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Literal, Optional

from src.models import (
    ActionType,
    AgentRole,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalStatus,
    AuthContext,
    RiskLevel,
    ToolCall,
    ToolResult,
    utc_now,
)


class PolicyError(Exception):
    """Raised when policy evaluation fails or denies an operation."""


class ApprovalError(Exception):
    """Base error for approval store operations."""


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval request is not found in the caller's tenant."""


class ApprovalForbiddenError(ApprovalError):
    """Raised when an actor is not permitted to decide an approval."""


class ApprovalConflictError(ApprovalError):
    """Raised on invalid state transitions or tamper detection."""


_BASE_RISK_BY_ACTION: dict[ActionType, RiskLevel] = {
    ActionType.GET_CUSTOMER: RiskLevel.LOW,
    ActionType.LIST_OPEN_ORDERS: RiskLevel.LOW,
    ActionType.CHECK_INVENTORY: RiskLevel.LOW,
    ActionType.CREATE_CRM_NOTE: RiskLevel.MEDIUM,
    ActionType.UPDATE_TICKET_STATUS: RiskLevel.MEDIUM,
    ActionType.ISSUE_REFUND: RiskLevel.HIGH,
    ActionType.CREATE_PURCHASE_ORDER: RiskLevel.HIGH,
    ActionType.UPDATE_CREDIT_LIMIT: RiskLevel.HIGH,
}

_APPROVER_ROLES: frozenset[AgentRole] = frozenset(
    {AgentRole.SUPERVISOR, AgentRole.TENANT_ADMIN}
)
_WRITER_ROLES: frozenset[AgentRole] = frozenset(
    {AgentRole.FIELD_AGENT, AgentRole.SUPERVISOR, AgentRole.TENANT_ADMIN}
)


@dataclass(frozen=True)
class PolicyEvaluation:
    """Result of deterministic policy evaluation."""

    decision: Literal["allow", "requires_approval", "deny"]
    risk_level: RiskLevel
    reason: str


class PolicyEngine:
    """Deterministic policy engine evaluating every proposed tool call."""

    def __init__(
        self,
        financial_threshold: Decimal = Decimal("500.00"),
    ) -> None:
        if financial_threshold < Decimal("0"):
            raise ValueError("financial_threshold must be non-negative.")
        self._financial_threshold = financial_threshold

    def _extract_financial_amount(self, tool_call: ToolCall) -> Optional[Decimal]:
        args = tool_call.arguments
        if tool_call.tool_name == ActionType.ISSUE_REFUND and "amount" in args:
            return Decimal(str(args["amount"]))
        if tool_call.tool_name == ActionType.UPDATE_CREDIT_LIMIT and "new_limit" in args:
            return Decimal(str(args["new_limit"]))
        if tool_call.tool_name == ActionType.CREATE_PURCHASE_ORDER:
            qty = Decimal(str(args.get("quantity", 0)))
            price = Decimal(str(args.get("unit_price", 0)))
            return qty * price
        return None

    def evaluate(self, tool_call: ToolCall, user: AuthContext) -> PolicyEvaluation:
        """Evaluate a validated ToolCall against deterministic RBAC and risk rules."""
        if not isinstance(tool_call, ToolCall) or not isinstance(user, AuthContext):
            return PolicyEvaluation(
                decision="deny",
                risk_level=RiskLevel.HIGH,
                reason="Invalid tool call or authentication context.",
            )

        base_risk = _BASE_RISK_BY_ACTION.get(tool_call.tool_name)
        if base_risk is None:
            return PolicyEvaluation(
                decision="deny",
                risk_level=RiskLevel.HIGH,
                reason="Unknown or unallowlisted tool.",
            )

        effective_risk = base_risk
        financial_amount = self._extract_financial_amount(tool_call)
        if (
            financial_amount is not None
            and financial_amount > self._financial_threshold
        ):
            effective_risk = RiskLevel.HIGH

        if effective_risk == RiskLevel.LOW:
            return PolicyEvaluation(
                decision="allow",
                risk_level=RiskLevel.LOW,
                reason="Read-only action permitted for authenticated user.",
            )

        if user.role not in _WRITER_ROLES:
            return PolicyEvaluation(
                decision="deny",
                risk_level=effective_risk,
                reason=f"Role '{user.role.value}' is not permitted to perform write actions.",
            )

        if effective_risk == RiskLevel.MEDIUM:
            return PolicyEvaluation(
                decision="allow",
                risk_level=RiskLevel.MEDIUM,
                reason="Bounded write permitted for authorized role.",
            )

        return PolicyEvaluation(
            decision="requires_approval",
            risk_level=RiskLevel.HIGH,
            reason="High-impact action requires human approval.",
        )


class ApprovalStore:
    """Thread-safe, tenant-isolated approval store with tamper-evident execution."""

    def __init__(
        self,
        policy_engine: PolicyEngine,
        prevent_self_approval: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._policy_engine = policy_engine
        self._prevent_self_approval = prevent_self_approval
        # Partitioned by (tenant_id, approval_id)
        self._approvals: dict[tuple[str, str], ApprovalRequest] = {}

    def create_pending(
        self,
        tool_call: ToolCall,
        user: AuthContext,
        risk_level: RiskLevel,
    ) -> ApprovalRequest:
        with self._lock:
            approval_id = f"apr_{uuid.uuid4().hex[:16]}"
            req = ApprovalRequest(
                approval_id=approval_id,
                tenant_id=user.tenant_id,
                requested_by=user.user_id,
                tool_call=tool_call,
                tool_call_digest=tool_call.canonical_digest(),
                risk_level=risk_level,
                status=ApprovalStatus.PENDING,
                created_at=utc_now(),
            )
            self._approvals[(user.tenant_id, approval_id)] = req
            return req

    def get_approval(self, approval_id: str, user: AuthContext) -> ApprovalRequest:
        with self._lock:
            req = self._approvals.get((user.tenant_id, approval_id))
            if req is None:
                raise ApprovalNotFoundError("Approval request not found.")
            return req

    def list_approvals(self, user: AuthContext) -> list[ApprovalRequest]:
        with self._lock:
            return [
                req
                for (t_id, _), req in self._approvals.items()
                if t_id == user.tenant_id
            ]

    def tamper_for_test_only_check(self) -> None:
        """No-op marker; internal _approvals should never be mutated externally."""

    def decide_and_execute(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        approver: AuthContext,
        executor_fn: Callable[[ToolCall, str], ToolResult],
    ) -> ApprovalRequest:
        """Record an approver decision and execute the stored validated ToolCall."""
        if approver.role not in _APPROVER_ROLES:
            raise ApprovalForbiddenError(
                f"Role '{approver.role.value}' is not authorized to decide approvals."
            )

        with self._lock:
            key = (approver.tenant_id, approval_id)
            req = self._approvals.get(key)
            if req is None:
                raise ApprovalNotFoundError("Approval request not found.")

            if (
                self._prevent_self_approval
                and req.requested_by == approver.user_id
            ):
                raise ApprovalForbiddenError("Self-approval is prohibited.")

            # Idempotency & terminal state protection
            if req.status == ApprovalStatus.REJECTED:
                if decision.decision == "reject":
                    return req
                raise ApprovalConflictError(
                    "Cannot approve an already rejected request."
                )
            if req.status in {ApprovalStatus.EXECUTED, ApprovalStatus.FAILED}:
                if decision.decision == "approve" and req.status == ApprovalStatus.EXECUTED:
                    return req
                raise ApprovalConflictError(
                    f"Approval request is already in terminal state '{req.status.value}'."
                )

            now = utc_now()
            if decision.decision == "reject":
                updated = req.model_copy(
                    update={
                        "status": ApprovalStatus.REJECTED,
                        "decided_at": now,
                        "decided_by": approver.user_id,
                        "decision_reason": decision.reason,
                    }
                )
                self._approvals[key] = updated
                return updated

            # Verify stored tool_call has not been tampered with
            if req.tool_call.canonical_digest() != req.tool_call_digest:
                failed = req.model_copy(
                    update={
                        "status": ApprovalStatus.FAILED,
                        "decided_at": now,
                        "decided_by": approver.user_id,
                        "decision_reason": "Stored tool call integrity check failed.",
                    }
                )
                self._approvals[key] = failed
                raise ApprovalConflictError(
                    "Stored tool call failed integrity verification."
                )

            # Revalidate original action through PolicyEngine before execution
            recheck = self._policy_engine.evaluate(req.tool_call, approver)
            if recheck.decision == "deny":
                failed = req.model_copy(
                    update={
                        "status": ApprovalStatus.FAILED,
                        "decided_at": now,
                        "decided_by": approver.user_id,
                        "decision_reason": recheck.reason,
                    }
                )
                self._approvals[key] = failed
                raise ApprovalForbiddenError(recheck.reason)

            # Execute ONLY the stored, validated ToolCall within approver.tenant_id
            result = executor_fn(req.tool_call, req.tenant_id)
            final_status = (
                ApprovalStatus.EXECUTED if result.success else ApprovalStatus.FAILED
            )
            updated = req.model_copy(
                update={
                    "status": final_status,
                    "decided_at": now,
                    "decided_by": approver.user_id,
                    "decision_reason": decision.reason,
                    "execution_result": result,
                }
            )
            self._approvals[key] = updated
            return updated
