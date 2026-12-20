"""Unit tests for PolicyEngine and ApprovalStore security invariants."""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.approvals import (
    ApprovalConflictError,
    ApprovalForbiddenError,
    ApprovalNotFoundError,
    ApprovalStore,
    PolicyEngine,
)
from src.erp_crm import InMemoryERPCRMClient
from src.models import (
    ActionType,
    AgentRole,
    ApprovalDecision,
    ApprovalStatus,
    AuthContext,
    RiskLevel,
    ToolCall,
    ToolResult,
)
from src.agent import ToolExecutor


def _user(user_id: str, role: AgentRole, tenant_id: str = "tenant_a") -> AuthContext:
    return AuthContext(
        user_id=user_id,
        email=f"{user_id}@{tenant_id}.com",
        tenant_id=tenant_id,
        role=role,
        departments=["sales"],
    )


class TestPolicyEngine:
    """Deterministic policy evaluation tests."""

    def test_read_only_allowed_for_all_authenticated_roles(self) -> None:
        engine = PolicyEngine()
        tc = ToolCall(
            tool_name=ActionType.GET_CUSTOMER,
            arguments={"customer_id": "cust_101"},
        )
        for role in AgentRole:
            res = engine.evaluate(tc, _user("u1", role))
            assert res.decision == "allow"
            assert res.risk_level == RiskLevel.LOW

    def test_unauthorized_medium_write_denied_for_viewer(self) -> None:
        engine = PolicyEngine()
        tc = ToolCall(
            tool_name=ActionType.CREATE_CRM_NOTE,
            arguments={"customer_id": "cust_101", "note": "Follow up"},
            idempotency_key="idem_1",
        )
        res_viewer = engine.evaluate(tc, _user("v1", AgentRole.VIEWER))
        assert res_viewer.decision == "deny"

        res_agent = engine.evaluate(tc, _user("a1", AgentRole.FIELD_AGENT))
        assert res_agent.decision == "allow"
        assert res_agent.risk_level == RiskLevel.MEDIUM

    def test_high_risk_always_requires_approval(self) -> None:
        engine = PolicyEngine(financial_threshold=Decimal("500.00"))
        tc = ToolCall(
            tool_name=ActionType.ISSUE_REFUND,
            arguments={
                "order_id": "ord_1001",
                "amount": "25.00",
                "currency": "USD",
                "reason": "Small refund",
            },
            idempotency_key="idem_small",
        )
        # Even small refunds and even tenant_admin require approval
        res = engine.evaluate(tc, _user("admin1", AgentRole.TENANT_ADMIN))
        assert res.decision == "requires_approval"
        assert res.risk_level == RiskLevel.HIGH

    def test_financial_threshold_enforced(self) -> None:
        engine = PolicyEngine(financial_threshold=Decimal("100.00"))
        tc = ToolCall(
            tool_name=ActionType.CREATE_PURCHASE_ORDER,
            arguments={
                "vendor_id": "vend_01",
                "sku": "sku_pump_01",
                "quantity": 5,
                "unit_price": "50.00",
                "currency": "USD",
            },
            idempotency_key="idem_po_1",
        )
        res = engine.evaluate(tc, _user("a1", AgentRole.FIELD_AGENT))
        assert res.decision == "requires_approval"
        assert res.risk_level == RiskLevel.HIGH

    def test_fail_closed_on_invalid_inputs(self) -> None:
        engine = PolicyEngine()
        res = engine.evaluate("not_a_tool_call", _user("u1", AgentRole.TENANT_ADMIN))  # type: ignore[arg-type]
        assert res.decision == "deny"


class TestApprovalStore:
    """Tests for approval lifecycle, self-approval, tampering, and tenant isolation."""

    def _refund_call(self, key: str = "idem_ref_1") -> ToolCall:
        return ToolCall(
            tool_name=ActionType.ISSUE_REFUND,
            arguments={
                "order_id": "ord_1001",
                "amount": "100.00",
                "currency": "USD",
                "reason": "Damaged",
            },
            idempotency_key=key,
        )

    def test_pending_approval_and_execution_flow(self) -> None:
        engine = PolicyEngine()
        store = ApprovalStore(engine, prevent_self_approval=True)
        erp = InMemoryERPCRMClient()
        executor = ToolExecutor(erp)

        agent_user = _user("agent_1", AgentRole.FIELD_AGENT, "tenant_a")
        supervisor = _user("sup_1", AgentRole.SUPERVISOR, "tenant_a")

        pending = store.create_pending(self._refund_call(), agent_user, RiskLevel.HIGH)
        assert pending.status == ApprovalStatus.PENDING

        decided = store.decide_and_execute(
            pending.approval_id,
            ApprovalDecision(decision="approve", reason="Verified"),
            supervisor,
            lambda tc, t_id: executor.execute(
                tc, t_id, RiskLevel.HIGH, ApprovalStatus.APPROVED, pending.approval_id
            ),
        )
        assert decided.status == ApprovalStatus.EXECUTED
        assert decided.decided_by == "sup_1"
        assert decided.execution_result is not None
        assert decided.execution_result.success is True

        # Idempotent duplicate approve returns same EXECUTED record without re-executing
        dup = store.decide_and_execute(
            pending.approval_id,
            ApprovalDecision(decision="approve", reason="Retry"),
            supervisor,
            lambda tc, t_id: pytest.fail("Should not re-execute on duplicate approve"),
        )
        assert dup.status == ApprovalStatus.EXECUTED

    def test_self_approval_prevented(self) -> None:
        engine = PolicyEngine()
        store = ApprovalStore(engine, prevent_self_approval=True)
        supervisor = _user("sup_1", AgentRole.SUPERVISOR, "tenant_a")
        pending = store.create_pending(self._refund_call(), supervisor, RiskLevel.HIGH)

        with pytest.raises(ApprovalForbiddenError):
            store.decide_and_execute(
                pending.approval_id,
                ApprovalDecision(decision="approve"),
                supervisor,
                lambda tc, t_id: ToolResult(
                    tool_name=tc.tool_name,
                    success=True,
                    risk_level=RiskLevel.HIGH,
                    approval_status=ApprovalStatus.EXECUTED,
                ),
            )

    def test_approval_after_rejection_and_reject_after_execution_blocked(self) -> None:
        engine = PolicyEngine()
        store = ApprovalStore(engine, prevent_self_approval=True)
        agent_user = _user("agent_1", AgentRole.FIELD_AGENT, "tenant_a")
        supervisor = _user("sup_1", AgentRole.SUPERVISOR, "tenant_a")

        p1 = store.create_pending(self._refund_call("k1"), agent_user, RiskLevel.HIGH)
        rejected = store.decide_and_execute(
            p1.approval_id,
            ApprovalDecision(decision="reject", reason="Denied"),
            supervisor,
            lambda tc, t_id: pytest.fail("Should not execute on reject"),
        )
        assert rejected.status == ApprovalStatus.REJECTED

        with pytest.raises(ApprovalConflictError):
            store.decide_and_execute(
                p1.approval_id,
                ApprovalDecision(decision="approve"),
                supervisor,
                lambda tc, t_id: pytest.fail("Should not execute after reject"),
            )

        p2 = store.create_pending(self._refund_call("k2"), agent_user, RiskLevel.HIGH)
        store.decide_and_execute(
            p2.approval_id,
            ApprovalDecision(decision="approve"),
            supervisor,
            lambda tc, t_id: ToolResult(
                tool_name=tc.tool_name,
                success=True,
                risk_level=RiskLevel.HIGH,
                approval_status=ApprovalStatus.EXECUTED,
            ),
        )
        with pytest.raises(ApprovalConflictError):
            store.decide_and_execute(
                p2.approval_id,
                ApprovalDecision(decision="reject"),
                supervisor,
                lambda tc, t_id: pytest.fail("Should not reject after execution"),
            )

    def test_tampering_with_stored_tool_call_detected(self) -> None:
        engine = PolicyEngine()
        store = ApprovalStore(engine, prevent_self_approval=True)
        agent_user = _user("agent_1", AgentRole.FIELD_AGENT, "tenant_a")
        supervisor = _user("sup_1", AgentRole.SUPERVISOR, "tenant_a")

        pending = store.create_pending(self._refund_call("k_tamp"), agent_user, RiskLevel.HIGH)
        # Simulate tampering with stored tool_call arguments without updating digest
        tampered_call = self._refund_call("k_tamp").model_copy(
            update={
                "arguments": {
                    "order_id": "ord_1001",
                    "amount": "999.00",
                    "currency": "USD",
                    "reason": "Tampered",
                }
            }
        )
        store._approvals[("tenant_a", pending.approval_id)] = pending.model_copy(
            update={"tool_call": tampered_call}
        )

        with pytest.raises(ApprovalConflictError):
            store.decide_and_execute(
                pending.approval_id,
                ApprovalDecision(decision="approve"),
                supervisor,
                lambda tc, t_id: pytest.fail("Tampered call must never execute"),
            )

    def test_cross_tenant_approval_access_denied(self) -> None:
        engine = PolicyEngine()
        store = ApprovalStore(engine)
        agent_a = _user("agent_a", AgentRole.FIELD_AGENT, "tenant_a")
        sup_b = _user("sup_b", AgentRole.SUPERVISOR, "tenant_b")

        pending = store.create_pending(self._refund_call("k_ct"), agent_a, RiskLevel.HIGH)
        assert store.list_approvals(sup_b) == []

        with pytest.raises(ApprovalNotFoundError):
            store.get_approval(pending.approval_id, sup_b)
        with pytest.raises(ApprovalNotFoundError):
            store.decide_and_execute(
                pending.approval_id,
                ApprovalDecision(decision="approve"),
                sup_b,
                lambda tc, t_id: pytest.fail("Cross-tenant execution forbidden"),
            )
