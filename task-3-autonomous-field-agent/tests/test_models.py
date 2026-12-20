"""Unit tests for Pydantic models, Decimal validation, ERP/CRM adapter, and idempotency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.config import Settings
from src.erp_crm import (
    BusinessRuleViolationError,
    DuplicateIdempotencyKeyError,
    EntityNotFoundError,
    InMemoryERPCRMClient,
)
from src.models import (
    ActionType,
    AgentRole,
    ApprovalRequest,
    ApprovalStatus,
    AuthContext,
    CreateCRMNoteArgs,
    CreatePurchaseOrderArgs,
    GetCustomerArgs,
    IssueRefundArgs,
    ListOpenOrdersArgs,
    RiskLevel,
    ToolCall,
    UpdateTicketStatusArgs,
)


class TestModelsValidation:
    """Validation tests for money, identifiers, idempotency, extra fields, and timestamps."""

    def test_negative_zero_and_float_amounts_rejected(self) -> None:
        for bad_amt in ("0", "-10.50", 12.34, "not-a-number"):
            with pytest.raises(ValidationError):
                IssueRefundArgs(
                    order_id="ord_1001",
                    amount=bad_amt,  # type: ignore[arg-type]
                    currency="USD",
                    reason="Damaged item",
                )

    def test_valid_decimal_amount_quantized(self) -> None:
        args = IssueRefundArgs(
            order_id="ord_1001",
            amount="125.5",  # type: ignore[arg-type]
            currency="usd",
            reason="Overcharge",
        )
        assert args.amount == Decimal("125.50")
        assert args.currency == "USD"

    def test_missing_idempotency_key_rejected_for_mutations(self) -> None:
        with pytest.raises(ValidationError):
            ToolCall(
                tool_name=ActionType.CREATE_CRM_NOTE,
                arguments={"customer_id": "cust_101", "note": "Follow up"},
            )
        with pytest.raises(ValidationError):
            ToolCall(
                tool_name=ActionType.ISSUE_REFUND,
                arguments={
                    "order_id": "ord_1001",
                    "amount": "50.00",
                    "currency": "USD",
                    "reason": "Defect",
                },
            )

    def test_unexpected_fields_and_tenant_override_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ToolCall(
                tool_name=ActionType.GET_CUSTOMER,
                arguments={"customer_id": "cust_101", "tenant_id": "tenant_b"},
            )
        with pytest.raises(ValidationError):
            AuthContext(
                user_id="u1",
                email="u1@acme.com",
                tenant_id="tenant_a",
                role=AgentRole.FIELD_AGENT,
                extra_field="bad",  # type: ignore[call-arg]
            )

    def test_naive_timestamp_rejected_and_utc_preserved(self) -> None:
        tc = ToolCall(
            tool_name=ActionType.GET_CUSTOMER,
            arguments={"customer_id": "cust_101"},
        )
        with pytest.raises(ValidationError):
            ApprovalRequest(
                approval_id="apr_1",
                tenant_id="tenant_a",
                requested_by="u1",
                tool_call=tc,
                tool_call_digest=tc.canonical_digest(),
                risk_level=RiskLevel.HIGH,
                status=ApprovalStatus.PENDING,
                created_at=datetime(2026, 1, 1, 12, 0, 0),  # naive
            )

        aware = ApprovalRequest(
            approval_id="apr_1",
            tenant_id="tenant_a",
            requested_by="u1",
            tool_call=tc,
            tool_call_digest=tc.canonical_digest(),
            risk_level=RiskLevel.HIGH,
            status=ApprovalStatus.PENDING,
            created_at=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        )
        assert aware.created_at.tzinfo == timezone.utc

    def test_settings_default_environment_is_production(self) -> None:
        with pytest.raises(ValidationError):
            # Fails closed when ENVIRONMENT defaults to production without JWT_PUBLIC_KEY
            Settings(_env_file=None)


class TestERPCRMAdapterSecurityAndIdempotency:
    """Tenant isolation, state transitions, refund cap, and idempotency tests."""

    def test_cross_tenant_customer_and_order_access_denied(self) -> None:
        client = InMemoryERPCRMClient()
        with pytest.raises(EntityNotFoundError):
            client.get_customer("tenant_a", GetCustomerArgs(customer_id="cust_201"))
        with pytest.raises(EntityNotFoundError):
            client.list_open_orders("tenant_a", ListOpenOrdersArgs(customer_id="cust_201"))

    def test_cross_tenant_mutation_denied(self) -> None:
        client = InMemoryERPCRMClient()
        with pytest.raises(EntityNotFoundError):
            client.issue_refund(
                "tenant_a",
                IssueRefundArgs(
                    order_id="ord_2001",
                    amount=Decimal("10.00"),
                    currency="USD",
                    reason="Test",
                ),
                idempotency_key="idem_cross_1",
            )

    def test_ticket_state_transitions_enforced(self) -> None:
        client = InMemoryERPCRMClient()
        res1 = client.update_ticket_status(
            "tenant_a",
            UpdateTicketStatusArgs(ticket_id="tkt_501", new_status="closed"),
            idempotency_key="idem_tkt_1",
        )
        assert res1["status"] == "closed"
        with pytest.raises(BusinessRuleViolationError):
            client.update_ticket_status(
                "tenant_a",
                UpdateTicketStatusArgs(ticket_id="tkt_501", new_status="open"),
                idempotency_key="idem_tkt_2",
            )

    def test_refund_exceeding_balance_rejected(self) -> None:
        client = InMemoryERPCRMClient()
        with pytest.raises(BusinessRuleViolationError):
            client.issue_refund(
                "tenant_a",
                IssueRefundArgs(
                    order_id="ord_1001",
                    amount=Decimal("5000.00"),
                    currency="USD",
                    reason="Too large",
                ),
                idempotency_key="idem_big_ref",
            )

    def test_duplicate_idempotency_keys_rejected_for_mutations(self) -> None:
        client = InMemoryERPCRMClient()
        # Duplicate refund
        client.issue_refund(
            "tenant_a",
            IssueRefundArgs(
                order_id="ord_1001",
                amount=Decimal("100.00"),
                currency="USD",
                reason="Partial",
            ),
            idempotency_key="idem_dup_ref",
        )
        with pytest.raises(DuplicateIdempotencyKeyError):
            client.issue_refund(
                "tenant_a",
                IssueRefundArgs(
                    order_id="ord_1001",
                    amount=Decimal("100.00"),
                    currency="USD",
                    reason="Partial",
                ),
                idempotency_key="idem_dup_ref",
            )

        # Duplicate PO
        client.create_purchase_order(
            "tenant_a",
            CreatePurchaseOrderArgs(
                vendor_id="vend_01",
                sku="sku_pump_01",
                quantity=2,
                unit_price=Decimal("50.00"),
            ),
            idempotency_key="idem_dup_po",
        )
        with pytest.raises(DuplicateIdempotencyKeyError):
            client.create_purchase_order(
                "tenant_a",
                CreatePurchaseOrderArgs(
                    vendor_id="vend_01",
                    sku="sku_pump_01",
                    quantity=2,
                    unit_price=Decimal("50.00"),
                ),
                idempotency_key="idem_dup_po",
            )

        # Duplicate CRM note
        client.create_crm_note(
            "tenant_a",
            CreateCRMNoteArgs(customer_id="cust_101", note="Note 1"),
            idempotency_key="idem_dup_note",
        )
        with pytest.raises(DuplicateIdempotencyKeyError):
            client.create_crm_note(
                "tenant_a",
                CreateCRMNoteArgs(customer_id="cust_101", note="Note 1"),
                idempotency_key="idem_dup_note",
            )

    def test_concurrent_duplicate_refund_allows_only_one(self) -> None:
        client = InMemoryERPCRMClient()
        args = IssueRefundArgs(
            order_id="ord_1001",
            amount=Decimal("50.00"),
            currency="USD",
            reason="Concurrent test",
        )

        def _try_refund(_: int) -> str:
            try:
                client.issue_refund("tenant_a", args, idempotency_key="idem_race_1")
                return "ok"
            except DuplicateIdempotencyKeyError:
                return "dup"

        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(_try_refund, range(6)))

        assert outcomes.count("ok") == 1
        assert outcomes.count("dup") == 5

    def test_same_idempotency_key_isolated_across_tenants(self) -> None:
        client = InMemoryERPCRMClient()
        shared_key = "shared_idem_key_001"

        res_a = client.issue_refund(
            "tenant_a",
            IssueRefundArgs(
                order_id="ord_1001",
                amount=Decimal("100.00"),
                currency="USD",
                reason="Tenant A refund",
            ),
            idempotency_key=shared_key,
        )
        res_b = client.issue_refund(
            "tenant_b",
            IssueRefundArgs(
                order_id="ord_2001",
                amount=Decimal("200.00"),
                currency="USD",
                reason="Tenant B refund",
            ),
            idempotency_key=shared_key,
        )
        assert res_a["remaining_refundable_balance"] == "1100.00"
        assert res_b["remaining_refundable_balance"] == "600.00"

        # Duplicate within Tenant A using the same key is rejected
        with pytest.raises(DuplicateIdempotencyKeyError):
            client.issue_refund(
                "tenant_a",
                IssueRefundArgs(
                    order_id="ord_1001",
                    amount=Decimal("100.00"),
                    currency="USD",
                    reason="Tenant A duplicate",
                ),
                idempotency_key=shared_key,
            )

        # Tenant B's order balance remains unaffected by Tenant A's duplicate attempt
        orders_b = client.list_open_orders(
            "tenant_b", ListOpenOrdersArgs(customer_id="cust_201")
        )
        assert orders_b["orders"][0]["refundable_balance"] == "600.00"
