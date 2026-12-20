"""Tenant-isolated ERP/CRM adapter Protocol and deterministic in-memory client."""

from __future__ import annotations

import threading
import uuid
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

from src.models import (
    CheckInventoryArgs,
    CreateCRMNoteArgs,
    CreatePurchaseOrderArgs,
    GetCustomerArgs,
    IssueRefundArgs,
    ListOpenOrdersArgs,
    UpdateCreditLimitArgs,
    UpdateTicketStatusArgs,
)


class ERPCRMError(Exception):
    """Base exception for ERP/CRM adapter errors."""


class EntityNotFoundError(ERPCRMError):
    """Raised when an entity does not exist within the caller's tenant."""


class DuplicateIdempotencyKeyError(ERPCRMError):
    """Raised when a mutating operation reuses an already-processed idempotency key."""


class BusinessRuleViolationError(ERPCRMError):
    """Raised when a state transition or financial invariant is violated."""


@runtime_checkable
class ERPCRMClient(Protocol):
    """Protocol for tenant-scoped ERP/CRM operations."""

    def get_customer(self, tenant_id: str, args: GetCustomerArgs) -> dict[str, Any]: ...
    def list_open_orders(self, tenant_id: str, args: ListOpenOrdersArgs) -> dict[str, Any]: ...
    def check_inventory(self, tenant_id: str, args: CheckInventoryArgs) -> dict[str, Any]: ...
    def create_crm_note(self, tenant_id: str, args: CreateCRMNoteArgs, idempotency_key: str) -> dict[str, Any]: ...
    def update_ticket_status(self, tenant_id: str, args: UpdateTicketStatusArgs, idempotency_key: str) -> dict[str, Any]: ...
    def issue_refund(self, tenant_id: str, args: IssueRefundArgs, idempotency_key: str) -> dict[str, Any]: ...
    def create_purchase_order(self, tenant_id: str, args: CreatePurchaseOrderArgs, idempotency_key: str) -> dict[str, Any]: ...
    def update_credit_limit(self, tenant_id: str, args: UpdateCreditLimitArgs, idempotency_key: str) -> dict[str, Any]: ...


_ALLOWED_TICKET_TRANSITIONS: dict[str, frozenset[str]] = {
    "open": frozenset({"in_progress", "resolved", "closed"}),
    "in_progress": frozenset({"resolved", "closed"}),
    "resolved": frozenset({"closed", "in_progress"}),
    "closed": frozenset(),
}


class InMemoryERPCRMClient:
    """Thread-safe, deterministic, tenant-isolated in-memory ERP/CRM adapter."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._processed_keys: set[tuple[str, str]] = set()
        self._notes: dict[tuple[str, str], dict[str, Any]] = {}
        self._purchase_orders: dict[tuple[str, str], dict[str, Any]] = {}

        # Deterministic multi-tenant seed data
        self._customers: dict[tuple[str, str], dict[str, Any]] = {
            ("tenant_a", "cust_101"): {
                "customer_id": "cust_101",
                "name": "Acme Manufacturing",
                "tier": "enterprise",
                "credit_limit": Decimal("10000.00"),
                "currency": "USD",
            },
            ("tenant_b", "cust_201"): {
                "customer_id": "cust_201",
                "name": "Beta Logistics",
                "tier": "standard",
                "credit_limit": Decimal("5000.00"),
                "currency": "USD",
            },
        }
        self._orders: dict[tuple[str, str], dict[str, Any]] = {
            ("tenant_a", "ord_1001"): {
                "order_id": "ord_1001",
                "customer_id": "cust_101",
                "status": "open",
                "total": Decimal("1200.00"),
                "refundable_balance": Decimal("1200.00"),
                "currency": "USD",
            },
            ("tenant_b", "ord_2001"): {
                "order_id": "ord_2001",
                "customer_id": "cust_201",
                "status": "open",
                "total": Decimal("800.00"),
                "refundable_balance": Decimal("800.00"),
                "currency": "USD",
            },
        }
        self._inventory: dict[tuple[str, str], dict[str, Any]] = {
            ("tenant_a", "sku_pump_01"): {
                "sku": "sku_pump_01",
                "quantity_available": 42,
                "warehouse": "us-east-1",
            },
            ("tenant_b", "sku_valve_09"): {
                "sku": "sku_valve_09",
                "quantity_available": 15,
                "warehouse": "eu-west-1",
            },
        }
        self._tickets: dict[tuple[str, str], dict[str, Any]] = {
            ("tenant_a", "tkt_501"): {
                "ticket_id": "tkt_501",
                "customer_id": "cust_101",
                "status": "open",
            },
            ("tenant_b", "tkt_601"): {
                "ticket_id": "tkt_601",
                "customer_id": "cust_201",
                "status": "open",
            },
        }
        self._vendors: dict[tuple[str, str], dict[str, Any]] = {
            ("tenant_a", "vend_01"): {"vendor_id": "vend_01", "name": "Apex Parts"},
            ("tenant_b", "vend_02"): {"vendor_id": "vend_02", "name": "Nordic Supply"},
        }

    def _claim_idempotency_key(self, tenant_id: str, idempotency_key: str) -> None:
        key = (tenant_id, idempotency_key)
        if key in self._processed_keys:
            raise DuplicateIdempotencyKeyError(
                f"Idempotency key '{idempotency_key}' has already been processed."
            )
        self._processed_keys.add(key)

    def get_customer(self, tenant_id: str, args: GetCustomerArgs) -> dict[str, Any]:
        with self._lock:
            rec = self._customers.get((tenant_id, args.customer_id))
            if rec is None:
                raise EntityNotFoundError(f"Customer '{args.customer_id}' not found.")
            return {
                "customer_id": rec["customer_id"],
                "name": rec["name"],
                "tier": rec["tier"],
                "credit_limit": str(rec["credit_limit"]),
                "currency": rec["currency"],
            }

    def list_open_orders(
        self, tenant_id: str, args: ListOpenOrdersArgs
    ) -> dict[str, Any]:
        with self._lock:
            if args.customer_id is not None and (tenant_id, args.customer_id) not in self._customers:
                raise EntityNotFoundError(f"Customer '{args.customer_id}' not found.")
            orders = []
            for (t_id, _), ord_rec in self._orders.items():
                if t_id != tenant_id or ord_rec["status"] != "open":
                    continue
                if args.customer_id is not None and ord_rec["customer_id"] != args.customer_id:
                    continue
                orders.append(
                    {
                        "order_id": ord_rec["order_id"],
                        "customer_id": ord_rec["customer_id"],
                        "status": ord_rec["status"],
                        "total": str(ord_rec["total"]),
                        "refundable_balance": str(ord_rec["refundable_balance"]),
                        "currency": ord_rec["currency"],
                    }
                )
            return {"orders": orders}

    def check_inventory(
        self, tenant_id: str, args: CheckInventoryArgs
    ) -> dict[str, Any]:
        with self._lock:
            rec = self._inventory.get((tenant_id, args.sku))
            if rec is None:
                raise EntityNotFoundError(f"SKU '{args.sku}' not found.")
            return dict(rec)

    def create_crm_note(
        self, tenant_id: str, args: CreateCRMNoteArgs, idempotency_key: str
    ) -> dict[str, Any]:
        with self._lock:
            if (tenant_id, args.customer_id) not in self._customers:
                raise EntityNotFoundError(f"Customer '{args.customer_id}' not found.")
            self._claim_idempotency_key(tenant_id, idempotency_key)
            note_id = f"note_{uuid.uuid4().hex[:12]}"
            record = {
                "note_id": note_id,
                "customer_id": args.customer_id,
                "note": args.note,
            }
            self._notes[(tenant_id, note_id)] = record
            return dict(record)

    def update_ticket_status(
        self, tenant_id: str, args: UpdateTicketStatusArgs, idempotency_key: str
    ) -> dict[str, Any]:
        with self._lock:
            ticket = self._tickets.get((tenant_id, args.ticket_id))
            if ticket is None:
                raise EntityNotFoundError(f"Ticket '{args.ticket_id}' not found.")
            current_status = ticket["status"]
            if args.new_status not in _ALLOWED_TICKET_TRANSITIONS.get(
                current_status, frozenset()
            ):
                raise BusinessRuleViolationError(
                    f"Invalid ticket transition from '{current_status}' to '{args.new_status}'."
                )
            self._claim_idempotency_key(tenant_id, idempotency_key)
            ticket["status"] = args.new_status
            return dict(ticket)

    def issue_refund(
        self, tenant_id: str, args: IssueRefundArgs, idempotency_key: str
    ) -> dict[str, Any]:
        with self._lock:
            order = self._orders.get((tenant_id, args.order_id))
            if order is None:
                raise EntityNotFoundError(f"Order '{args.order_id}' not found.")
            if order["currency"] != args.currency:
                raise BusinessRuleViolationError("Currency mismatch on refund.")
            if args.amount > order["refundable_balance"]:
                raise BusinessRuleViolationError(
                    "Refund amount exceeds eligible refundable balance."
                )
            self._claim_idempotency_key(tenant_id, idempotency_key)
            order["refundable_balance"] = (
                order["refundable_balance"] - args.amount
            ).quantize(Decimal("0.01"))
            return {
                "order_id": args.order_id,
                "refunded_amount": str(args.amount),
                "remaining_refundable_balance": str(order["refundable_balance"]),
                "currency": args.currency,
            }

    def create_purchase_order(
        self, tenant_id: str, args: CreatePurchaseOrderArgs, idempotency_key: str
    ) -> dict[str, Any]:
        with self._lock:
            if (tenant_id, args.vendor_id) not in self._vendors:
                raise EntityNotFoundError(f"Vendor '{args.vendor_id}' not found.")
            if (tenant_id, args.sku) not in self._inventory:
                raise EntityNotFoundError(f"SKU '{args.sku}' not found.")
            self._claim_idempotency_key(tenant_id, idempotency_key)
            po_id = f"po_{uuid.uuid4().hex[:12]}"
            total = (args.unit_price * Decimal(args.quantity)).quantize(Decimal("0.01"))
            record = {
                "po_id": po_id,
                "vendor_id": args.vendor_id,
                "sku": args.sku,
                "quantity": args.quantity,
                "unit_price": str(args.unit_price),
                "total": str(total),
                "currency": args.currency,
            }
            self._purchase_orders[(tenant_id, po_id)] = record
            return dict(record)

    def update_credit_limit(
        self, tenant_id: str, args: UpdateCreditLimitArgs, idempotency_key: str
    ) -> dict[str, Any]:
        with self._lock:
            customer = self._customers.get((tenant_id, args.customer_id))
            if customer is None:
                raise EntityNotFoundError(f"Customer '{args.customer_id}' not found.")
            if customer["currency"] != args.currency:
                raise BusinessRuleViolationError("Currency mismatch on credit limit update.")
            self._claim_idempotency_key(tenant_id, idempotency_key)
            customer["credit_limit"] = args.new_limit
            return {
                "customer_id": args.customer_id,
                "new_credit_limit": str(customer["credit_limit"]),
                "currency": args.currency,
            }
