# Task 3: Autonomous Field Agent for ERP/CRM Tool Orchestration

Security and execution foundation for an autonomous enterprise field agent that proposes ERP/CRM tool calls, validates them through deterministic policy rules, executes permitted operations, and requires human approval for high-impact actions.

> **Note:** The ERP/CRM adapter (`InMemoryERPCRMClient`) is a deterministic, in-memory development/testing implementation, not a live enterprise ERP/CRM integration.

---

## 1. Architecture & Module Responsibilities

```mermaid
flowchart LR
    Client["Client + Bearer JWT"] --> API["main.py (FastAPI)"]
    API -->|"AuthContext"| Agent["agent.py (AgentService)"]
    Agent -->|"propose_actions()"| Planner["Planner (Local / Gemini)"]
    Agent -->|"ToolCall"| Policy["approvals.py (PolicyEngine)"]
    Policy -->|"LOW / MEDIUM allow"| Exec["agent.py (ToolExecutor)"]
    Policy -->|"HIGH requires_approval"| Store["approvals.py (ApprovalStore)"]
    Exec --> ERP["erp_crm.py (ERPCRMClient)"]
    Agent --> Audit["audit.py (AuditLogger)"]
    Store -->|"Approved ToolCall"| Exec
```

- `src/config.py`: `pydantic-settings` configuration (`ENVIRONMENT` defaults to `"production"`).
- `src/models.py`: Strict Pydantic models, `Decimal` monetary types, UTC timestamps, and `ToolCall` SHA-256 canonical digests.
- `src/security.py`: JWT verification (`PyJWT[crypto]`), `get_current_user()`, and `require_roles()`.
- `src/erp_crm.py`: `ERPCRMClient` Protocol and thread-safe, tenant-isolated `InMemoryERPCRMClient`.
- `src/approvals.py`: Deterministic `PolicyEngine` and tamper-evident `ApprovalStore`.
- `src/audit.py`: Append-only `AuditLogger` with recursive secret/JWT redaction.
- `src/agent.py`: `Planner` Protocol, `DeterministicLocalPlanner`, lazy `GeminiPlanner`, `ToolExecutor`, and `AgentService`.
- `src/main.py`: FastAPI application factory (`create_app()`).

---

## 2. Tool Allowlist & Risk Classifications

| Tool | Risk Level | Mutating | Required Role(s) |
|---|---|---|---|
| `get_customer` | `LOW` | No | All authenticated roles |
| `list_open_orders` | `LOW` | No | All authenticated roles |
| `check_inventory` | `LOW` | No | All authenticated roles |
| `create_crm_note` | `MEDIUM` | Yes | `field_agent`, `supervisor`, `tenant_admin` |
| `update_ticket_status` | `MEDIUM` | Yes | `field_agent`, `supervisor`, `tenant_admin` |
| `issue_refund` | `HIGH` | Yes | Proposed by writers; **always requires approval** |
| `create_purchase_order` | `HIGH` | Yes | Proposed by writers; **always requires approval** |
| `update_credit_limit` | `HIGH` | Yes | Proposed by writers; **always requires approval** |

---

## 3. Policy Enforcement & Human Approval Lifecycle

- **PolicyEngine:** Evaluates every `ToolCall` deterministically. Unknown tools and unauthorized roles are denied. Financial amounts exceeding `APPROVAL_FINANCIAL_THRESHOLD` escalate to `HIGH` risk.
- **ApprovalStore:** Stores `PENDING` requests with a canonical SHA-256 `tool_call_digest`. Only `supervisor` or `tenant_admin` in the same tenant can approve/reject (`PREVENT_SELF_APPROVAL=true` blocks self-approval). Before execution, `ApprovalStore` verifies the digest and revalidates the stored `ToolCall` through `PolicyEngine`.

---

## 4. Tenant Isolation, Idempotency & Audit Logging

- **Tenant Isolation:** `tenant_id` is derived exclusively from verified JWT claims (`AuthContext`). `InMemoryERPCRMClient`, `ApprovalStore`, and `AuditLogger` partition all records by `tenant_id`.
- **Idempotency:** Every mutating `ToolCall` requires an `idempotency_key`. Duplicate keys within a tenant are rejected (`DuplicateIdempotencyKeyError`).
- **Audit Logging:** Every decision, denial, approval, and execution outcome is recorded in an append-only log with recursive redaction of `password`, `secret`, `token`, `jwt`, `api_key`, `authorization`, and bearer/JWT strings.

---

## 5. API Endpoints

- `GET /health` — Unauthenticated health check (`{"status": "ok"}`).
- `POST /auth/token` — Dev/test-only JWT issuer (returns HTTP `403` in `staging`/`production`).
- `POST /agent/run` — Propose, validate, policy-check, and execute/queue tool calls.
- `GET /approvals` — List approval requests for the caller's tenant.
- `POST /approvals/{approval_id}/decision` — Approve or reject a pending request (`supervisor` / `tenant_admin`).
- `GET /audit` — Retrieve tenant-scoped redacted audit events (`supervisor` / `tenant_admin`).

### Example Request & Response (`POST /agent/run`)
```json
// Request
{
  "prompt": "Issue refund for ord_1001 amount 75.00"
}

// Response
{
  "correlation_id": "corr_a1b2c3d4e5f6",
  "results": [
    {
      "tool_name": "issue_refund",
      "success": false,
      "risk_level": "HIGH",
      "approval_status": "PENDING",
      "approval_id": "apr_0123456789abcdef",
      "idempotency_key": "idem_ref_1234567890",
      "data": {"approval_id": "apr_0123456789abcdef"},
      "error": null
    }
  ],
  "status": "completed"
}
```

---

## 6. Local Setup & Running Tests (Windows)

From `task-3-autonomous-field-agent/`:

```powershell
# 1. Create and activate isolated virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run the complete offline test suite
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 7. Security Limitations & Future Production Requirements

- `InMemoryERPCRMClient`, `ApprovalStore`, and `AuditLogger` are in-memory and non-persistent; production requires transactional database storage and durable audit sinks.
- `POST /auth/token` is strictly for local dev/testing; production requires an external IdP with JWKS rotation and token revocation.
- Live Gemini planning (`GeminiPlanner`) requires installing `google-genai` and configuring `GEMINI_API_KEY`.
