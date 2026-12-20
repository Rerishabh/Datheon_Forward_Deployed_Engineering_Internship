# Datheon Academy Forward Deployed Engineering Internship — Batch 01

Submission repository for **Batch 01 (SRM University-AP)** of the Datheon Academy Forward Deployed Engineering Internship, implementing two enterprise AI engineering systems with strict security boundaries, deterministic policy enforcement, and offline-verifiable test suites:

1. **[Enterprise Multi-Tenant RAG with Role-Based Access Control](task-2-multi-tenant-rag-rbac/)** (`task-2-multi-tenant-rag-rbac/`)
2. **[Autonomous Field Agent for Enterprise ERP/CRM Tool Orchestration](task-3-autonomous-field-agent/)** (`task-3-autonomous-field-agent/`)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168.3-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-2.14.4-E92063?logo=pydantic&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-9.2.0-0A9EDC?logo=pytest&logoColor=white)
![JWT](https://img.shields.io/badge/Auth-PyJWT%20RS256%2FHS256-000000?logo=jsonwebtokens&logoColor=white)
![Gemini API](https://img.shields.io/badge/LLM-Gemini%20API%20(Optional)-4285F4?logo=googlegemini&logoColor=white)
![REST API](https://img.shields.io/badge/Interface-REST%20API-4B5563)
![Git](https://img.shields.io/badge/VCS-Git-F05032?logo=git&logoColor=white)

---

## Project Overview

| Project | Directory | Key Capabilities | Verified Tests |
|---|---|---|---|
| **[Enterprise Multi-Tenant RAG with RBAC](task-2-multi-tenant-rag-rbac/)** | [`task-2-multi-tenant-rag-rbac/`](task-2-multi-tenant-rag-rbac/) | JWT authentication (`RS256`/`HS256`), role & department RBAC, tenant-isolated chunking & ingestion, pre-scoring tenant-filtered vector search, grounded RAG generation, strict `[chunk_id]` citation verification, FastAPI endpoints, offline deterministic testing | **101 / 101** |
| **[Autonomous Field Agent for ERP/CRM](task-3-autonomous-field-agent/)** | [`task-3-autonomous-field-agent/`](task-3-autonomous-field-agent/) | Deterministic policy engine (`LOW`/`MEDIUM`/`HIGH` + financial thresholds), typed ERP/CRM tool execution (`Decimal` money), human-in-the-loop approval workflow with tamper detection, tenant isolation, idempotent mutations, redacted audit logging, FastAPI endpoints, offline deterministic testing | **32 / 32** |

---

## Architecture

### Task 2: Enterprise Multi-Tenant RAG with RBAC

```text
Authentication → Authorization → Document Ingestion → Chunking → Embeddings
  → Tenant-Filtered Vector Search → RAG Generation → Citation Verification → Response
```

- **Trusted Authority vs. Untrusted LLM:** Tenant and department boundaries are enforced deterministically by `security.py` and `TenantVectorStore` **before** similarity scoring. The LLM receives only pre-authorized chunks, and `verify_citations()` rejects any fabricated, cross-tenant, unauthorized-department, or missing `[chunk_id]` citations (HTTP `502`).

### Task 3: Autonomous Field Agent for ERP/CRM Tool Orchestration

```text
Authenticated Request → Planner → Tool Validation → Policy Engine
  → Execution or Approval Queue → ERP/CRM Adapter → Audit Log
```

- **Deterministic Policy vs. LLM Proposals:** The `Planner` (local deterministic or optional Gemini) can only propose structured JSON tool calls; it has zero direct access to `ERPCRMClient`. Every proposal is validated against strict Pydantic schemas (`extra="forbid"`, no `tenant_id` override) and evaluated by the deterministic `PolicyEngine`. High-impact financial actions always pause in `ApprovalStore` until a `supervisor` or `tenant_admin` approves, at which point the stored `ToolCall` digest is verified and policy-revalidated before execution.

---

## Security Design

- **Tenant Isolation:** `tenant_id` is derived exclusively from verified JWT claims (`AuthContext`). Both `TenantVectorStore` and `InMemoryERPCRMClient` / `ApprovalStore` / `AuditLogger` partition data by `tenant_id`. Cross-tenant document or approval lookups return HTTP `404` without disclosing existence.
- **JWT Authentication:** `PyJWT[crypto]` validates signatures, `exp`, `iat`, `iss`, `aud`, required claims, and an explicit algorithm allowlist (`RS256`, `RS384`, `RS512`, `ES256`, `HS256` in dev/test). Missing/invalid tokens return HTTP `401`.
- **Role & Department Authorization:**
  - **Task 2:** `viewer`, `dept_member`, `dept_admin`, `tenant_admin` with normalized (`strip().lower()`) department checks and no implicit access to `general`.
  - **Task 3:** `viewer`, `field_agent`, `supervisor`, `tenant_admin` with role-gated mutations and supervisor/admin-only approval decisions.
- **Fail-Closed Defaults:** Both projects default `ENVIRONMENT` to `"production"` and `JWT_ALGORITHM` to `"RS256"`. Dev-only `POST /auth/token` endpoints return HTTP `403` in `staging` and `production`.
- **Input Validation & Monetary Precision:** `extra="forbid"` rejects unexpected fields and client-supplied `tenant_id` overrides; Task 3 uses `Decimal` (never `float`) for all monetary amounts.
- **Idempotency:** Task 2 uses tenant- and department-scoped SHA-256 document IDs for idempotent retries; Task 3 requires `idempotency_key` for every mutating tool call and deduplicates atomically under `threading.RLock()`.
- **Human Approval & Tamper Detection:** Task 3 stores a canonical SHA-256 `tool_call_digest` on `ApprovalRequest`, blocks self-approval (`PREVENT_SELF_APPROVAL=true`), and blocks terminal-state re-approvals.
- **Citation Verification & Audit Redaction:** Task 2 rejects ungrounded/fabricated citations; Task 3 records every decision and outcome in an append-only `AuditLogger` with recursive redaction of secrets, passwords, API keys, and bearer/JWT tokens.

> **Disclaimer:** Neither project is claimed to be production-ready as-is; both use in-memory stores and dev/test conveniences documented under [Limitations and Future Improvements](#limitations-and-future-improvements).

---

## Technology Stack

- **Language:** Python 3.11+ (verified on Python 3.14.2)
- **Web Framework:** FastAPI, REST API
- **Validation & Settings:** Pydantic v2, `pydantic-settings`
- **Authentication:** `PyJWT[crypto]` (`cryptography`)
- **LLM Integration (Optional):** Google Gemini API (`google-genai`, lazy-loaded; offline deterministic providers used by default)
- **Testing & VCS:** Pytest, `httpx` (`TestClient`), Git

---

## Repository Structure

```text
Datheon_Forward_Deployed_Engineering_Internship/
├── .gitignore
├── README.md
├── task-2-multi-tenant-rag-rbac/
│   ├── .env.example
│   ├── README.md
│   ├── requirements.txt
│   ├── src/          # config, models, security, chunking, embeddings, vector_store, ingestion, rag_service, main
│   └── tests/        # test_models, test_security, test_chunking, test_vector_store, test_ingestion, test_rag_service, test_api
└── task-3-autonomous-field-agent/
    ├── .env.example
    ├── README.md
    ├── requirements.txt
    ├── src/          # config, models, security, erp_crm, approvals, audit, agent, main
    └── tests/        # test_models, test_approvals, test_agent, test_api
```

---

## Setup and Testing Instructions (Windows PowerShell)

Each task maintains its own isolated `.venv` virtual environment (excluded from Git via `.gitignore`).

### Task 2: Enterprise Multi-Tenant RAG with RBAC

```powershell
cd task-2-multi-tenant-rag-rbac
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/ -v
```

### Task 3: Autonomous Field Agent for ERP/CRM Tool Orchestration

```powershell
cd task-3-autonomous-field-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/ -v
```

*(If PowerShell execution policy blocks `Activate.ps1`, invoke `.\.venv\Scripts\python.exe -m pytest tests/ -v` directly. All tests run completely offline without Gemini credentials.)*

---

## API Documentation

### Task 2 Endpoints (`task-2-multi-tenant-rag-rbac/src/main.py`)
- `GET /health` — Liveness check (`{"status": "ok"}`).
- `POST /auth/token` — Dev/test-only JWT issuer (HTTP `403` in `staging`/`production`).
- `POST /documents/ingest` — Authenticated document chunking, embedding, and atomic tenant-isolated upsert (`201`).
- `DELETE /documents/{doc_id}` — Authenticated deletion scoped to caller's tenant (`200` / `404` / `403`).
- `POST /query` — Authenticated RAG retrieval, grounded generation, and strict citation verification (`200` / `502`).

Start Task 2 locally (from `task-2-multi-tenant-rag-rbac/`):
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.main:app --reload --port 8000
```

### Task 3 Endpoints (`task-3-autonomous-field-agent/src/main.py`)
- `GET /health` — Liveness check (`{"status": "ok"}`).
- `POST /auth/token` — Dev/test-only JWT issuer (HTTP `403` in `staging`/`production`).
- `POST /agent/run` — Authenticated agent planning, schema validation, policy evaluation, execution, or approval queueing.
- `GET /approvals` — Tenant-scoped list of approval requests.
- `POST /approvals/{approval_id}/decision` — Approve or reject pending high-impact actions (`supervisor` / `tenant_admin`).
- `GET /audit` — Tenant-scoped, redacted audit trail (`supervisor` / `tenant_admin`).

Start Task 3 locally (from `task-3-autonomous-field-agent/`):
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.main:app --reload --port 8001
```

---

## Limitations and Future Improvements

- **In-Memory Storage:** Task 2's `TenantVectorStore` and Task 3's `InMemoryERPCRMClient`, `ApprovalStore`, and `AuditLogger` are in-memory development implementations; production requires persistent vector databases, transactional ERP/CRM connectors, and durable audit sinks.
- **Development Token Issuance:** `POST /auth/token` is strictly for local dev/testing; production requires an external Identity Provider (IdP) with JWKS key rotation and `jti` token revocation.
- **Optional Gemini Integration:** Live `GeminiEmbeddingProvider`, `GeminiLLMProvider`, and `GeminiPlanner` require installing `google-genai` and supplying a valid `GEMINI_API_KEY`.
- **Production Hardening:** Rate limiting, centralized metrics/monitoring, and distributed locking are future extensions.

---

## Submission Summary

- **Selected Tasks:**
  - [Task 2: Enterprise Multi-Tenant RAG with Role-Based Access Control](task-2-multi-tenant-rag-rbac/) — **101 / 101** tests passing
  - [Task 3: Autonomous Field Agent for Enterprise ERP/CRM Tool Orchestration](task-3-autonomous-field-agent/) — **32 / 32** tests passing
- **Combined Verified Test Count:** **133 / 133** passing offline
- **Program:** Datheon Academy Forward Deployed Engineering Internship, Batch 01 (SRM University-AP)

Both systems are cleanly modularized, independently tested, and security-audited to demonstrate enterprise-grade isolation, deterministic policy enforcement, and verifiable AI behavior.
