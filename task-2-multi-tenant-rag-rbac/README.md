# Task 2: Enterprise Multi-Tenant RAG with RBAC

Enterprise-grade Retrieval-Augmented Generation (RAG) system with strict multi-tenant data isolation and Role-Based Access Control (RBAC).

This module currently implements **Phase 2: Security Foundation**.

---

## Security Architecture

Authorization is enforced across three independent boundaries:

1. **Tenant Boundary:** Every authenticated user belongs to exactly one `tenant_id` derived from verified JWT claims. Client-supplied `tenant_id` values in request bodies or parameters are rejected or denied. Cross-tenant access is strictly forbidden for all roles, including `tenant_admin`.
2. **Department Boundary:** Users may only access departments explicitly listed in their verified `departments` claim (except `tenant_admin`, who may access all departments within their own tenant). Access to `"general"` is never granted implicitly.
3. **Role Boundary:** Operations (`query`, `upload`, `delete`) are gated by the user's `UserRole`.

---

## Authentication Flow

1. A client presents an OAuth2 Bearer JWT in the `Authorization: Bearer <token>` header.
2. `get_current_user()` extracts the token via FastAPI's `OAuth2PasswordBearer` and delegates to `verify_access_token()`.
3. `verify_access_token()` checks the signing algorithm against an explicit allowlist (`RS256`, `RS384`, `RS512`, `ES256`, `HS256` in dev), verifies the cryptographic signature, validates `exp`, `iat`, `iss`, `aud`, and all required claim types, and returns an immutable `AuthContext`.
4. Missing or invalid tokens return HTTP `401 Unauthorized`; authenticated users lacking role, department, or tenant permissions return HTTP `403 Forbidden`.

---

## JWT Claim Structure

```json
{
  "sub": "usr_123",
  "email": "alice@acme.com",
  "tenant_id": "tenant_acme",
  "role": "dept_member",
  "departments": ["engineering", "security"],
  "iss": "datheon-rag-auth",
  "aud": "datheon-rag-api",
  "iat": 1734700000,
  "exp": 1734701800,
  "jti": "550e8400-e29b-41d4-a716-446655440000"
}
```

---

## RBAC Permission Matrix

| Role | Query | Upload | Delete |
|---|---|---|---|
| `viewer` | Authorized departments | No | No |
| `dept_member` | Authorized departments | Own authorized departments | No |
| `dept_admin` | Authorized departments | Own authorized departments | Own authorized departments |
| `tenant_admin` | All departments in own tenant | All departments in own tenant | All departments in own tenant |

---

## Environment Configuration

Copy `.env.example` to `.env` and populate values for local development (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

- **Development / Test:** Supports `HS256` (minimum 32-character `JWT_SECRET_KEY`) or `RS256` (`JWT_PRIVATE_KEY` / `JWT_PUBLIC_KEY`).
- **Staging / Production:** Requires an asymmetric algorithm (`RS256`, `RS384`, `RS512`, or `ES256`), `JWT_PUBLIC_KEY`, and a valid `GEMINI_API_KEY`.

---

## Windows Installation & Running Tests

From `task-2-multi-tenant-rag-rbac/`:

```powershell
# 1. Create and activate virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run the test suite
python -m pytest tests/ -v
```

If PowerShell execution policy blocks `Activate.ps1`, run commands directly with the virtual environment's Python executable:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
