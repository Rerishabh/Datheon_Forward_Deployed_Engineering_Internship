# Task 2: Enterprise Multi-Tenant RAG with RBAC

Enterprise-grade Retrieval-Augmented Generation (RAG) system with strict multi-tenant data isolation and Role-Based Access Control (RBAC).

This module implements:
- **Phase 2:** Security Foundation (`config.py`, `models.py`, `security.py`)
- **Phase 3:** Multi-Tenant Document Ingestion & Vector Pipeline (`chunking.py`, `embeddings.py`, `vector_store.py`, `ingestion.py`)
- **Phase 4:** RAG Generation, Citation Verification & FastAPI Service (`rag_service.py`, `main.py`)

---

## 1. Architecture Overview

```mermaid
flowchart LR
    Client["Client Request + Bearer JWT"] --> Auth["security.py (get_current_user)"]
    Auth -->|"AuthContext (tenant_id, role, departments)"| Ingest["ingestion.py (IngestionService)"]
    Ingest -->|"enforce_department_write(UPLOAD)"| Chunk["chunking.py (chunk_document)"]
    Chunk --> Embed["embeddings.py (EmbeddingProvider)"]
    Embed --> Store["vector_store.py (TenantVectorStore)"]
    Auth -->|"AuthContext"| Store
    Store -->|"Authorized SearchResult[]"| RAG["rag_service.py (RAGService)"]
    RAG -->|"Grounded Prompt"| LLM["LLMProvider (Local / Gemini)"]
    LLM -->|"Answer + [chunk_id]"| Verify["verify_citations()"]
```

Authorization is enforced across three independent boundaries:
1. **Tenant Boundary:** Every user belongs to one `tenant_id` from verified JWT claims.
2. **Department Boundary:** Non-admin users access only explicitly authorized departments; `"general"` is never implicitly granted.
3. **Role Boundary:** Operations (`query`, `upload`, `delete`) are gated by `UserRole`.

---

## 2. Document Ingestion Flow

1. Validate `DocumentIngestRequest` (`extra="forbid"`, reserved metadata keys rejected).
2. Derive `tenant_id` exclusively from `user.tenant_id`.
3. Normalize `department` using `normalize_department()` (`strip().lower()`).
4. Enforce `Action.UPLOAD` via `enforce_department_write()`.
5. Generate a deterministic, tenant-scoped `doc_id` (SHA-256 of `tenant_id`, `department`, `source_filename`, and `content`) for idempotent retries.
6. Split text into overlapping `DocumentChunk` items.
7. Generate embeddings via `EmbeddingProvider` and verify count/dimension.
8. Construct immutable `VectorRecord` instances and commit atomically via `TenantVectorStore.upsert_records()`.

---

## 3. Chunking Strategy

`chunk_document(doc_id, text, chunk_size=500, chunk_overlap=50)` in `src/chunking.py`:
- Prefers paragraph (`\n\n`), newline (`\n`), and whitespace boundaries before falling back to hard splits.
- Tracks exact character offsets (`char_start`, `char_end`) into the original `text` (`text[char_start:char_end] == chunk.text`).
- Generates deterministic chunk IDs (`<doc_id>::chunk_0000`, `<doc_id>::chunk_0001`, ...).

---

## 4. Embedding Provider Architecture

`src/embeddings.py` defines the `EmbeddingProvider` Protocol (`embed_texts(texts: list[str]) -> list[list[float]]`):
- **`DeterministicLocalEmbedder`:** Offline SHA-256 token + character-trigram feature hashing with L2 normalization. Requires no API key or network access; used in automated tests and local development.
- **`GeminiEmbeddingProvider`:** Lazy-initialized adapter for Google's Gemini embedding API (`text-embedding-004`). Reads `GEMINI_API_KEY` from `Settings` and validates returned dimensions. Requires the optional `google-genai` package when used live.

---

## 5. Vector Storage Design

`TenantVectorStore` in `src/vector_store.py` is an **in-memory development and testing implementation** designed behind a clean interface so a persistent vector database (e.g., pgvector, Qdrant, or Pinecone) can replace it in future phases without changing authorization logic.

- `upsert_records()` validates all records, checks `enforce_department_write(..., Action.UPLOAD)`, prevents cross-tenant `doc_id`/`chunk_id` collisions, and commits atomically (no partial writes).

---

## 6. Tenant Isolation Strategy

- Storage is partitioned by `(tenant_id, chunk_id)`.
- `search()` filters strictly by `record.tenant_id == user.tenant_id` **before** computing cosine similarity.
- Cross-tenant `doc_id` or `chunk_id` collisions are rejected with HTTP `409`.
- `tenant_admin` is strictly bounded to their own `user.tenant_id`.

---

## 7. Department Authorization Strategy

- All department names are normalized with `normalize_department()` (`strip().lower()`).
- For non-`tenant_admin` users, `search()` filters to `record.department in user.departments` **before** similarity scoring.
- Requesting an unauthorized `requested_department` raises HTTP `403` without broadening the search.

| Role | Query | Upload | Delete |
|---|---|---|---|
| `viewer` | Authorized departments | No | No |
| `dept_member` | Authorized departments | Own authorized departments | No |
| `dept_admin` | Authorized departments | Own authorized departments | Own authorized departments |
| `tenant_admin` | All departments in own tenant | All departments in own tenant | All departments in own tenant |

---

## 8. Secure Deletion Behavior

`delete_document(doc_id, user)` looks up chunks strictly within `user.tenant_id`:
- Returns HTTP `404` if not found in `user.tenant_id` (never discloses whether the document exists in another tenant).
- Enforces `Action.DELETE` against the document's department before removing all chunks and returning the deleted count.

---

## 9. Local Installation Instructions (Windows)

From `task-2-multi-tenant-rag-rbac/`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run directly via `.\.venv\Scripts\python.exe`.

---

## 10. Environment Configuration

Copy `.env.example` to `.env` for local development (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

- **Development / Test:** Supports `HS256` (>= 32-char `JWT_SECRET_KEY`) or `RS256`.
- **Staging / Production:** Requires asymmetric JWT (`RS256`/`RS384`/`RS512`/`ES256`), `JWT_PUBLIC_KEY`, and `GEMINI_API_KEY`.

---

## 11. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

All tests run completely offline using generated RSA keys and `DeterministicLocalEmbedder`.

---

## 12. Phase 4: RAG Pipeline, Citation Verification & FastAPI Endpoints

### RAG Retrieval & Generation Flow
1. `RAGService.answer_query()` validates query permissions and embeds the query.
2. `TenantVectorStore.search()` filters strictly by `user.tenant_id` and `user.departments` (unless `tenant_admin`) **before** cosine similarity scoring.
3. If no authorized chunks are retrieved, a safe no-context response is returned (`retrieved_count=0`, `citations=[]`) without calling the LLM.
4. Otherwise, the LLM generates an answer grounded in the retrieved chunks and cites `[chunk_id]`.
5. `verify_citations()` validates every `[chunk_id]` token exclusively against the current request's retrieved `SearchResult`s, rejecting fabricated, cross-tenant, unauthorized-department, or missing citations (`CitationVerificationError` -> HTTP `502`).

### FastAPI Endpoints (`src/main.py`)
- `GET /health` — Unauthenticated liveness check (`{"status": "ok"}`).
- `POST /auth/token` — **Development/test only** (`ENVIRONMENT` in `development`, `test`); returns HTTP `403` in `staging` and `production`. Production deployments must use an external trusted Identity Provider (IdP).
- `POST /documents/ingest` — Authenticated ingestion (`201 Created`). Tenant derived exclusively from `AuthContext`.
- `DELETE /documents/{doc_id}` — Authenticated deletion (`200 OK`, or `404` if not found in caller's tenant).
- `POST /query` — Authenticated RAG query with verified citations (`200 OK`, or `502` on citation/LLM failure).

### Running the FastAPI Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.main:app --reload --port 8000
```

### Example `curl` Commands (Local Development)
```bash
# 1. Obtain a dev token
TOKEN=$(curl -s -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","email":"u1@acme.com","tenant_id":"tenant_a","role":"dept_admin","departments":["engineering"]}' \
  | python -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# 2. Ingest a document
curl -X POST http://localhost:8000/documents/ingest \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"title":"Runbook","content":"Rotate JWT keys every 90 days.","department":"engineering"}'

# 3. Query
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"How often should JWT keys be rotated?","department":"engineering"}'
```

### Gemini vs. Local Deterministic Providers
- **Local Development / Tests:** `create_app()` defaults to `DeterministicLocalEmbedder` and `DeterministicLocalLLM` (offline, zero API keys required).
- **Live Gemini:** `GeminiEmbeddingProvider` and `GeminiLLMProvider` lazily initialize `google.genai.Client` using `Settings.GEMINI_API_KEY` (requires installing the optional `google-genai` package).

---

## 13. Known Limitations & Production Considerations

- `TenantVectorStore` is in-memory and non-persistent; data is lost on process restart (persistent vector DB integration is a future extension).
- `GeminiEmbeddingProvider` and `GeminiLLMProvider` require `google-genai` (optional live dependency) and a valid `GEMINI_API_KEY` at runtime.
- `POST /auth/token` is strictly for local dev/testing; production requires an external IdP with JWKS rotation and token revocation (`jti` blocklist).
- No rate limiting or audit-log persistence is wired at the FastAPI middleware layer yet.
