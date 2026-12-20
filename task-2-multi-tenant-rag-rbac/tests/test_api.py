"""FastAPI endpoint, authentication, RBAC, tenant-isolation, and E2E API tests."""

from __future__ import annotations

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from src.config import Settings
from src.embeddings import DeterministicLocalEmbedder
from src.main import create_app
from src.models import UserRole
from src.rag_service import DeterministicLocalLLM
from src.security import create_access_token
from src.vector_store import SearchResult, TenantVectorStore


def _generate_rsa_keypair() -> tuple[str, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    return private_pem, public_pem


@pytest.fixture(scope="module")
def api_rsa_keys() -> tuple[str, str]:
    return _generate_rsa_keypair()


@pytest.fixture
def dev_settings(api_rsa_keys: tuple[str, str]) -> Settings:
    priv, pub = api_rsa_keys
    return Settings(
        _env_file=None,
        ENVIRONMENT="test",
        JWT_ALGORITHM="RS256",
        JWT_PRIVATE_KEY=priv,
        JWT_PUBLIC_KEY=pub,
        JWT_ISSUER="test-issuer",
        JWT_AUDIENCE="test-audience",
    )


@pytest.fixture
def api_client(dev_settings: Settings) -> TestClient:
    app = create_app(
        settings=dev_settings,
        embedder=DeterministicLocalEmbedder(dimension=64),
        vector_store=TenantVectorStore(embedding_dim=64),
        llm_provider=DeterministicLocalLLM(),
    )
    return TestClient(app)


def _mint_token(
    client: TestClient,
    user_id: str,
    tenant_id: str,
    role: UserRole,
    departments: list[str],
) -> str:
    resp = client.post(
        "/auth/token",
        json={
            "user_id": user_id,
            "email": f"{user_id}@{tenant_id}.com",
            "tenant_id": tenant_id,
            "role": role.value,
            "departments": departments,
        },
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


class TestHealthAndTokenEndpoint:
    """Tests for /health and environment-restricted /auth/token."""

    def test_health_endpoint(self, api_client: TestClient) -> None:
        resp = api_client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    @pytest.mark.parametrize("env", ["staging", "production"])
    def test_token_endpoint_disabled_in_staging_and_production(
        self, env: str, api_rsa_keys: tuple[str, str]
    ) -> None:
        priv, pub = api_rsa_keys
        prod_settings = Settings(
            _env_file=None,
            ENVIRONMENT=env,  # type: ignore[arg-type]
            JWT_ALGORITHM="RS256",
            JWT_PRIVATE_KEY=priv,
            JWT_PUBLIC_KEY=pub,
            GEMINI_API_KEY="valid-non-placeholder-gemini-key",
        )
        app = create_app(settings=prod_settings)
        client = TestClient(app)
        resp = client.post(
            "/auth/token",
            json={
                "user_id": "u1",
                "email": "u1@acme.com",
                "tenant_id": "tenant_a",
                "role": "viewer",
                "departments": ["engineering"],
            },
        )
        assert resp.status_code == 403

    def test_default_environment_is_production_and_disables_token_endpoint(
        self, api_rsa_keys: tuple[str, str]
    ) -> None:
        priv, pub = api_rsa_keys
        default_env_settings = Settings(
            _env_file=None,
            JWT_ALGORITHM="RS256",
            JWT_PRIVATE_KEY=priv,
            JWT_PUBLIC_KEY=pub,
            GEMINI_API_KEY="valid-non-placeholder-gemini-key",
        )
        assert default_env_settings.ENVIRONMENT == "production"
        app = create_app(settings=default_env_settings)
        client = TestClient(app)
        resp = client.post(
            "/auth/token",
            json={
                "user_id": "u1",
                "email": "u1@acme.com",
                "tenant_id": "tenant_a",
                "role": "viewer",
                "departments": ["engineering"],
            },
        )
        assert resp.status_code == 403

    def test_missing_or_invalid_env_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("JWT_PUBLIC_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        from src.config import clear_settings_cache

        clear_settings_cache()
        app = create_app()
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(
            "/auth/token",
            json={
                "user_id": "u1",
                "email": "u1@acme.com",
                "tenant_id": "tenant_a",
                "role": "viewer",
                "departments": [],
            },
        )
        assert resp.status_code in (403, 500)
        clear_settings_cache()


class TestAPIAuthAndRBAC:
    """Authentication (401) and RBAC (403) tests across all protected endpoints."""

    def test_missing_and_invalid_tokens_return_401(
        self, api_client: TestClient, api_rsa_keys: tuple[str, str]
    ) -> None:
        other_priv, other_pub = _generate_rsa_keypair()
        wrong_settings = Settings(
            _env_file=None,
            ENVIRONMENT="test",
            JWT_ALGORITHM="RS256",
            JWT_PRIVATE_KEY=other_priv,
            JWT_PUBLIC_KEY=other_pub,
            JWT_ISSUER="test-issuer",
            JWT_AUDIENCE="test-audience",
        )
        wrong_sig_token = create_access_token(
            user_id="u1",
            email="u1@a.com",
            tenant_id="tenant_a",
            role=UserRole.TENANT_ADMIN,
            departments=[],
            settings=wrong_settings,
        )

        for headers in (
            {},
            {"Authorization": "Bearer malformed.token.value"},
            {"Authorization": f"Bearer {wrong_sig_token}"},
        ):
            assert (
                api_client.post(
                    "/documents/ingest",
                    json={
                        "title": "Doc",
                        "content": "Text",
                        "department": "engineering",
                    },
                    headers=headers,
                ).status_code
                == 401
            )
            assert (
                api_client.delete("/documents/doc_123", headers=headers).status_code
                == 401
            )
            assert (
                api_client.post(
                    "/query",
                    json={"query": "hello"},
                    headers=headers,
                ).status_code
                == 401
            )

    def test_rbac_enforcement_across_roles(self, api_client: TestClient) -> None:
        viewer_tok = _mint_token(
            api_client, "v1", "tenant_a", UserRole.VIEWER, ["engineering"]
        )
        member_tok = _mint_token(
            api_client, "m1", "tenant_a", UserRole.DEPT_MEMBER, ["engineering"]
        )
        dept_admin_tok = _mint_token(
            api_client, "da1", "tenant_a", UserRole.DEPT_ADMIN, ["engineering"]
        )

        # Viewer cannot ingest
        assert (
            api_client.post(
                "/documents/ingest",
                json={"title": "T", "content": "Body", "department": "engineering"},
                headers={"Authorization": f"Bearer {viewer_tok}"},
            ).status_code
            == 403
        )

        # Member cannot upload to unauthorized dept
        assert (
            api_client.post(
                "/documents/ingest",
                json={"title": "T", "content": "Body", "department": "finance"},
                headers={"Authorization": f"Bearer {member_tok}"},
            ).status_code
            == 403
        )

        # Member uploads to engineering
        up = api_client.post(
            "/documents/ingest",
            json={"title": "T", "content": "Body", "department": "engineering"},
            headers={"Authorization": f"Bearer {member_tok}"},
        )
        assert up.status_code == 201
        doc_id = up.json()["doc_id"]

        # Viewer and member cannot delete
        assert (
            api_client.delete(
                f"/documents/{doc_id}",
                headers={"Authorization": f"Bearer {viewer_tok}"},
            ).status_code
            == 403
        )
        assert (
            api_client.delete(
                f"/documents/{doc_id}",
                headers={"Authorization": f"Bearer {member_tok}"},
            ).status_code
            == 403
        )

        # Dept admin cannot query unauthorized department
        assert (
            api_client.post(
                "/query",
                json={"query": "Body", "department": "finance"},
                headers={"Authorization": f"Bearer {dept_admin_tok}"},
            ).status_code
            == 403
        )

    def test_client_supplied_tenant_override_rejected(
        self, api_client: TestClient
    ) -> None:
        member_tok = _mint_token(
            api_client, "m1", "tenant_a", UserRole.DEPT_MEMBER, ["engineering"]
        )
        resp = api_client.post(
            "/documents/ingest",
            json={
                "title": "T",
                "content": "Body",
                "department": "engineering",
                "tenant_id": "tenant_b",
            },
            headers={"Authorization": f"Bearer {member_tok}"},
        )
        assert resp.status_code == 422


class TestAPITenantIsolationAndE2E:
    """Multi-tenant isolation, end-to-end lifecycle, and citation security tests."""

    def test_tenant_isolation_and_identical_content(
        self, api_client: TestClient
    ) -> None:
        admin_a = _mint_token(api_client, "aa", "tenant_a", UserRole.TENANT_ADMIN, [])
        admin_b = _mint_token(api_client, "ab", "tenant_b", UserRole.TENANT_ADMIN, [])

        shared_payload = {
            "title": "Shared Policy",
            "content": "Confidential organization continuity plan.",
            "department": "security",
        }
        up_a = api_client.post(
            "/documents/ingest",
            json=shared_payload,
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        up_b = api_client.post(
            "/documents/ingest",
            json=shared_payload,
            headers={"Authorization": f"Bearer {admin_b}"},
        )
        assert up_a.status_code == 201 and up_b.status_code == 201
        doc_a = up_a.json()["doc_id"]
        doc_b = up_b.json()["doc_id"]
        assert doc_a != doc_b

        # Tenant A only retrieves Tenant A's doc
        q_a = api_client.post(
            "/query",
            json={"query": "continuity plan"},
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        assert q_a.status_code == 200
        assert [c["doc_id"] for c in q_a.json()["citations"]] == [doc_a]

        # Tenant A cannot delete Tenant B's doc -> 404
        del_cross = api_client.delete(
            f"/documents/{doc_b}",
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        assert del_cross.status_code == 404

    def test_end_to_end_ingest_query_delete_lifecycle(
        self, api_client: TestClient
    ) -> None:
        admin_a = _mint_token(api_client, "aa", "tenant_a", UserRole.TENANT_ADMIN, [])

        # 1. Upload
        up = api_client.post(
            "/documents/ingest",
            json={
                "title": "Incident Runbook",
                "content": "Rotate compromised JWT signing keys immediately.",
                "department": "security",
                "source_filename": "incident_runbook.md",
            },
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        assert up.status_code == 201
        doc_id = up.json()["doc_id"]

        # 2. Query & verify citations
        q1 = api_client.post(
            "/query",
            json={"query": "How to handle compromised JWT keys?"},
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        assert q1.status_code == 200
        body1 = q1.json()
        assert body1["retrieved_count"] == 1
        assert len(body1["citations"]) == 1
        assert body1["citations"][0]["doc_id"] == doc_id
        assert body1["citations"][0]["source_filename"] == "incident_runbook.md"

        # 3. Delete
        dele = api_client.delete(
            f"/documents/{doc_id}",
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        assert dele.status_code == 200
        assert dele.json()["deleted_chunks"] == 1

        # 4. Query again -> no deleted content or citations returned
        q2 = api_client.post(
            "/query",
            json={"query": "How to handle compromised JWT keys?"},
            headers={"Authorization": f"Bearer {admin_a}"},
        )
        assert q2.status_code == 200
        assert q2.json()["retrieved_count"] == 0
        assert q2.json()["citations"] == []

    def test_malicious_llm_citations_return_502_without_leaking_internals(
        self, dev_settings: Settings
    ) -> None:
        class _FabricatingLLM:
            def generate(self, prompt: str, context_chunks: list[SearchResult]) -> str:
                return "Secret leaked [fabricated_doc::chunk_9999]."

        app = create_app(
            settings=dev_settings,
            embedder=DeterministicLocalEmbedder(dimension=64),
            vector_store=TenantVectorStore(embedding_dim=64),
            llm_provider=_FabricatingLLM(),
        )
        client = TestClient(app)
        tok = _mint_token(client, "aa", "tenant_a", UserRole.TENANT_ADMIN, [])
        client.post(
            "/documents/ingest",
            json={"title": "Doc", "content": "Zero trust policy.", "department": "security"},
            headers={"Authorization": f"Bearer {tok}"},
        )

        resp = client.post(
            "/query",
            json={"query": "zero trust"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert resp.status_code == 502
        detail = resp.json()["detail"]
        assert "fabricated_doc" not in detail
        assert "traceback" not in detail.lower()
