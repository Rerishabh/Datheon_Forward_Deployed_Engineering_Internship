"""FastAPI endpoint, authentication, RBAC, approval, and audit API tests."""

from __future__ import annotations

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from src.config import Settings
from src.main import create_app
from src.models import AgentRole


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
def rsa_keys() -> tuple[str, str]:
    return _generate_rsa_keypair()


@pytest.fixture
def test_settings(rsa_keys: tuple[str, str]) -> Settings:
    priv, pub = rsa_keys
    return Settings(
        _env_file=None,
        ENVIRONMENT="test",
        JWT_ALGORITHM="RS256",
        JWT_PRIVATE_KEY=priv,
        JWT_PUBLIC_KEY=pub,
        JWT_ISSUER="test-agent-issuer",
        JWT_AUDIENCE="test-agent-aud",
    )


@pytest.fixture
def client(test_settings: Settings) -> TestClient:
    return TestClient(create_app(settings=test_settings))


def _token(
    client: TestClient,
    user_id: str,
    tenant_id: str,
    role: AgentRole,
) -> str:
    resp = client.post(
        "/auth/token",
        json={
            "user_id": user_id,
            "email": f"{user_id}@{tenant_id}.com",
            "tenant_id": tenant_id,
            "role": role.value,
            "departments": ["ops"],
        },
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


class TestAPI:
    """End-to-end API security and orchestration tests."""

    def test_health_and_dev_token_disabled_in_prod(
        self, client: TestClient, rsa_keys: tuple[str, str]
    ) -> None:
        assert client.get("/health").status_code == 200

        priv, pub = rsa_keys
        prod_settings = Settings(
            _env_file=None,
            ENVIRONMENT="production",
            JWT_ALGORITHM="RS256",
            JWT_PRIVATE_KEY=priv,
            JWT_PUBLIC_KEY=pub,
        )
        prod_client = TestClient(create_app(settings=prod_settings))
        resp = prod_client.post(
            "/auth/token",
            json={
                "user_id": "u1",
                "email": "u1@acme.com",
                "tenant_id": "tenant_a",
                "role": "viewer",
                "departments": [],
            },
        )
        assert resp.status_code == 403

    def test_unauthenticated_requests_return_401(self, client: TestClient) -> None:
        assert client.post("/agent/run", json={"prompt": "hi"}).status_code == 401
        assert client.get("/approvals").status_code == 401
        assert (
            client.post(
                "/approvals/apr_1/decision", json={"decision": "approve"}
            ).status_code
            == 401
        )
        assert client.get("/audit").status_code == 401

    def test_rbac_authorization_failures_return_403(self, client: TestClient) -> None:
        agent_tok = _token(client, "agent_1", "tenant_a", AgentRole.FIELD_AGENT)
        assert (
            client.get(
                "/audit", headers={"Authorization": f"Bearer {agent_tok}"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/approvals/apr_1/decision",
                json={"decision": "approve"},
                headers={"Authorization": f"Bearer {agent_tok}"},
            ).status_code
            == 403
        )

    def test_e2e_agent_approval_and_tenant_filtered_audit(
        self, client: TestClient
    ) -> None:
        agent_a = _token(client, "agent_a", "tenant_a", AgentRole.FIELD_AGENT)
        sup_a = _token(client, "sup_a", "tenant_a", AgentRole.SUPERVISOR)
        sup_b = _token(client, "sup_b", "tenant_b", AgentRole.SUPERVISOR)

        # 1. Agent proposes refund -> PENDING
        run_resp = client.post(
            "/agent/run",
            json={"prompt": "Issue refund for ord_1001 amount 75.00"},
            headers={"Authorization": f"Bearer {agent_a}"},
        )
        assert run_resp.status_code == 200
        approval_id = run_resp.json()["results"][0]["approval_id"]

        # 2. Tenant B supervisor cannot see or decide Tenant A's approval
        assert (
            client.get(
                "/approvals", headers={"Authorization": f"Bearer {sup_b}"}
            ).json()
            == []
        )
        assert (
            client.post(
                f"/approvals/{approval_id}/decision",
                json={"decision": "approve"},
                headers={"Authorization": f"Bearer {sup_b}"},
            ).status_code
            == 404
        )

        # 3. Tenant A supervisor approves -> EXECUTED
        dec_resp = client.post(
            f"/approvals/{approval_id}/decision",
            json={"decision": "approve", "reason": "Approved by supervisor"},
            headers={"Authorization": f"Bearer {sup_a}"},
        )
        assert dec_resp.status_code == 200
        assert dec_resp.json()["status"] == "EXECUTED"
        assert (
            dec_resp.json()["execution_result"]["data"]["remaining_refundable_balance"]
            == "1125.00"
        )

        # 4. Audit trail is strictly tenant-filtered
        audit_a = client.get(
            "/audit", headers={"Authorization": f"Bearer {sup_a}"}
        ).json()
        audit_b = client.get(
            "/audit", headers={"Authorization": f"Bearer {sup_b}"}
        ).json()
        assert len(audit_a) == 2
        assert all(ev["tenant_id"] == "tenant_a" for ev in audit_a)
        assert audit_b == []
