"""Unit tests for Pydantic models and application configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import Settings
from src.models import (
    AuthContext,
    Citation,
    DocumentIngestRequest,
    DocumentQueryRequest,
    TokenResponse,
    UserRole,
)


class TestAuthContext:
    """Validation tests for AuthContext."""

    def test_valid_auth_context(self) -> None:
        ctx = AuthContext(
            user_id="usr_123",
            email="Alice@Example.com",
            tenant_id="tenant_acme",
            role=UserRole.DEPT_MEMBER,
            departments=["engineering", "finance"],
        )
        assert ctx.user_id == "usr_123"
        assert ctx.email == "alice@example.com"
        assert ctx.tenant_id == "tenant_acme"
        assert ctx.role == UserRole.DEPT_MEMBER
        assert ctx.departments == ("engineering", "finance")

    def test_auth_context_is_immutable(self) -> None:
        ctx = AuthContext(
            user_id="usr_123",
            email="alice@example.com",
            tenant_id="tenant_acme",
            role=UserRole.VIEWER,
            departments=["  Engineering  "],
        )
        assert ctx.departments == ("engineering",)
        with pytest.raises(ValidationError):
            ctx.tenant_id = "tenant_other"  # type: ignore[misc]

    @pytest.mark.parametrize("bad_tenant", ["", "   ", "bad tenant!"])
    def test_empty_or_invalid_tenant_rejected(self, bad_tenant: str) -> None:
        with pytest.raises(ValidationError):
            AuthContext(
                user_id="usr_123",
                email="alice@example.com",
                tenant_id=bad_tenant,
                role=UserRole.VIEWER,
                departments=["engineering"],
            )

    @pytest.mark.parametrize("bad_user", ["", "   ", "user with spaces"])
    def test_empty_or_invalid_user_rejected(self, bad_user: str) -> None:
        with pytest.raises(ValidationError):
            AuthContext(
                user_id=bad_user,
                email="alice@example.com",
                tenant_id="tenant_acme",
                role=UserRole.VIEWER,
                departments=["engineering"],
            )

    def test_invalid_role_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AuthContext(
                user_id="usr_123",
                email="alice@example.com",
                tenant_id="tenant_acme",
                role="super_admin",  # type: ignore[arg-type]
                departments=["engineering"],
            )

    @pytest.mark.parametrize("bad_depts", [[""], ["engineering", "   "]])
    def test_empty_department_rejected(self, bad_depts: list[str]) -> None:
        with pytest.raises(ValidationError):
            AuthContext(
                user_id="usr_123",
                email="alice@example.com",
                tenant_id="tenant_acme",
                role=UserRole.VIEWER,
                departments=bad_depts,
            )

    @pytest.mark.parametrize(
        "dup_depts",
        [["engineering", "engineering"], ["engineering", "Engineering"]],
    )
    def test_duplicate_department_rejected(self, dup_depts: list[str]) -> None:
        with pytest.raises(ValidationError):
            AuthContext(
                user_id="usr_123",
                email="alice@example.com",
                tenant_id="tenant_acme",
                role=UserRole.VIEWER,
                departments=dup_depts,
            )


class TestDocumentRequests:
    """Validation tests for DocumentIngestRequest, DocumentQueryRequest, and Citation."""

    def test_valid_document_ingest_request(self) -> None:
        req = DocumentIngestRequest(
            title="Q4 Security Policy",
            content="All production secrets must be stored in a secret manager.",
            department="security",
            metadata={"classification": "internal", "version": 2, "approved": True},
        )
        assert req.title == "Q4 Security Policy"
        assert req.department == "security"
        assert req.metadata["version"] == 2

    def test_ingest_rejects_client_supplied_tenant_id(self) -> None:
        with pytest.raises(ValidationError):
            DocumentIngestRequest(
                title="Policy",
                content="Content",
                department="security",
                tenant_id="tenant_other",  # type: ignore[call-arg]
            )

    def test_invalid_document_metadata_reserved_key(self) -> None:
        with pytest.raises(ValidationError):
            DocumentIngestRequest(
                title="Policy",
                content="Content",
                department="security",
                metadata={"tenant_id": "tenant_other"},
            )

    def test_invalid_document_metadata_too_many_keys(self) -> None:
        too_many = {f"key_{i}": "val" for i in range(21)}
        with pytest.raises(ValidationError):
            DocumentIngestRequest(
                title="Policy",
                content="Content",
                department="security",
                metadata=too_many,
            )

    def test_invalid_document_metadata_oversized_value(self) -> None:
        with pytest.raises(ValidationError):
            DocumentIngestRequest(
                title="Policy",
                content="Content",
                department="security",
                metadata={"summary": "x" * 513},
            )

    def test_invalid_query_request_empty_query(self) -> None:
        with pytest.raises(ValidationError):
            DocumentQueryRequest(query="   ", department="engineering")

    def test_invalid_query_request_top_k_bounds(self) -> None:
        with pytest.raises(ValidationError):
            DocumentQueryRequest(query="What is the policy?", top_k=0)
        with pytest.raises(ValidationError):
            DocumentQueryRequest(query="What is the policy?", top_k=21)

    def test_query_rejects_client_supplied_tenant_id(self) -> None:
        with pytest.raises(ValidationError):
            DocumentQueryRequest(
                query="What is the policy?",
                tenant_id="tenant_other",  # type: ignore[call-arg]
            )

    def test_valid_citation_and_token_response(self) -> None:
        citation = Citation(
            document_id="doc_001",
            title="Security Handbook",
            department="  Security ",
            chunk_index=0,
            score=0.92,
            snippet="Rotate keys every 90 days.",
        )
        token_resp = TokenResponse(access_token="abc.def.ghi", expires_in=1800)
        assert citation.department == "security"
        assert citation.score == 0.92
        assert token_resp.token_type == "bearer"


class TestSettingsValidation:
    """Security posture validation tests for Settings."""

    def test_production_rejects_hs256(self) -> None:
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                ENVIRONMENT="production",
                JWT_ALGORITHM="HS256",
                JWT_SECRET_KEY="a" * 40,
                GEMINI_API_KEY="real-looking-api-key-value",
            )

    def test_unsupported_algorithm_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                ENVIRONMENT="development",
                JWT_ALGORITHM="none",
                JWT_SECRET_KEY="a" * 40,
            )

    def test_short_hs256_secret_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                ENVIRONMENT="development",
                JWT_ALGORITHM="HS256",
                JWT_SECRET_KEY="short-secret",
            )
