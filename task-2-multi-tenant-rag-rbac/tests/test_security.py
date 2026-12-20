"""Unit and integration tests for JWT authentication and RBAC enforcement."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config import Settings, get_settings
from src.models import Action, AuthContext, UserRole
from src.security import (
    TokenValidationError,
    create_access_token,
    enforce_department_write,
    get_current_user,
    require_roles,
    verify_access_token,
)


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


@pytest.fixture(scope="module")
def other_rsa_keys() -> tuple[str, str]:
    return _generate_rsa_keypair()


@pytest.fixture
def test_settings(rsa_keys: tuple[str, str]) -> Settings:
    private_pem, public_pem = rsa_keys
    return Settings(
        _env_file=None,
        ENVIRONMENT="test",
        JWT_ALGORITHM="RS256",
        JWT_PRIVATE_KEY=private_pem,
        JWT_PUBLIC_KEY=public_pem,
        JWT_ACCESS_TOKEN_EXPIRE_MINUTES=30,
        JWT_ISSUER="test-issuer",
        JWT_AUDIENCE="test-audience",
    )


@pytest.fixture
def test_app(test_settings: Settings) -> FastAPI:
    app = FastAPI()
    app.dependency_overrides[get_settings] = lambda: test_settings

    @app.get("/me")
    def read_me(user: Annotated[AuthContext, Depends(get_current_user)]) -> dict:
        return {"user_id": user.user_id, "tenant_id": user.tenant_id, "role": user.role.value}

    @app.post("/query/{department}")
    def query_dept(
        department: str,
        user: Annotated[AuthContext, Depends(get_current_user)],
        target_tenant_id: str | None = None,
    ) -> dict:
        enforce_department_write(
            department,
            user,
            Action.QUERY,
            target_tenant_id=target_tenant_id,
        )
        return {"status": "ok", "action": "query", "department": department}

    @app.post("/upload/{department}")
    def upload_dept(
        department: str,
        user: Annotated[
            AuthContext,
            Depends(
                require_roles(
                    UserRole.DEPT_MEMBER, UserRole.DEPT_ADMIN, UserRole.TENANT_ADMIN
                )
            ),
        ],
        target_tenant_id: str | None = None,
    ) -> dict:
        enforce_department_write(
            department,
            user,
            Action.UPLOAD,
            target_tenant_id=target_tenant_id,
        )
        return {"status": "ok", "action": "upload", "department": department}

    @app.delete("/delete/{department}")
    def delete_dept(
        department: str,
        user: Annotated[
            AuthContext,
            Depends(require_roles(UserRole.DEPT_ADMIN, UserRole.TENANT_ADMIN)),
        ],
        target_tenant_id: str | None = None,
    ) -> dict:
        enforce_department_write(
            department,
            user,
            Action.DELETE,
            target_tenant_id=target_tenant_id,
        )
        return {"status": "ok", "action": "delete", "department": department}

    @app.get("/admin-only")
    def admin_only(
        user: Annotated[AuthContext, Depends(require_roles(UserRole.TENANT_ADMIN))],
    ) -> dict:
        return {"status": "admin", "tenant_id": user.tenant_id}

    return app


@pytest.fixture
def client(test_app: FastAPI) -> TestClient:
    return TestClient(test_app)


class TestJWTValidation:
    """Comprehensive JWT creation and verification tests."""

    def test_valid_token(self, test_settings: Settings) -> None:
        token = create_access_token(
            user_id="usr_1",
            email="user@acme.com",
            tenant_id="tenant_acme",
            role=UserRole.DEPT_MEMBER,
            departments=["engineering", "product"],
            settings=test_settings,
        )
        ctx = verify_access_token(token, settings=test_settings)
        assert ctx.user_id == "usr_1"
        assert ctx.email == "user@acme.com"
        assert ctx.tenant_id == "tenant_acme"
        assert ctx.role == UserRole.DEPT_MEMBER
        assert ctx.departments == ("engineering", "product")

    def test_expired_token_rejected(self, test_settings: Settings) -> None:
        token = create_access_token(
            user_id="usr_1",
            email="user@acme.com",
            tenant_id="tenant_acme",
            role=UserRole.VIEWER,
            departments=["engineering"],
            settings=test_settings,
            expires_delta=timedelta(seconds=-10),
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)

    def test_invalid_signature_rejected(
        self, test_settings: Settings, other_rsa_keys: tuple[str, str]
    ) -> None:
        other_private, other_public = other_rsa_keys
        other_settings = Settings(
            _env_file=None,
            ENVIRONMENT="test",
            JWT_ALGORITHM="RS256",
            JWT_PRIVATE_KEY=other_private,
            JWT_PUBLIC_KEY=other_public,
            JWT_ISSUER=test_settings.JWT_ISSUER,
            JWT_AUDIENCE=test_settings.JWT_AUDIENCE,
        )
        token = create_access_token(
            user_id="usr_1",
            email="user@acme.com",
            tenant_id="tenant_acme",
            role=UserRole.VIEWER,
            departments=["engineering"],
            settings=other_settings,
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)

    def test_missing_claims_rejected(self, test_settings: Settings) -> None:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": "usr_1",
            "email": "user@acme.com",
            # Missing tenant_id
            "role": "viewer",
            "departments": ["engineering"],
            "iss": test_settings.JWT_ISSUER,
            "aud": test_settings.JWT_AUDIENCE,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        }
        assert test_settings.JWT_PRIVATE_KEY is not None
        token = jwt.encode(
            payload,
            test_settings.JWT_PRIVATE_KEY.get_secret_value(),
            algorithm="RS256",
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)

    def test_invalid_role_rejected(self, test_settings: Settings) -> None:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": "usr_1",
            "email": "user@acme.com",
            "tenant_id": "tenant_acme",
            "role": "root_superuser",
            "departments": ["engineering"],
            "iss": test_settings.JWT_ISSUER,
            "aud": test_settings.JWT_AUDIENCE,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        }
        assert test_settings.JWT_PRIVATE_KEY is not None
        token = jwt.encode(
            payload,
            test_settings.JWT_PRIVATE_KEY.get_secret_value(),
            algorithm="RS256",
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)

    def test_incorrect_issuer_rejected(self, test_settings: Settings) -> None:
        wrong_issuer_settings = test_settings.model_copy(
            update={"JWT_ISSUER": "evil-issuer"}
        )
        token = create_access_token(
            user_id="usr_1",
            email="user@acme.com",
            tenant_id="tenant_acme",
            role=UserRole.VIEWER,
            departments=["engineering"],
            settings=wrong_issuer_settings,
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)

    def test_incorrect_audience_rejected(self, test_settings: Settings) -> None:
        wrong_aud_settings = test_settings.model_copy(
            update={"JWT_AUDIENCE": "wrong-api"}
        )
        token = create_access_token(
            user_id="usr_1",
            email="user@acme.com",
            tenant_id="tenant_acme",
            role=UserRole.VIEWER,
            departments=["engineering"],
            settings=wrong_aud_settings,
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)

    @pytest.mark.parametrize(
        "malformed",
        ["", "not-a-jwt", "abc.def", "invalid.base64.sig"],
    )
    def test_malformed_token_rejected(
        self, malformed: str, test_settings: Settings
    ) -> None:
        with pytest.raises(TokenValidationError):
            verify_access_token(malformed, settings=test_settings)

    def test_unsupported_or_confused_algorithm_rejected(
        self, test_settings: Settings
    ) -> None:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": "usr_1",
            "email": "user@acme.com",
            "tenant_id": "tenant_acme",
            "role": "tenant_admin",
            "departments": [],
            "iss": test_settings.JWT_ISSUER,
            "aud": test_settings.JWT_AUDIENCE,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        }
        # Algorithm confusion / mismatched algorithm attempt: sign with HS256
        confused_token = jwt.encode(
            payload, "attacker-symmetric-secret-key-32ch", algorithm="HS256"
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(confused_token, settings=test_settings)

        # Unsigned 'none' algorithm attempt
        none_token = jwt.encode(payload, None, algorithm="none")
        with pytest.raises(TokenValidationError):
            verify_access_token(none_token, settings=test_settings)

    def test_invalid_claim_types_rejected(self, test_settings: Settings) -> None:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": "usr_1",
            "email": "user@acme.com",
            "tenant_id": "tenant_acme",
            "role": "viewer",
            "departments": "engineering",  # Should be a list, not a string
            "iss": test_settings.JWT_ISSUER,
            "aud": test_settings.JWT_AUDIENCE,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        }
        assert test_settings.JWT_PRIVATE_KEY is not None
        token = jwt.encode(
            payload,
            test_settings.JWT_PRIVATE_KEY.get_secret_value(),
            algorithm="RS256",
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=test_settings)


class TestRBACAndIsolation:
    """RBAC, department isolation, and tenant boundary enforcement tests."""

    def _auth_header(
        self,
        settings: Settings,
        role: UserRole,
        departments: list[str],
        tenant_id: str = "tenant_a",
    ) -> dict[str, str]:
        token = create_access_token(
            user_id=f"user_{role.value}",
            email=f"{role.value}@{tenant_id}.com",
            tenant_id=tenant_id,
            role=role,
            departments=departments,
            settings=settings,
        )
        return {"Authorization": f"Bearer {token}"}

    def test_missing_and_invalid_auth_return_401(self, client: TestClient) -> None:
        assert client.get("/me").status_code == 401
        assert (
            client.get("/me", headers={"Authorization": "Bearer invalid"}).status_code
            == 401
        )

    def test_viewer_permissions(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        headers = self._auth_header(test_settings, UserRole.VIEWER, ["engineering"])
        assert client.post("/query/engineering", headers=headers).status_code == 200
        # 'general' is never implicitly granted
        assert client.post("/query/general", headers=headers).status_code == 403
        assert client.post("/upload/engineering", headers=headers).status_code == 403
        assert client.delete("/delete/engineering", headers=headers).status_code == 403

    def test_dept_member_permissions(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        headers = self._auth_header(
            test_settings, UserRole.DEPT_MEMBER, ["engineering"]
        )
        assert client.post("/upload/engineering", headers=headers).status_code == 200
        assert client.post("/upload/finance", headers=headers).status_code == 403
        assert client.delete("/delete/engineering", headers=headers).status_code == 403

    def test_dept_admin_permissions(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        headers = self._auth_header(test_settings, UserRole.DEPT_ADMIN, ["finance"])
        assert client.post("/query/finance", headers=headers).status_code == 200
        assert client.post("/upload/finance", headers=headers).status_code == 200
        assert client.delete("/delete/finance", headers=headers).status_code == 200
        assert client.delete("/delete/engineering", headers=headers).status_code == 403

    def test_tenant_admin_permissions_and_cross_tenant_denial(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        headers = self._auth_header(
            test_settings, UserRole.TENANT_ADMIN, [], tenant_id="tenant_a"
        )
        # Can access any department within own tenant
        assert client.post("/query/hr", headers=headers).status_code == 200
        assert client.post("/upload/legal", headers=headers).status_code == 200
        assert client.delete("/delete/general", headers=headers).status_code == 200

        # Cross-tenant access is always denied, even for tenant_admin
        assert (
            client.post(
                "/query/hr",
                params={"target_tenant_id": "tenant_b"},
                headers=headers,
            ).status_code
            == 403
        )
        assert (
            client.delete(
                "/delete/hr",
                params={"target_tenant_id": "tenant_b"},
                headers=headers,
            ).status_code
            == 403
        )

    def test_require_roles_returns_403_for_unauthorized_roles(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        for role in (UserRole.VIEWER, UserRole.DEPT_MEMBER, UserRole.DEPT_ADMIN):
            headers = self._auth_header(test_settings, role, ["engineering"])
            resp = client.get("/admin-only", headers=headers)
            assert resp.status_code == 403

        admin_headers = self._auth_header(
            test_settings, UserRole.TENANT_ADMIN, [], tenant_id="tenant_a"
        )
        assert client.get("/admin-only", headers=admin_headers).status_code == 200

    def test_department_normalization_in_authorization(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        headers = self._auth_header(
            test_settings, UserRole.DEPT_MEMBER, ["  Engineering  "]
        )
        assert client.post("/upload/ENGINEERING", headers=headers).status_code == 200
        assert client.post("/query/  engineering ", headers=headers).status_code == 200

    def test_empty_target_tenant_id_denied(
        self, client: TestClient, test_settings: Settings
    ) -> None:
        headers = self._auth_header(
            test_settings, UserRole.TENANT_ADMIN, [], tenant_id="tenant_a"
        )
        assert (
            client.post(
                "/query/hr",
                params={"target_tenant_id": ""},
                headers=headers,
            ).status_code
            == 403
        )

    def test_malformed_verification_key_fails_safely(
        self, test_settings: Settings
    ) -> None:
        token = create_access_token(
            user_id="usr_1",
            email="user@acme.com",
            tenant_id="tenant_acme",
            role=UserRole.VIEWER,
            departments=["engineering"],
            settings=test_settings,
        )
        broken_settings = test_settings.model_copy(
            update={"JWT_PUBLIC_KEY": "not-a-valid-pem-key"}
        )
        with pytest.raises(TokenValidationError):
            verify_access_token(token, settings=broken_settings)
