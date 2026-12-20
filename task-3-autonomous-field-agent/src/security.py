"""Authentication and RBAC utilities for the Autonomous Field Agent."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Annotated, Callable, Optional, Sequence

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jwt import PyJWTError
from pydantic import ValidationError

from src.config import ALLOWED_JWT_ALGORITHMS, Settings, get_settings
from src.models import AgentRole, AuthContext

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)

_REQUIRED_CLAIMS: tuple[str, ...] = (
    "sub",
    "email",
    "tenant_id",
    "role",
    "departments",
    "iss",
    "aud",
    "iat",
    "exp",
)


class TokenValidationError(Exception):
    """Raised when a JWT fails signature, claim, or structural validation."""


def _get_signing_key(settings: Settings) -> str:
    if settings.JWT_ALGORITHM == "HS256":
        if settings.JWT_SECRET_KEY is None:
            raise TokenValidationError("JWT signing key is not configured.")
        return settings.JWT_SECRET_KEY.get_secret_value()
    if settings.JWT_PRIVATE_KEY is None:
        raise TokenValidationError("JWT private key is not configured.")
    return settings.JWT_PRIVATE_KEY.get_secret_value()


def _get_verification_key(settings: Settings) -> str:
    if settings.JWT_ALGORITHM == "HS256":
        if settings.JWT_SECRET_KEY is None:
            raise TokenValidationError("JWT verification key is not configured.")
        return settings.JWT_SECRET_KEY.get_secret_value()
    if not settings.JWT_PUBLIC_KEY:
        raise TokenValidationError("JWT public key is not configured.")
    return settings.JWT_PUBLIC_KEY


def create_access_token(
    *,
    user_id: str,
    email: str,
    tenant_id: str,
    role: AgentRole | str,
    departments: Sequence[str],
    settings: Optional[Settings] = None,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed JWT containing verified tenant and RBAC claims."""
    cfg = settings or get_settings()
    validated = AuthContext(
        user_id=user_id,
        email=email,
        tenant_id=tenant_id,
        role=AgentRole(role),
        departments=list(departments),
    )

    now = datetime.now(timezone.utc)
    lifetime = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=cfg.JWT_ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {
        "sub": validated.user_id,
        "email": validated.email,
        "tenant_id": validated.tenant_id,
        "role": validated.role.value,
        "departments": list(validated.departments),
        "iss": cfg.JWT_ISSUER,
        "aud": cfg.JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + lifetime).timestamp()),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, _get_signing_key(cfg), algorithm=cfg.JWT_ALGORITHM)


def verify_access_token(
    token: str,
    settings: Optional[Settings] = None,
) -> AuthContext:
    """Verify a JWT and return a validated AuthContext."""
    if not isinstance(token, str) or not token.strip():
        raise TokenValidationError("Missing or empty bearer token.")

    cfg = settings or get_settings()
    try:
        header = jwt.get_unverified_header(token)
    except PyJWTError as exc:
        raise TokenValidationError("Malformed JWT header.") from exc

    alg = header.get("alg")
    if (
        not isinstance(alg, str)
        or alg not in ALLOWED_JWT_ALGORITHMS
        or alg != cfg.JWT_ALGORITHM
    ):
        raise TokenValidationError("Unsupported or mismatched JWT algorithm.")

    try:
        payload = jwt.decode(
            token,
            _get_verification_key(cfg),
            algorithms=[cfg.JWT_ALGORITHM],
            issuer=cfg.JWT_ISSUER,
            audience=cfg.JWT_AUDIENCE,
            options={
                "require": list(_REQUIRED_CLAIMS),
                "verify_signature": True,
                "verify_exp": True,
                "verify_iss": True,
                "verify_aud": True,
            },
        )
    except (PyJWTError, ValueError, TypeError) as exc:
        raise TokenValidationError("Invalid or expired JWT.") from exc

    sub = payload.get("sub")
    email = payload.get("email")
    tenant_id = payload.get("tenant_id")
    role = payload.get("role")
    departments = payload.get("departments")

    if not all(isinstance(x, str) for x in (sub, email, tenant_id, role)):
        raise TokenValidationError("Invalid JWT claim types.")
    if not isinstance(departments, list) or not all(
        isinstance(d, str) for d in departments
    ):
        raise TokenValidationError("Invalid 'departments' claim type.")

    try:
        return AuthContext(
            user_id=sub,  # type: ignore[arg-type]
            email=email,  # type: ignore[arg-type]
            tenant_id=tenant_id,  # type: ignore[arg-type]
            role=AgentRole(role),
            departments=departments,
        )
    except (ValueError, ValidationError) as exc:
        raise TokenValidationError("JWT claims failed validation.") from exc


def get_current_user(
    token: Annotated[Optional[str], Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthContext:
    """FastAPI dependency returning an authenticated AuthContext."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return verify_access_token(token, settings=settings)
    except TokenValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def require_roles(*allowed_roles: AgentRole) -> Callable[..., AuthContext]:
    """Return a FastAPI dependency enforcing role membership."""
    allowed_set = frozenset(AgentRole(r) for r in allowed_roles)

    def _checker(
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> AuthContext:
        if user.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role permissions.",
            )
        return user

    return _checker
