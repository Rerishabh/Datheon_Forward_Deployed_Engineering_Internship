"""Authentication and Role-Based Access Control (RBAC) enforcement."""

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
from src.models import Action, AuthContext, UserRole, normalize_department

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)

_REQUIRED_JWT_CLAIMS: tuple[str, ...] = (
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

_ROLE_PERMISSIONS: dict[UserRole, frozenset[Action]] = {
    UserRole.VIEWER: frozenset({Action.QUERY}),
    UserRole.DEPT_MEMBER: frozenset({Action.QUERY, Action.UPLOAD}),
    UserRole.DEPT_ADMIN: frozenset({Action.QUERY, Action.UPLOAD, Action.DELETE}),
    UserRole.TENANT_ADMIN: frozenset({Action.QUERY, Action.UPLOAD, Action.DELETE}),
}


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
    role: UserRole | str,
    departments: Sequence[str],
    settings: Optional[Settings] = None,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed JWT containing verified tenant and RBAC claims."""
    cfg = settings or get_settings()

    if cfg.JWT_ALGORITHM not in ALLOWED_JWT_ALGORITHMS:
        raise ValueError("Configured JWT algorithm is not in the allowlist.")

    # Validate claim values through AuthContext before minting the token.
    validated_context = AuthContext(
        user_id=user_id,
        email=email,
        tenant_id=tenant_id,
        role=UserRole(role),
        departments=list(departments),
    )

    now = datetime.now(timezone.utc)
    lifetime = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=cfg.JWT_ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    exp = now + lifetime

    payload = {
        "sub": validated_context.user_id,
        "email": validated_context.email,
        "tenant_id": validated_context.tenant_id,
        "role": validated_context.role.value,
        "departments": list(validated_context.departments),
        "iss": cfg.JWT_ISSUER,
        "aud": cfg.JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": str(uuid.uuid4()),
    }

    signing_key = _get_signing_key(cfg)
    return jwt.encode(payload, signing_key, algorithm=cfg.JWT_ALGORITHM)


def verify_access_token(
    token: str,
    settings: Optional[Settings] = None,
) -> AuthContext:
    """Verify a JWT and return a validated AuthContext.

    Never trusts unverified claims: the unverified header is inspected solely to
    reject disallowed or mismatched signing algorithms prior to signature check.
    """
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
        raise TokenValidationError("Unsupported or mismatched JWT signing algorithm.")

    verification_key = _get_verification_key(cfg)

    try:
        payload = jwt.decode(
            token,
            verification_key,
            algorithms=[cfg.JWT_ALGORITHM],
            issuer=cfg.JWT_ISSUER,
            audience=cfg.JWT_AUDIENCE,
            options={
                "require": list(_REQUIRED_JWT_CLAIMS),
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

    if not isinstance(sub, str):
        raise TokenValidationError("Invalid 'sub' claim type.")
    if not isinstance(email, str):
        raise TokenValidationError("Invalid 'email' claim type.")
    if not isinstance(tenant_id, str):
        raise TokenValidationError("Invalid 'tenant_id' claim type.")
    if not isinstance(role, str):
        raise TokenValidationError("Invalid 'role' claim type.")
    if not isinstance(departments, list) or not all(
        isinstance(d, str) for d in departments
    ):
        raise TokenValidationError("Invalid 'departments' claim type.")

    try:
        return AuthContext(
            user_id=sub,
            email=email,
            tenant_id=tenant_id,
            role=UserRole(role),
            departments=departments,
        )
    except (ValueError, ValidationError) as exc:
        raise TokenValidationError("JWT claims failed schema validation.") from exc


def get_current_user(
    token: Annotated[Optional[str], Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthContext:
    """FastAPI dependency that authenticates the caller via OAuth2 Bearer JWT."""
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


def require_roles(*allowed_roles: UserRole) -> Callable[..., AuthContext]:
    """Return a FastAPI dependency enforcing that the user has an allowed role."""
    if not allowed_roles:
        raise ValueError("require_roles requires at least one UserRole.")
    allowed_set = frozenset(UserRole(r) for r in allowed_roles)

    def _role_checker(
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> AuthContext:
        if user.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role permissions for this operation.",
            )
        return user

    return _role_checker


def enforce_tenant_isolation(resource_tenant_id: str, user: AuthContext) -> None:
    """Enforce strict tenant boundary: deny any cross-tenant access."""
    if not isinstance(resource_tenant_id, str) or not resource_tenant_id.strip():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: invalid tenant boundary.",
        )
    if resource_tenant_id.strip() != user.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cross-tenant access is forbidden.",
        )


def enforce_department_write(
    target_dept: str,
    user: AuthContext,
    action: Action | str,
    target_tenant_id: Optional[str] = None,
) -> None:
    """Enforce tenant, role, and department boundaries for an operation.

    Rules:
    - Cross-tenant access is always denied (even for tenant_admin).
    - viewer: query only on authorized departments.
    - dept_member: query & upload on authorized departments.
    - dept_admin: query, upload & delete on authorized departments.
    - tenant_admin: query, upload & delete on all departments in own tenant.
    - 'general' is never implicitly granted to non-tenant_admin users.
    """
    if target_tenant_id is not None:
        enforce_tenant_isolation(target_tenant_id, user)

    try:
        normalized_dept = normalize_department(target_dept)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: invalid target department.",
        ) from exc

    try:
        resolved_action = action if isinstance(action, Action) else Action(action)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: unrecognized action.",
        ) from exc

    allowed_actions = _ROLE_PERMISSIONS.get(user.role, frozenset())
    if resolved_action not in allowed_actions:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{user.role.value}' is not permitted to perform '{resolved_action.value}'.",
        )

    if user.role == UserRole.TENANT_ADMIN:
        return

    if normalized_dept not in user.departments:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: user is not authorized for the target department.",
        )
