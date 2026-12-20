"""Pydantic data models for authentication, RBAC, and RAG requests."""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RESERVED_METADATA_KEYS: frozenset[str] = frozenset(
    {"tenant_id", "user_id", "department", "role", "departments"}
)

MetadataValue = str | int | float | bool


class UserRole(str, Enum):
    """Supported RBAC roles."""

    VIEWER = "viewer"
    DEPT_MEMBER = "dept_member"
    DEPT_ADMIN = "dept_admin"
    TENANT_ADMIN = "tenant_admin"


class Action(str, Enum):
    """Supported authorization actions."""

    QUERY = "query"
    UPLOAD = "upload"
    DELETE = "delete"


def normalize_department(value: str) -> str:
    """Normalize and validate a department name (strip + lowercase)."""
    if not isinstance(value, str):
        raise ValueError("Department name must be a string.")
    dept = value.strip().lower()
    if not dept:
        raise ValueError("Department names must not be empty.")
    if len(dept) > 64:
        raise ValueError("Department name exceeds maximum length of 64.")
    return dept


def validate_clean_metadata(
    value: dict[str, MetadataValue],
) -> dict[str, MetadataValue]:
    """Validate document metadata and reject reserved authorization keys."""
    if len(value) > 20:
        raise ValueError("metadata cannot contain more than 20 keys.")
    cleaned: dict[str, MetadataValue] = {}
    for k, v in value.items():
        key = k.strip()
        if not key or len(key) > 64:
            raise ValueError("metadata keys must be 1 to 64 characters long.")
        if key.lower() in _RESERVED_METADATA_KEYS:
            raise ValueError(f"metadata key '{key}' is reserved.")
        if isinstance(v, str) and len(v) > 512:
            raise ValueError(
                f"metadata string value for '{key}' exceeds 512 characters."
            )
        cleaned[key] = v
    return cleaned


def _validate_identifier(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty.")
    if not _IDENTIFIER_RE.match(stripped):
        raise ValueError(
            f"{field_name} contains invalid characters or exceeds length limits."
        )
    return stripped


class AuthContext(BaseModel):
    """Verified authentication and authorization context extracted from a JWT."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1, max_length=128)
    email: str = Field(..., min_length=3, max_length=254)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    role: UserRole
    departments: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        return _validate_identifier(value, "user_id")

    @field_validator("tenant_id")
    @classmethod
    def validate_tenant_id(cls, value: str) -> str:
        return _validate_identifier(value, "tenant_id")

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        stripped = value.strip()
        if not _EMAIL_RE.match(stripped):
            raise ValueError("email must be a valid email address.")
        return stripped.lower()

    @field_validator("departments", mode="before")
    @classmethod
    def validate_departments(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError("departments must be a list or tuple of strings.")

        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            dept = normalize_department(item)
            if dept in seen:
                raise ValueError(f"Duplicate department entry: '{dept}'.")
            seen.add(dept)
            normalized.append(dept)

        return tuple(normalized)


class TokenResponse(BaseModel):
    """OAuth2 bearer token response."""

    model_config = ConfigDict(frozen=True)

    access_token: str = Field(..., min_length=1)
    token_type: str = Field(default="bearer")
    expires_in: int = Field(..., ge=1)


class DocumentIngestRequest(BaseModel):
    """Request payload for ingesting a document into a department.

    Note: tenant_id is intentionally omitted and extra fields are forbidden so
    clients cannot supply or override tenant context.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1, max_length=100_000)
    department: str = Field(..., min_length=1, max_length=64)
    source_filename: Optional[str] = Field(default=None, min_length=1, max_length=256)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @field_validator("title", "content")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace.")
        return value

    @field_validator("source_filename")
    @classmethod
    def validate_source_filename(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source_filename must not be empty.")
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise ValueError("source_filename must not contain path separators.")
        return cleaned

    @field_validator("department")
    @classmethod
    def validate_department(cls, value: str) -> str:
        return normalize_department(value)

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls, value: dict[str, MetadataValue]
    ) -> dict[str, MetadataValue]:
        return validate_clean_metadata(value)


class DocumentQueryRequest(BaseModel):
    """Request payload for querying documents.

    Note: tenant_id is intentionally omitted and extra fields are forbidden.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=2000)
    department: Optional[str] = Field(default=None, min_length=1, max_length=64)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty or whitespace.")
        return value

    @field_validator("department")
    @classmethod
    def validate_optional_department(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return normalize_department(value)


class Citation(BaseModel):
    """Verified source citation returned with RAG answers."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    doc_id: str = Field(..., min_length=1, max_length=128)
    chunk_id: str = Field(..., min_length=1, max_length=256)
    source_filename: str = Field(..., min_length=1, max_length=256)
    department: str = Field(..., min_length=1, max_length=64)
    excerpt: str = Field(..., min_length=1, max_length=1000)
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_fields(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        if "doc_id" not in updated and "document_id" in updated:
            updated["doc_id"] = updated.pop("document_id")
        if "source_filename" not in updated and "title" in updated:
            updated["source_filename"] = updated.pop("title")
        if "excerpt" not in updated and "snippet" in updated:
            updated["excerpt"] = updated.pop("snippet")
        if "chunk_id" not in updated and "chunk_index" in updated:
            doc_ref = updated.get("doc_id", "doc")
            idx = updated.pop("chunk_index")
            updated["chunk_id"] = f"{doc_ref}::chunk_{int(idx):04d}"
        return updated

    @field_validator("department")
    @classmethod
    def validate_citation_department(cls, value: str) -> str:
        return normalize_department(value)


class QueryResponse(BaseModel):
    """Grounded RAG query response containing verified citations."""

    model_config = ConfigDict(frozen=True)

    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    retrieved_count: int = Field(..., ge=0)


class TokenRequest(BaseModel):
    """Development/test-only token issuance request payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    user_id: str = Field(..., min_length=1, max_length=128)
    email: str = Field(..., min_length=3, max_length=254)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    role: UserRole
    departments: list[str] = Field(default_factory=list)

    @field_validator("user_id")
    @classmethod
    def validate_token_user_id(cls, value: str) -> str:
        return _validate_identifier(value, "user_id")

    @field_validator("tenant_id")
    @classmethod
    def validate_token_tenant_id(cls, value: str) -> str:
        return _validate_identifier(value, "tenant_id")

    @field_validator("email")
    @classmethod
    def validate_token_email(cls, value: str) -> str:
        stripped = value.strip()
        if not _EMAIL_RE.match(stripped):
            raise ValueError("email must be a valid email address.")
        return stripped.lower()

    @field_validator("departments", mode="before")
    @classmethod
    def validate_token_departments(cls, value: object) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("departments must be a list of strings.")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            dept = normalize_department(item)
            if dept in seen:
                raise ValueError(f"Duplicate department entry: '{dept}'.")
            seen.add(dept)
            normalized.append(dept)
        return normalized


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting a document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., min_length=1)
    deleted_chunks: int = Field(..., ge=1)
    status: str = Field(default="deleted")
