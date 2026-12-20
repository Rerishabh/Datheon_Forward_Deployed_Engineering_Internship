"""Tenant-isolated in-memory vector store with atomic upserts and RBAC filtering."""

from __future__ import annotations

import math
import threading
from typing import Optional, Sequence

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models import (
    Action,
    AuthContext,
    MetadataValue,
    UserRole,
    normalize_department,
    validate_clean_metadata,
)
from src.security import enforce_department_write


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorRecord(BaseModel):
    """Immutable vector record stored per tenant and department."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    chunk_id: str = Field(..., min_length=1, max_length=256)
    doc_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=128)
    department: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1)
    embedding: tuple[float, ...] = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1, max_length=256)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)

    @field_validator("chunk_id", "doc_id", "tenant_id", "source_filename")
    @classmethod
    def validate_non_empty_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must not be empty.")
        return cleaned

    @field_validator("department")
    @classmethod
    def validate_department(cls, value: str) -> str:
        return normalize_department(value)

    @field_validator("embedding", mode="before")
    @classmethod
    def validate_embedding(cls, value: object) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ValueError("embedding must be a non-empty sequence of floats.")
        floats: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("embedding values must be numeric.")
            val = float(item)
            if not math.isfinite(val):
                raise ValueError("embedding values must be finite.")
            floats.append(val)
        return tuple(floats)

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls, value: dict[str, MetadataValue]
    ) -> dict[str, MetadataValue]:
        return validate_clean_metadata(value)


class SearchResult(BaseModel):
    """Authorized vector search result."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    tenant_id: Optional[str] = None
    text: str
    source_filename: str
    department: str
    score: float
    metadata: dict[str, MetadataValue] = Field(default_factory=dict)


class TenantVectorStore:
    """In-memory vector store enforcing tenant isolation and department RBAC."""

    def __init__(self, embedding_dim: int = 128) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than 0.")
        self._embedding_dim = embedding_dim
        self._lock = threading.RLock()
        # Keyed by (tenant_id, chunk_id) so tenants are strictly partitioned.
        self._records: dict[tuple[str, str], VectorRecord] = {}

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def count_records(self, tenant_id: Optional[str] = None) -> int:
        """Return total stored chunks (optionally scoped to a tenant)."""
        with self._lock:
            if tenant_id is None:
                return len(self._records)
            return sum(1 for (t_id, _) in self._records if t_id == tenant_id)

    def upsert_records(
        self, records: list[VectorRecord], user: AuthContext
    ) -> int:
        """Atomically validate, authorize, and upsert vector records."""
        if not records:
            raise ValueError("Cannot upsert an empty batch of records.")

        with self._lock:
            # Pre-compute existing doc_id / chunk_id ownership across other tenants.
            other_tenant_docs: set[str] = {
                r.doc_id
                for (t_id, _), r in self._records.items()
                if t_id != user.tenant_id
            }
            other_tenant_chunks: set[str] = {
                c_id
                for (t_id, c_id) in self._records
                if t_id != user.tenant_id
            }

            validated_batch: list[VectorRecord] = []
            for record in records:
                if not isinstance(record, VectorRecord):
                    raise TypeError("All items must be VectorRecord instances.")
                if len(record.embedding) != self._embedding_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self._embedding_dim}, "
                        f"got {len(record.embedding)}."
                    )

                enforce_department_write(
                    record.department,
                    user,
                    Action.UPLOAD,
                    target_tenant_id=record.tenant_id,
                )

                if (
                    record.doc_id in other_tenant_docs
                    or record.chunk_id in other_tenant_chunks
                ):
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Document or chunk ID conflict.",
                    )

                validated_batch.append(record)

            # Atomic commit: mutate store only after every record passes checks.
            for record in validated_batch:
                self._records[(record.tenant_id, record.chunk_id)] = record

            return len(validated_batch)

    def search(
        self,
        query_embedding: Sequence[float],
        user: AuthContext,
        top_k: int = 5,
        requested_department: Optional[str] = None,
    ) -> list[SearchResult]:
        """Search authorized records strictly within the user's tenant and departments."""
        if not isinstance(query_embedding, (list, tuple)) or len(query_embedding) != self._embedding_dim:
            raise ValueError(
                f"Query embedding must have dimension {self._embedding_dim}."
            )
        for val in query_embedding:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError("Query embedding must contain finite numeric values.")

        if top_k < 1 or top_k > 100:
            raise ValueError("top_k must be between 1 and 100.")

        normalized_requested_dept: Optional[str] = None
        if requested_department is not None:
            enforce_department_write(
                requested_department,
                user,
                Action.QUERY,
                target_tenant_id=user.tenant_id,
            )
            normalized_requested_dept = normalize_department(requested_department)

        with self._lock:
            # 1. Mandatory tenant boundary filter BEFORE similarity scoring.
            tenant_records = [
                record
                for (t_id, _), record in self._records.items()
                if t_id == user.tenant_id
            ]

            # 2. Mandatory department boundary filter BEFORE similarity scoring.
            if normalized_requested_dept is not None:
                authorized_records = [
                    r for r in tenant_records if r.department == normalized_requested_dept
                ]
            elif user.role == UserRole.TENANT_ADMIN:
                authorized_records = tenant_records
            else:
                authorized_records = [
                    r for r in tenant_records if r.department in user.departments
                ]

            if not authorized_records:
                return []

            # 3. Compute cosine similarity only on authorized records.
            scored: list[tuple[float, VectorRecord]] = [
                (_cosine_similarity(query_embedding, r.embedding), r)
                for r in authorized_records
            ]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))

        return [
            SearchResult(
                chunk_id=rec.chunk_id,
                doc_id=rec.doc_id,
                tenant_id=rec.tenant_id,
                text=rec.text,
                source_filename=rec.source_filename,
                department=rec.department,
                score=score,
                metadata=dict(rec.metadata),
            )
            for score, rec in scored[:top_k]
        ]

    def delete_document(self, doc_id: str, user: AuthContext) -> int:
        """Delete all chunks of a document strictly within the user's tenant."""
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string.")
        clean_doc_id = doc_id.strip()

        with self._lock:
            # Scope lookup strictly to user.tenant_id; never disclose other tenants' docs.
            matching_keys = [
                (t_id, c_id)
                for (t_id, c_id), record in self._records.items()
                if t_id == user.tenant_id and record.doc_id == clean_doc_id
            ]
            if not matching_keys:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Document not found.",
                )

            departments = {self._records[key].department for key in matching_keys}
            for dept in departments:
                enforce_department_write(
                    dept,
                    user,
                    Action.DELETE,
                    target_tenant_id=user.tenant_id,
                )

            for key in matching_keys:
                del self._records[key]

            return len(matching_keys)
