"""Document ingestion and deletion service with tenant and RBAC enforcement."""

from __future__ import annotations

import hashlib
from pydantic import BaseModel, ConfigDict, Field

from src.chunking import chunk_document
from src.embeddings import EmbeddingError, EmbeddingProvider
from src.models import (
    Action,
    AuthContext,
    DocumentIngestRequest,
    normalize_department,
)
from src.security import enforce_department_write
from src.vector_store import TenantVectorStore, VectorRecord


class IngestResult(BaseModel):
    """Structured result returned after a successful document ingestion."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    department: str = Field(..., min_length=1)
    chunk_count: int = Field(..., ge=1)
    source_filename: str = Field(..., min_length=1)
    status: str = Field(default="ingested")


def _derive_source_filename(request: DocumentIngestRequest) -> str:
    if request.source_filename:
        return request.source_filename
    safe_title = "_".join(request.title.strip().split())[:100]
    return f"{safe_title}.txt" if safe_title else "document.txt"


def _generate_stable_doc_id(
    tenant_id: str,
    department: str,
    source_filename: str,
    content: str,
) -> str:
    """Generate a deterministic, tenant- and department-scoped document ID."""
    hasher = hashlib.sha256()
    hasher.update(tenant_id.strip().encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(normalize_department(department).encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(source_filename.strip().encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(content.strip().encode("utf-8"))
    return f"doc_{hasher.hexdigest()[:16]}"


class IngestionService:
    """Coordinates chunking, embedding, and atomic tenant-isolated storage."""

    def __init__(
        self,
        vector_store: TenantVectorStore,
        embedder: EmbeddingProvider,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self._vector_store = vector_store
        self._embedder = embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def ingest_document(
        self,
        request: DocumentIngestRequest,
        user: AuthContext,
    ) -> IngestResult:
        """Validate, authorize, chunk, embed, and atomically store a document."""
        tenant_id = user.tenant_id
        department = normalize_department(request.department)

        # Enforce upload permission before any heavy processing.
        enforce_department_write(
            department,
            user,
            Action.UPLOAD,
            target_tenant_id=tenant_id,
        )

        source_filename = _derive_source_filename(request)
        doc_id = _generate_stable_doc_id(
            tenant_id=tenant_id,
            department=department,
            source_filename=source_filename,
            content=request.content,
        )

        chunks = chunk_document(
            doc_id=doc_id,
            text=request.content,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document produced no valid chunks.")

        texts = [chunk.text for chunk in chunks]
        embeddings = self._embedder.embed_texts(texts)

        if len(embeddings) != len(chunks):
            raise EmbeddingError(
                f"Embedding count mismatch: expected {len(chunks)}, got {len(embeddings)}."
            )

        expected_dim = self._vector_store.embedding_dim
        records: list[VectorRecord] = []
        for chunk, vector in zip(chunks, embeddings):
            if len(vector) != expected_dim:
                raise EmbeddingError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(vector)}."
                )
            records.append(
                VectorRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=doc_id,
                    tenant_id=tenant_id,
                    department=department,
                    text=chunk.text,
                    embedding=tuple(vector),
                    source_filename=source_filename,
                    metadata=dict(request.metadata),
                )
            )

        self._vector_store.upsert_records(records, user)

        return IngestResult(
            doc_id=doc_id,
            tenant_id=tenant_id,
            department=department,
            chunk_count=len(records),
            source_filename=source_filename,
            status="ingested",
        )

    def delete_document(self, doc_id: str, user: AuthContext) -> int:
        """Delete a document via the authorized vector store."""
        return self._vector_store.delete_document(doc_id, user)
