"""Integration tests for IngestionService and embedding error handling."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from src.embeddings import DeterministicLocalEmbedder, EmbeddingError
from src.ingestion import IngestionService
from src.models import AuthContext, DocumentIngestRequest, UserRole
from src.vector_store import TenantVectorStore


class _FailingEmbedder:
    dimension = 64

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingError("Simulated embedding provider outage.")


class _MismatchedCountEmbedder:
    dimension = 64

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return []


def _user(
    role: UserRole,
    tenant_id: str = "tenant_a",
    departments: list[str] | None = None,
) -> AuthContext:
    return AuthContext(
        user_id=f"usr_{role.value}",
        email=f"{role.value}@{tenant_id}.com",
        tenant_id=tenant_id,
        role=role,
        departments=departments if departments is not None else [],
    )


class TestIngestionService:
    """End-to-end ingestion and deletion tests using local deterministic embeddings."""

    def test_successful_ingestion_tenant_derivation_and_normalization(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder, chunk_size=120, chunk_overlap=20)
        member = _user(UserRole.DEPT_MEMBER, "tenant_acme", ["engineering"])

        for raw_dept in ("Engineering", "engineering", " engineering ", "ENGINEERING"):
            req = DocumentIngestRequest(
                title="Deployment Runbook",
                content="Step one: verify RBAC policies. " * 10,
                department=raw_dept,
                source_filename="runbook.md",
                metadata={"env": "prod"},
            )
            result = service.ingest_document(req, member)
            assert result.tenant_id == "tenant_acme"
            assert result.department == "engineering"
            assert result.source_filename == "runbook.md"
            assert result.chunk_count >= 2
            assert result.status == "ingested"

        # Idempotent retry should not duplicate chunks
        assert store.count_records("tenant_acme") == result.chunk_count

    def test_viewer_and_unauthorized_dept_upload_rejected(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder)

        viewer = _user(UserRole.VIEWER, "tenant_a", ["engineering"])
        member = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        req_eng = DocumentIngestRequest(
            title="Notes", content="Engineering notes.", department="engineering"
        )
        req_fin = DocumentIngestRequest(
            title="Budget", content="Finance budget.", department="finance"
        )

        with pytest.raises(HTTPException) as exc_v:
            service.ingest_document(req_eng, viewer)
        assert exc_v.value.status_code == 403

        with pytest.raises(HTTPException) as exc_m:
            service.ingest_document(req_fin, member)
        assert exc_m.value.status_code == 403
        assert store.count_records() == 0

    def test_tenant_admin_can_upload_any_department_in_own_tenant(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder)
        admin = _user(UserRole.TENANT_ADMIN, "tenant_a", [])

        req = DocumentIngestRequest(
            title="HR Policy", content="Annual leave policy details.", department="hr"
        )
        res = service.ingest_document(req, admin)
        assert res.tenant_id == "tenant_a"
        assert res.department == "hr"
        assert store.count_records("tenant_a") == 1

    def test_embedding_failure_leaves_no_partial_ingestion(self) -> None:
        store = TenantVectorStore(embedding_dim=64)
        member = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])
        req = DocumentIngestRequest(
            title="Spec", content="Detailed architecture spec. " * 10, department="engineering"
        )

        service_fail = IngestionService(store, _FailingEmbedder())
        with pytest.raises(EmbeddingError):
            service_fail.ingest_document(req, member)
        assert store.count_records() == 0

        service_mismatch = IngestionService(store, _MismatchedCountEmbedder())
        with pytest.raises(EmbeddingError):
            service_mismatch.ingest_document(req, member)
        assert store.count_records() == 0

    def test_delete_document_authorization(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder)

        member = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])
        dept_admin = _user(UserRole.DEPT_ADMIN, "tenant_a", ["engineering"])
        other_tenant_admin = _user(UserRole.TENANT_ADMIN, "tenant_b", [])

        req = DocumentIngestRequest(
            title="Design Doc",
            content="System design content.",
            department="engineering",
        )
        res = service.ingest_document(req, member)

        # Member cannot delete -> 403
        with pytest.raises(HTTPException) as exc_m:
            service.delete_document(res.doc_id, member)
        assert exc_m.value.status_code == 403

        # Other tenant admin gets 404
        with pytest.raises(HTTPException) as exc_other:
            service.delete_document(res.doc_id, other_tenant_admin)
        assert exc_other.value.status_code == 404

        # Dept admin deletes successfully
        deleted = service.delete_document(res.doc_id, dept_admin)
        assert deleted == res.chunk_count
        assert store.count_records("tenant_a") == 0

    def test_identical_content_different_tenants_produce_distinct_doc_ids(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder)

        user_a = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])
        user_b = _user(UserRole.DEPT_MEMBER, "tenant_b", ["engineering"])

        req = DocumentIngestRequest(
            title="Shared Policy",
            content="Identical security policy text across organizations.",
            department="engineering",
            source_filename="policy.txt",
        )
        res_a = service.ingest_document(req, user_a)
        res_b = service.ingest_document(req, user_b)

        assert res_a.doc_id != res_b.doc_id
        assert store.count_records("tenant_a") == res_a.chunk_count
        assert store.count_records("tenant_b") == res_b.chunk_count

    def test_identical_content_different_departments_same_tenant_no_collision(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder)

        admin_a = _user(UserRole.TENANT_ADMIN, "tenant_a", [])

        req_eng = DocumentIngestRequest(
            title="Shared Policy",
            content="Identical policy text uploaded to two departments.",
            department="engineering",
            source_filename="policy.txt",
        )
        req_fin = DocumentIngestRequest(
            title="Shared Policy",
            content="Identical policy text uploaded to two departments.",
            department="finance",
            source_filename="policy.txt",
        )

        res_eng = service.ingest_document(req_eng, admin_a)
        res_fin = service.ingest_document(req_fin, admin_a)

        assert res_eng.doc_id != res_fin.doc_id
        assert store.count_records("tenant_a") == res_eng.chunk_count + res_fin.chunk_count

        # Deleting engineering doc does not affect finance doc
        service.delete_document(res_eng.doc_id, admin_a)
        assert store.count_records("tenant_a") == res_fin.chunk_count

    def test_concurrent_ingestion_is_thread_safe(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        service = IngestionService(store, embedder)
        admin = _user(UserRole.TENANT_ADMIN, "tenant_concurrent", [])

        def _ingest(idx: int) -> str:
            req = DocumentIngestRequest(
                title=f"Doc {idx}",
                content=f"Concurrent document content number {idx}.",
                department="engineering",
            )
            return service.ingest_document(req, admin).doc_id

        with ThreadPoolExecutor(max_workers=8) as pool:
            doc_ids = list(pool.map(_ingest, range(20)))

        assert len(set(doc_ids)) == 20
        assert store.count_records("tenant_concurrent") == 20
