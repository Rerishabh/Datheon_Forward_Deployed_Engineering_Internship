"""Unit tests for TenantVectorStore isolation, atomicity, and RBAC."""

from __future__ import annotations

import math
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src.embeddings import DeterministicLocalEmbedder
from src.models import AuthContext, UserRole
from src.vector_store import TenantVectorStore, VectorRecord


def _make_user(
    role: UserRole,
    tenant_id: str = "tenant_a",
    departments: list[str] | None = None,
) -> AuthContext:
    return AuthContext(
        user_id=f"usr_{role.value}_{tenant_id}",
        email=f"{role.value}@{tenant_id}.com",
        tenant_id=tenant_id,
        role=role,
        departments=departments if departments is not None else [],
    )


def _make_record(
    embedder: DeterministicLocalEmbedder,
    chunk_id: str,
    doc_id: str,
    tenant_id: str,
    department: str,
    text: str,
    source_filename: str = "doc.txt",
) -> VectorRecord:
    vec = embedder.embed_texts([text])[0]
    return VectorRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        tenant_id=tenant_id,
        department=department,
        text=text,
        embedding=tuple(vec),
        source_filename=source_filename,
        metadata={"source": "unit-test"},
    )


class TestVectorStore:
    """Tests for TenantVectorStore security and retrieval behavior."""

    def test_authorized_upsert_and_similarity_ordering(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        member = _make_user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        rec1 = _make_record(
            embedder,
            "doc1::chunk_0000",
            "doc1",
            "tenant_a",
            "engineering",
            "Kubernetes cluster deployment and helm charts",
        )
        rec2 = _make_record(
            embedder,
            "doc2::chunk_0000",
            "doc2",
            "tenant_a",
            "engineering",
            "Quarterly cafeteria lunch menu",
        )
        count = store.upsert_records([rec1, rec2], member)
        assert count == 2
        assert store.count_records("tenant_a") == 2

        q_vec = embedder.embed_texts(["Kubernetes helm deployment"])[0]
        results = store.search(q_vec, member, top_k=2)
        assert len(results) == 2
        assert results[0].doc_id == "doc1"
        assert results[0].score >= results[1].score

    def test_unauthorized_upload_rejected(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        viewer = _make_user(UserRole.VIEWER, "tenant_a", ["engineering"])
        member = _make_user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        rec_eng = _make_record(
            embedder, "d1::c0", "d1", "tenant_a", "engineering", "Eng doc"
        )
        rec_fin = _make_record(
            embedder, "d2::c0", "d2", "tenant_a", "finance", "Fin doc"
        )

        with pytest.raises(HTTPException) as exc_v:
            store.upsert_records([rec_eng], viewer)
        assert exc_v.value.status_code == 403

        with pytest.raises(HTTPException) as exc_m:
            store.upsert_records([rec_fin], member)
        assert exc_m.value.status_code == 403
        assert store.count_records() == 0

    def test_atomic_batch_rejection_no_partial_writes(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        member = _make_user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        rec_valid = _make_record(
            embedder, "d1::c0", "d1", "tenant_a", "engineering", "Valid eng doc"
        )
        rec_unauth = _make_record(
            embedder, "d1::c1", "d1", "tenant_a", "hr", "Unauthorized hr chunk"
        )

        with pytest.raises(HTTPException) as exc:
            store.upsert_records([rec_valid, rec_unauth], member)
        assert exc.value.status_code == 403
        assert store.count_records() == 0

    def test_tenant_isolated_search_including_tenant_admin(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        admin_a = _make_user(UserRole.TENANT_ADMIN, "tenant_a", [])
        admin_b = _make_user(UserRole.TENANT_ADMIN, "tenant_b", [])

        rec_a = _make_record(
            embedder, "da::c0", "da", "tenant_a", "hr", "Tenant A confidential salary"
        )
        rec_b = _make_record(
            embedder, "db::c0", "db", "tenant_b", "hr", "Tenant B confidential salary"
        )
        store.upsert_records([rec_a], admin_a)
        store.upsert_records([rec_b], admin_b)

        q_vec = embedder.embed_texts(["confidential salary"])[0]
        res_a = store.search(q_vec, admin_a, top_k=10)
        res_b = store.search(q_vec, admin_b, top_k=10)

        assert [r.doc_id for r in res_a] == ["da"]
        assert [r.doc_id for r in res_b] == ["db"]

    def test_department_isolation_and_no_implicit_general(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        admin_a = _make_user(UserRole.TENANT_ADMIN, "tenant_a", [])
        viewer_eng = _make_user(UserRole.VIEWER, "tenant_a", ["engineering"])

        store.upsert_records(
            [
                _make_record(embedder, "d1::c0", "d1", "tenant_a", "engineering", "Eng handbook"),
                _make_record(embedder, "d2::c0", "d2", "tenant_a", "finance", "Finance handbook"),
                _make_record(embedder, "d3::c0", "d3", "tenant_a", "general", "General handbook"),
            ],
            admin_a,
        )

        q_vec = embedder.embed_texts(["handbook"])[0]
        results = store.search(q_vec, viewer_eng, top_k=10)
        assert [r.department for r in results] == ["engineering"]

        with pytest.raises(HTTPException) as exc:
            store.search(q_vec, viewer_eng, top_k=5, requested_department="general")
        assert exc.value.status_code == 403

    def test_deletion_authorization_and_cross_tenant_404(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        dept_admin_a = _make_user(UserRole.DEPT_ADMIN, "tenant_a", ["engineering"])
        member_a = _make_user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])
        admin_b = _make_user(UserRole.TENANT_ADMIN, "tenant_b", [])

        store.upsert_records(
            [
                _make_record(embedder, "da::c0", "doc_a", "tenant_a", "engineering", "Chunk 0"),
                _make_record(embedder, "da::c1", "doc_a", "tenant_a", "engineering", "Chunk 1"),
            ],
            dept_admin_a,
        )

        # Cross-tenant delete must return 404 (never reveal existence)
        with pytest.raises(HTTPException) as exc_cross:
            store.delete_document("doc_a", admin_b)
        assert exc_cross.value.status_code == 404

        # Dept member cannot delete -> 403
        with pytest.raises(HTTPException) as exc_member:
            store.delete_document("doc_a", member_a)
        assert exc_member.value.status_code == 403

        # Authorized dept_admin deletes all chunks
        deleted = store.delete_document("doc_a", dept_admin_a)
        assert deleted == 2
        assert store.count_records("tenant_a") == 0

    def test_invalid_embedding_and_reserved_metadata_rejected(self) -> None:
        store = TenantVectorStore(embedding_dim=4)
        member = _make_user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        # Wrong dimension
        bad_dim_rec = VectorRecord(
            chunk_id="c1",
            doc_id="d1",
            tenant_id="tenant_a",
            department="engineering",
            text="hello",
            embedding=(1.0, 0.0),
            source_filename="a.txt",
        )
        with pytest.raises(ValueError):
            store.upsert_records([bad_dim_rec], member)

        # Non-finite embedding rejected at model level
        with pytest.raises(ValidationError):
            VectorRecord(
                chunk_id="c2",
                doc_id="d1",
                tenant_id="tenant_a",
                department="engineering",
                text="hello",
                embedding=(math.nan, 0.0, 0.0, 0.0),
                source_filename="a.txt",
            )

        # Reserved metadata key rejected
        with pytest.raises(ValidationError):
            VectorRecord(
                chunk_id="c3",
                doc_id="d1",
                tenant_id="tenant_a",
                department="engineering",
                text="hello",
                embedding=(1.0, 0.0, 0.0, 0.0),
                source_filename="a.txt",
                metadata={"tenant_id": "tenant_b"},
            )

    def test_duplicate_id_protection_across_tenants(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        admin_a = _make_user(UserRole.TENANT_ADMIN, "tenant_a", [])
        admin_b = _make_user(UserRole.TENANT_ADMIN, "tenant_b", [])

        rec_a = _make_record(
            embedder, "shared_chunk_0", "shared_doc", "tenant_a", "hr", "Tenant A data"
        )
        rec_b = _make_record(
            embedder, "shared_chunk_0", "shared_doc", "tenant_b", "hr", "Tenant B data"
        )
        store.upsert_records([rec_a], admin_a)

        with pytest.raises(HTTPException) as exc:
            store.upsert_records([rec_b], admin_b)
        assert exc.value.status_code == 409
        assert store.count_records("tenant_a") == 1
        assert store.count_records("tenant_b") == 0

    def test_empty_search_returns_empty_list(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        viewer = _make_user(UserRole.VIEWER, "tenant_a", ["engineering"])
        q_vec = embedder.embed_texts(["anything"])[0]
        assert store.search(q_vec, viewer, top_k=5) == []
