"""Offline unit tests for RAGService, LLM providers, and strict citation verification."""

from __future__ import annotations

import pytest

from src.embeddings import DeterministicLocalEmbedder
from src.ingestion import IngestionService
from src.models import AuthContext, DocumentIngestRequest, DocumentQueryRequest, UserRole
from src.rag_service import (
    CitationVerificationError,
    DeterministicLocalLLM,
    LLMGenerationError,
    RAGService,
    verify_citations,
)
from src.vector_store import SearchResult, TenantVectorStore


def _user(
    role: UserRole = UserRole.DEPT_MEMBER,
    tenant_id: str = "tenant_a",
    departments: list[str] | None = None,
) -> AuthContext:
    return AuthContext(
        user_id=f"usr_{role.value}_{tenant_id}",
        email=f"{role.value}@{tenant_id}.com",
        tenant_id=tenant_id,
        role=role,
        departments=departments if departments is not None else ["engineering"],
    )


class _SpyLLM:
    def __init__(self, response_text: str) -> None:
        self.called = False
        self._response_text = response_text

    def generate(self, prompt: str, context_chunks: list[SearchResult]) -> str:
        self.called = True
        return self._response_text


class _FailingLLM:
    def generate(self, prompt: str, context_chunks: list[SearchResult]) -> str:
        raise LLMGenerationError("Simulated upstream LLM failure.")


class _DynamicCiteLLM:
    def __init__(self, template_fn) -> None:
        self._fn = template_fn

    def generate(self, prompt: str, context_chunks: list[SearchResult]) -> str:
        return self._fn(context_chunks)


class TestRAGServiceAndCitations:
    """Comprehensive tests for RAGService and verify_citations()."""

    def test_valid_query_returns_grounded_answer_and_citations(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        user = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="K8s Guide",
                content="Use RBAC and network policies for Kubernetes isolation.",
                department="engineering",
                source_filename="k8s.md",
            ),
            user,
        )

        rag = RAGService(store, embedder, DeterministicLocalLLM())
        resp = rag.answer_query(
            DocumentQueryRequest(query="How to isolate Kubernetes?", department="engineering"),
            user,
        )
        assert resp.retrieved_count == 1
        assert len(resp.citations) == 1
        assert resp.citations[0].source_filename == "k8s.md"
        assert resp.citations[0].department == "engineering"
        assert f"[{resp.citations[0].chunk_id}]" in resp.answer

    def test_repeated_citations_are_deduplicated_in_order(self) -> None:
        user = _user(UserRole.VIEWER, "tenant_a", ["engineering"])
        chunks = [
            SearchResult(
                chunk_id="doc1::chunk_0000",
                doc_id="doc1",
                tenant_id="tenant_a",
                text="First fact.",
                source_filename="a.txt",
                department="engineering",
                score=0.9,
            ),
            SearchResult(
                chunk_id="doc1::chunk_0001",
                doc_id="doc1",
                tenant_id="tenant_a",
                text="Second fact.",
                source_filename="a.txt",
                department="engineering",
                score=0.8,
            ),
        ]
        answer = (
            "Claim A [doc1::chunk_0001]. Claim B [doc1::chunk_0000]. "
            "Repeated [doc1::chunk_0001]."
        )
        citations = verify_citations(answer, chunks, user)
        assert [c.chunk_id for c in citations] == [
            "doc1::chunk_0001",
            "doc1::chunk_0000",
        ]

    def test_fabricated_citation_rejected(self) -> None:
        user = _user(UserRole.VIEWER, "tenant_a", ["engineering"])
        chunks = [
            SearchResult(
                chunk_id="doc1::chunk_0000",
                doc_id="doc1",
                tenant_id="tenant_a",
                text="Fact.",
                source_filename="a.txt",
                department="engineering",
                score=0.9,
            )
        ]
        with pytest.raises(CitationVerificationError):
            verify_citations(
                "Fabricated claim [nonexistent_doc::chunk_9999].",
                chunks,
                user,
            )
        with pytest.raises(CitationVerificationError):
            verify_citations(
                "Valid claim [doc1::chunk_0000] and empty [].",
                chunks,
                user,
            )

    def test_cross_tenant_citation_from_malicious_llm_rejected(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        user_a = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])
        user_b = _user(UserRole.DEPT_MEMBER, "tenant_b", ["engineering"])

        res_a = IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="A", content="Tenant A engineering doc.", department="engineering"
            ),
            user_a,
        )
        res_b = IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="B", content="Tenant B secret doc.", department="engineering"
            ),
            user_b,
        )

        # Malicious LLM attempts to cite Tenant B's chunk ID while answering Tenant A
        malicious_llm = _SpyLLM(f"Leaked info [{res_b.doc_id}::chunk_0000].")
        rag = RAGService(store, embedder, malicious_llm)
        with pytest.raises(CitationVerificationError):
            rag.answer_query(DocumentQueryRequest(query="engineering doc"), user_a)

        # Even if a cross-tenant SearchResult were somehow in context_chunks, verify_citations rejects it
        cross_chunk = SearchResult(
            chunk_id=f"{res_b.doc_id}::chunk_0000",
            doc_id=res_b.doc_id,
            tenant_id="tenant_b",
            text="Secret",
            source_filename="b.txt",
            department="engineering",
            score=0.99,
        )
        with pytest.raises(CitationVerificationError):
            verify_citations(
                f"Leaked [{res_b.doc_id}::chunk_0000].",
                [cross_chunk],
                user_a,
            )
        assert res_a.doc_id != res_b.doc_id

    def test_unauthorized_department_citation_rejected(self) -> None:
        viewer_eng = _user(UserRole.VIEWER, "tenant_a", ["engineering"])
        hr_chunk = SearchResult(
            chunk_id="hr_doc::chunk_0000",
            doc_id="hr_doc",
            tenant_id="tenant_a",
            text="Confidential HR salary band.",
            source_filename="hr.txt",
            department="hr",
            score=0.95,
        )
        with pytest.raises(CitationVerificationError):
            verify_citations("Salary info [hr_doc::chunk_0000].", [hr_chunk], viewer_eng)

    def test_empty_retrieval_returns_safe_response_without_calling_llm(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        user = _user(UserRole.VIEWER, "tenant_a", ["engineering"])
        spy_llm = _SpyLLM("Should never be called")

        rag = RAGService(store, embedder, spy_llm)
        resp = rag.answer_query(DocumentQueryRequest(query="Anything?"), user)

        assert resp.retrieved_count == 0
        assert resp.citations == []
        assert spy_llm.called is False

    def test_llm_error_propagates_safely(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        user = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="Doc", content="Some engineering content.", department="engineering"
            ),
            user,
        )
        rag = RAGService(store, embedder, _FailingLLM())
        with pytest.raises(LLMGenerationError):
            rag.answer_query(DocumentQueryRequest(query="engineering content"), user)

    def test_missing_citation_policy_rejects_uncited_answer(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        user = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="Doc", content="Engineering policy content.", department="engineering"
            ),
            user,
        )
        uncited_llm = _SpyLLM("Here is an answer with no citations at all.")
        rag = RAGService(store, embedder, uncited_llm)
        with pytest.raises(CitationVerificationError):
            rag.answer_query(DocumentQueryRequest(query="policy"), user)

    def test_only_current_requests_retrieved_chunks_accepted(self) -> None:
        embedder = DeterministicLocalEmbedder(dimension=64)
        store = TenantVectorStore(embedding_dim=64)
        user = _user(UserRole.DEPT_MEMBER, "tenant_a", ["engineering"])

        res1 = IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="Doc1", content="Kubernetes ingress setup.", department="engineering"
            ),
            user,
        )
        res2 = IngestionService(store, embedder).ingest_document(
            DocumentIngestRequest(
                title="Doc2", content="Terraform state locking.", department="engineering"
            ),
            user,
        )
        # Retrieve only top_k=1 (Kubernetes), but malicious LLM cites Terraform chunk
        stale_chunk_id = f"{res2.doc_id}::chunk_0000"
        malicious_llm = _DynamicCiteLLM(lambda _: f"Answer [{stale_chunk_id}].")
        rag = RAGService(store, embedder, malicious_llm)
        with pytest.raises(CitationVerificationError):
            rag.answer_query(
                DocumentQueryRequest(query="Kubernetes ingress setup", top_k=1),
                user,
            )
        assert res1.doc_id != res2.doc_id
