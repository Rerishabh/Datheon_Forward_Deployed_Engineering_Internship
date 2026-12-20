"""RAG generation service, LLM providers, and strict citation verification."""

from __future__ import annotations

import re
from typing import Optional, Protocol, runtime_checkable

from src.config import Settings, get_settings
from src.embeddings import EmbeddingError, EmbeddingProvider
from src.models import (
    Action,
    AuthContext,
    Citation,
    DocumentQueryRequest,
    QueryResponse,
    UserRole,
    normalize_department,
)
from src.security import enforce_department_write
from src.vector_store import SearchResult, TenantVectorStore

_CITATION_TOKEN_RE = re.compile(r"\[([^\[\]]*)\]")


class LLMGenerationError(Exception):
    """Raised when an LLM provider fails to generate a valid response."""


class CitationVerificationError(Exception):
    """Raised when generated citations fail grounding, tenant, or RBAC checks."""


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for text generation providers."""

    def generate(
        self,
        prompt: str,
        context_chunks: list[SearchResult],
    ) -> str:
        """Generate a grounded answer using only the provided context chunks."""
        ...


class DeterministicLocalLLM:
    """Offline, deterministic LLM provider for local development and testing."""

    def generate(
        self,
        prompt: str,
        context_chunks: list[SearchResult],
    ) -> str:
        if not context_chunks:
            return (
                "Insufficient authorized context is available to answer this request."
            )

        lines: list[str] = ["Based on the authorized documents:"]
        for chunk in context_chunks:
            snippet = " ".join(chunk.text.strip().split())
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            lines.append(f"- {snippet} [{chunk.chunk_id}]")
        return "\n".join(lines)


class GeminiLLMProvider:
    """Lazy-initialized adapter for Google Gemini text generation via google-genai."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_name: str = "gemini-2.5-flash",
    ) -> None:
        self._settings = settings
        self._model_name = model_name
        self._client: object | None = None

    def _ensure_client(self) -> object:
        if self._client is not None:
            return self._client

        cfg = self._settings or get_settings()
        if cfg.GEMINI_API_KEY is None:
            raise LLMGenerationError("GEMINI_API_KEY is not configured.")
        api_key = cfg.GEMINI_API_KEY.get_secret_value().strip()
        if not api_key:
            raise LLMGenerationError("GEMINI_API_KEY is empty.")

        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMGenerationError(
                "google-genai package is not installed."
            ) from exc

        try:
            self._client = genai.Client(api_key=api_key)
        except Exception as exc:
            raise LLMGenerationError("Failed to initialize Gemini client.") from exc
        return self._client

    def generate(
        self,
        prompt: str,
        context_chunks: list[SearchResult],
    ) -> str:
        if not context_chunks:
            return (
                "Insufficient authorized context is available to answer this request."
            )

        client = self._ensure_client()
        try:
            response = client.models.generate_content(  # type: ignore[attr-defined]
                model=self._model_name,
                contents=prompt,
            )
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise LLMGenerationError("Gemini returned an empty or malformed response.")
            return text.strip()
        except LLMGenerationError:
            raise
        except Exception as exc:
            raise LLMGenerationError("Gemini generation request failed.") from exc


def verify_citations(
    answer: str,
    context_chunks: list[SearchResult],
    user: AuthContext,
) -> list[Citation]:
    """Verify every [chunk_id] citation in `answer` against `context_chunks` and `user`.

    Security guarantees:
    - Only chunks in `context_chunks` for the current request are valid.
    - Fabricated, malformed, cross-tenant, or unauthorized-department citations
      raise `CitationVerificationError`.
    - When `context_chunks` is non-empty, answers with zero citations are rejected.
    """
    if not isinstance(answer, str) or not answer.strip():
        raise CitationVerificationError("Generated answer is empty.")

    authorized_by_id: dict[str, SearchResult] = {
        chunk.chunk_id: chunk for chunk in context_chunks
    }

    tokens = _CITATION_TOKEN_RE.findall(answer)
    if context_chunks and not tokens:
        raise CitationVerificationError(
            "Generated answer contains no citations despite retrieved context."
        )

    verified: list[Citation] = []
    seen: set[str] = set()

    for raw_token in tokens:
        token = raw_token.strip()
        if not token or token != raw_token:
            raise CitationVerificationError(f"Malformed citation token: '[{raw_token}]'.")

        chunk = authorized_by_id.get(token)
        if chunk is None:
            raise CitationVerificationError(
                f"Citation '[{token}]' is not in the authorized retrieval set."
            )

        if chunk.tenant_id is not None and chunk.tenant_id != user.tenant_id:
            raise CitationVerificationError(
                f"Citation '[{token}]' violates tenant isolation."
            )

        chunk_dept = normalize_department(chunk.department)
        if user.role != UserRole.TENANT_ADMIN and chunk_dept not in user.departments:
            raise CitationVerificationError(
                f"Citation '[{token}]' references an unauthorized department."
            )

        if token in seen:
            continue
        seen.add(token)

        excerpt = chunk.text.strip()[:1000]
        clamped_score = max(0.0, min(1.0, float(chunk.score)))
        verified.append(
            Citation(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                source_filename=chunk.source_filename,
                department=chunk_dept,
                excerpt=excerpt,
                score=clamped_score,
            )
        )

    return verified


def _build_grounded_prompt(query: str, chunks: list[SearchResult]) -> str:
    context_blocks = [
        f"[{c.chunk_id}] (department={c.department}, file={c.source_filename}):\n{c.text}"
        for c in chunks
    ]
    joined_context = "\n\n".join(context_blocks)
    return (
        "You are an enterprise assistant. Follow these strict rules:\n"
        "1. Answer ONLY using the supplied context below.\n"
        "2. Cite every factual claim using exact [chunk_id] tags.\n"
        "3. Never invent or modify chunk IDs.\n"
        "4. If the context is insufficient to answer, state that clearly.\n\n"
        f"Context:\n{joined_context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


class RAGService:
    """Coordinates authorized retrieval, grounded LLM generation, and citation verification."""

    def __init__(
        self,
        vector_store: TenantVectorStore,
        embedder: EmbeddingProvider,
        llm_provider: LLMProvider,
    ) -> None:
        self._vector_store = vector_store
        self._embedder = embedder
        self._llm_provider = llm_provider

    def answer_query(
        self,
        request: DocumentQueryRequest,
        user: AuthContext,
    ) -> QueryResponse:
        """Execute tenant- and department-isolated RAG query with citation verification."""
        if request.department is not None:
            enforce_department_write(
                request.department,
                user,
                Action.QUERY,
                target_tenant_id=user.tenant_id,
            )

        query_vectors = self._embedder.embed_texts([request.query])
        if len(query_vectors) != 1:
            raise EmbeddingError("Query embedding generation failed.")

        chunks = self._vector_store.search(
            query_vectors[0],
            user,
            top_k=request.top_k,
            requested_department=request.department,
        )

        if not chunks:
            return QueryResponse(
                answer="No authorized context was found to answer this query.",
                citations=[],
                retrieved_count=0,
            )

        prompt = _build_grounded_prompt(request.query, chunks)
        answer = self._llm_provider.generate(prompt, chunks)
        citations = verify_citations(answer, chunks, user)

        return QueryResponse(
            answer=answer,
            citations=citations,
            retrieved_count=len(chunks),
        )
