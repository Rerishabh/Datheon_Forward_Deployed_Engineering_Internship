"""FastAPI application factory for Enterprise Multi-Tenant RAG with RBAC."""

from __future__ import annotations

from typing import Annotated, Optional

from fastapi import Depends, FastAPI, HTTPException, status

from src.config import Settings, get_settings
from src.embeddings import DeterministicLocalEmbedder, EmbeddingError, EmbeddingProvider
from src.ingestion import IngestResult, IngestionService
from src.models import (
    AuthContext,
    DeleteDocumentResponse,
    DocumentIngestRequest,
    DocumentQueryRequest,
    QueryResponse,
    TokenRequest,
    TokenResponse,
)
from src.rag_service import (
    CitationVerificationError,
    DeterministicLocalLLM,
    LLMGenerationError,
    LLMProvider,
    RAGService,
)
from src.security import create_access_token, get_current_user
from src.vector_store import TenantVectorStore

_DEV_TOKEN_ENVIRONMENTS: frozenset[str] = frozenset({"development", "test"})


def create_app(
    *,
    settings: Optional[Settings] = None,
    vector_store: Optional[TenantVectorStore] = None,
    embedder: Optional[EmbeddingProvider] = None,
    llm_provider: Optional[LLMProvider] = None,
) -> FastAPI:
    """Create a FastAPI app with isolated dependencies for production or testing."""
    app = FastAPI(
        title="Enterprise Multi-Tenant RAG with RBAC",
        version="0.4.0",
    )

    resolved_embedder: EmbeddingProvider = embedder or DeterministicLocalEmbedder()
    resolved_store: TenantVectorStore = vector_store or TenantVectorStore(
        embedding_dim=resolved_embedder.dimension
    )
    resolved_llm: LLMProvider = llm_provider or DeterministicLocalLLM()

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings

    ingestion_service = IngestionService(resolved_store, resolved_embedder)
    rag_service = RAGService(resolved_store, resolved_embedder, resolved_llm)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/auth/token", response_model=TokenResponse)
    def issue_dev_token(
        request: TokenRequest,
        cfg: Annotated[Settings, Depends(get_settings)],
    ) -> TokenResponse:
        """Issue a JWT strictly in development/test environments.

        Production deployments must authenticate via an external trusted IdP.
        """
        if cfg.ENVIRONMENT not in _DEV_TOKEN_ENVIRONMENTS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Token issuance endpoint is disabled in this environment.",
            )

        try:
            token = create_access_token(
                user_id=request.user_id,
                email=request.email,
                tenant_id=request.tenant_id,
                role=request.role,
                departments=request.departments,
                settings=cfg,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Token issuance failed due to server configuration.",
            ) from exc

        return TokenResponse(
            access_token=token,
            token_type="bearer",
            expires_in=cfg.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        )

    @app.post(
        "/documents/ingest",
        response_model=IngestResult,
        status_code=status.HTTP_201_CREATED,
    )
    def ingest_document(
        request: DocumentIngestRequest,
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> IngestResult:
        try:
            return ingestion_service.ingest_document(request, user)
        except EmbeddingError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding generation failed.",
            ) from exc

    @app.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
    def delete_document(
        doc_id: str,
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> DeleteDocumentResponse:
        deleted_count = ingestion_service.delete_document(doc_id, user)
        return DeleteDocumentResponse(
            doc_id=doc_id,
            deleted_chunks=deleted_count,
            status="deleted",
        )

    @app.post("/query", response_model=QueryResponse)
    def query_documents(
        request: DocumentQueryRequest,
        user: Annotated[AuthContext, Depends(get_current_user)],
    ) -> QueryResponse:
        try:
            return rag_service.answer_query(request, user)
        except CitationVerificationError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Generated response failed citation verification.",
            ) from exc
        except (LLMGenerationError, EmbeddingError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream generation or embedding service failed.",
            ) from exc

    return app


def _create_default_app() -> FastAPI:
    """Create the default ASGI app safely even if .env is absent at import time."""
    try:
        return create_app(settings=get_settings())
    except Exception:
        # Fail closed on /auth/token and auth if settings are invalid/missing.
        return create_app()


app = _create_default_app()
