"""Embedding provider abstraction with offline deterministic and Gemini adapters."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Optional, Protocol, runtime_checkable

from src.config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingError(Exception):
    """Raised when embedding generation or validation fails."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimension(self) -> int:
        """Fixed output vector dimension."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a list of texts."""
        ...


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        # Deterministic unit-vector fallback for empty/zero-feature inputs.
        fallback = [0.0] * len(vector)
        fallback[0] = 1.0
        return fallback
    return [v / norm for v in vector]


class DeterministicLocalEmbedder:
    """Offline, deterministic feature-hashing embedder for local dev and testing."""

    def __init__(self, dimension: int = 128) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be greater than 0.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        normalized_text = text.lower().strip()
        if not normalized_text:
            return _l2_normalize(vec)

        tokens = _TOKEN_RE.findall(normalized_text)
        features = list(tokens)
        # Add character trigrams for subword similarity robustness.
        for token in tokens:
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append(token[i : i + 3])

        if not features:
            features = [normalized_text]

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        return _l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")
        if not texts:
            return []

        vectors: list[list[float]] = []
        for item in texts:
            if not isinstance(item, str):
                raise TypeError("Every item in texts must be a string.")
            vec = self._embed_single(item)
            if len(vec) != self._dimension:
                raise EmbeddingError("Generated embedding dimension mismatch.")
            vectors.append(vec)
        return vectors


class GeminiEmbeddingProvider:
    """Lazy-initialized adapter for the Google Gemini embedding API."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_name: str = "text-embedding-004",
        dimension: int = 768,
    ) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be greater than 0.")
        self._settings = settings
        self._model_name = model_name
        self._dimension = dimension
        self._client: object | None = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def _ensure_client(self) -> object:
        if self._client is not None:
            return self._client

        cfg = self._settings or get_settings()
        if cfg.GEMINI_API_KEY is None:
            raise EmbeddingError("GEMINI_API_KEY is not configured.")
        api_key = cfg.GEMINI_API_KEY.get_secret_value().strip()
        if not api_key:
            raise EmbeddingError("GEMINI_API_KEY is empty.")

        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise EmbeddingError(
                "google-genai package is not installed. Install it to use Gemini embeddings."
            ) from exc

        try:
            self._client = genai.Client(api_key=api_key)
        except Exception as exc:
            raise EmbeddingError("Failed to initialize Gemini client.") from exc
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")
        if not texts:
            return []
        if not all(isinstance(t, str) for t in texts):
            raise TypeError("Every item in texts must be a string.")

        client = self._ensure_client()
        try:
            response = client.models.embed_content(  # type: ignore[attr-defined]
                model=self._model_name,
                contents=texts,
            )
            raw_embeddings = getattr(response, "embeddings", None)
            if not raw_embeddings or len(raw_embeddings) != len(texts):
                raise EmbeddingError("Gemini embedding response count mismatch.")

            vectors: list[list[float]] = []
            for emb in raw_embeddings:
                values = list(getattr(emb, "values", []))
                if len(values) != self._dimension:
                    raise EmbeddingError(
                        f"Expected embedding dimension {self._dimension}, got {len(values)}."
                    )
                vectors.append([float(v) for v in values])
            return vectors
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Gemini embedding request failed.") from exc
