"""Batched document embedding with throttling and retry/backoff.

Gemini's free tier enforces per-minute quotas, so embedding a document in one
shot can fail with HTTP 429. This helper sends small batches, spaces them out
and retries transient errors with exponential backoff.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from langchain_core.embeddings import Embeddings

from rag.exceptions import IngestionError, translate_api_error

logger = logging.getLogger(__name__)

_TRANSIENT_MARKERS = ("429", "resource_exhausted", "quota", "503", "unavailable", "timeout", "timed out", "deadline", "connection")


def _is_transient(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def embed_texts(
    embeddings: Embeddings,
    texts: list[str],
    *,
    batch_size: int = 32,
    min_interval_s: float = 0.7,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[int, int], None] | None = None,
) -> list[list[float]]:
    """Embed ``texts`` in batches and return one vector per text, in order."""
    if not texts:
        return []

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        delay = 2.0
        for attempt in range(1, max_retries + 1):
            try:
                batch_vectors = embeddings.embed_documents(batch)
                break
            except Exception as exc:  # provider SDKs raise many unrelated types
                if attempt == max_retries or not _is_transient(exc):
                    raise translate_api_error(exc, IngestionError, "embed the document") from exc
                logger.warning("Transient embedding error (attempt %d/%d); retrying in %.1fs", attempt, max_retries, delay)
                sleep(delay)
                delay = min(delay * 2, 60.0)

        if len(batch_vectors) != len(batch):
            raise IngestionError("The embedding service returned an unexpected number of vectors.")
        vectors.extend(batch_vectors)
        if progress:
            progress(len(vectors), len(texts))
        if start + batch_size < len(texts):
            sleep(min_interval_s)
    return vectors
