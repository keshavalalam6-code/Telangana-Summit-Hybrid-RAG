"""Custom exceptions.

Every error raised on purpose derives from :class:`RAGError`, and its message is
safe to show to an end user (no secrets, no stack traces, no absolute paths).
Technical details are written to the log instead.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class RAGError(Exception):
    """Base class for all expected application errors."""


class ConfigurationError(RAGError):
    """Missing or invalid configuration (settings, API key)."""


class IngestionError(RAGError):
    """The PDF could not be loaded, chunked, embedded or stored."""


class IndexNotFoundError(RAGError):
    """The persisted index does not exist yet."""


class IndexIntegrityError(RAGError):
    """The persisted index is corrupt, was modified, or does not match the settings."""


class RetrievalError(RAGError):
    """Hybrid retrieval failed."""


class GenerationError(RAGError):
    """The language model call failed."""


class InvalidQueryError(RAGError):
    """The user's question is empty, too long or otherwise unacceptable."""


def translate_api_error(exc: Exception, default: type[RAGError], action: str) -> RAGError:
    """Convert a provider/SDK exception into a safe, user-friendly :class:`RAGError`.

    The original exception is logged (with traceback) but never exposed to the UI,
    because provider errors can echo request details.
    """
    logger.error("%s failed: %s", action, type(exc).__name__, exc_info=exc)
    text = f"{type(exc).__name__} {exc}".lower()

    if any(k in text for k in ("api key", "api_key", "permission_denied", "unauthenticated", "401", "403")):
        return default(f"Gemini rejected the API key while trying to {action}. Check GOOGLE_API_KEY in your .env file.")
    if any(k in text for k in ("429", "resource_exhausted", "quota", "rate limit", "rate_limit")):
        return default(f"Gemini rate limit or quota reached while trying to {action}. Wait a minute and try again.")
    if any(k in text for k in ("404", "not found", "not_found", "is not supported")):
        return default(
            f"Gemini model not found while trying to {action}. "
            "Set LLM_MODEL / EMBEDDING_MODEL in .env to a model that is currently available."
        )
    if any(
        k in text
        for k in ("timeout", "timed out", "deadline", "503", "unavailable", "connect", "name or service", "getaddrinfo", "network")
    ):
        return default(f"Could not reach Gemini while trying to {action}. Check your internet connection and retry.")
    return default(f"Unexpected error while trying to {action}. See the application log for details.")
