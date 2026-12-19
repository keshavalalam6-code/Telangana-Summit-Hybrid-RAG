"""Input validation and sanitisation for user questions."""

from __future__ import annotations

import re
import unicodedata

from rag.config import Settings, get_settings
from rag.exceptions import InvalidQueryError

_WHITESPACE = re.compile(r"\s+")


def sanitize_question(question: object, settings: Settings | None = None) -> str:
    """Return a cleaned, single-line question or raise :class:`InvalidQueryError`.

    * rejects non-strings and blank input
    * removes control characters and invisible format characters (zero-width
      spaces, bidi overrides) that are used to hide prompt-injection payloads
    * collapses whitespace
    * enforces the configured length limits
    """
    settings = settings or get_settings()
    if not isinstance(question, str):
        raise InvalidQueryError("The question must be text.")

    # Length check on the raw input first so a huge payload is never processed.
    if len(question) > settings.max_question_length * 4:
        raise InvalidQueryError(f"The question is too long (limit: {settings.max_question_length} characters).")

    kept = []
    for ch in question:
        category = unicodedata.category(ch)
        if ch in "\n\t\r" or category not in {"Cc", "Cf"}:
            kept.append(ch)
    cleaned = _WHITESPACE.sub(" ", "".join(kept)).strip()

    if len(cleaned) < settings.min_question_length:
        raise InvalidQueryError("Please enter a question (at least a few characters).")
    if len(cleaned) > settings.max_question_length:
        raise InvalidQueryError(f"The question is too long (limit: {settings.max_question_length} characters).")
    return cleaned
