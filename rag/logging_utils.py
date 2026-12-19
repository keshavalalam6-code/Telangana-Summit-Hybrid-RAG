"""Logging setup with secret redaction."""

from __future__ import annotations

import logging
import re

# Google API keys look like "AIza" followed by 35 URL-safe characters.
_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"(?i)(api[_-]?key[\"'=:\s]+)([^\s\"']{8,})"),
)


class RedactSecretsFilter(logging.Filter):
    """Mask anything that looks like an API key before a record is emitted."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _SECRET_PATTERNS[0].sub("***REDACTED***", message)
        redacted = _SECRET_PATTERNS[1].sub(r"\1***REDACTED***", redacted)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once (safe to call repeatedly, e.g. on Streamlit reruns)."""
    root = logging.getLogger()
    if getattr(root, "_rag_configured", False):
        return
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in root.handlers:
        handler.addFilter(RedactSecretsFilter())
    root._rag_configured = True  # type: ignore[attr-defined]
    # Third-party libraries can log request URLs (which may contain keys) at INFO.
    for noisy in ("httpx", "httpcore", "urllib3", "google", "grpc"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
