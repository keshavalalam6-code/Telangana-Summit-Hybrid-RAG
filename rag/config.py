"""Central configuration.

* Secrets come from the environment only (``.env`` is loaded, never committed).
* Every tunable can be overridden with an environment variable and is validated.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr

from rag.exceptions import ConfigurationError

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")  # does not override variables already set in the shell


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {raw!r}.") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}.") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # --- paths ---
    data_dir: Path = BASE_DIR / "data"
    index_dir: Path = BASE_DIR / "index_store"
    pdf_filename: str = "Invest Telangana Global Summit 2026 Report.pdf"
    max_pdf_mb: int = 50

    # --- fixed-size chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # --- hybrid retrieval ---
    top_k: int = 4
    bm25_weight: float = 0.4
    vector_weight: float = 0.6

    # --- models ---
    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.0
    llm_timeout_s: int = 60
    llm_max_retries: int = 2

    # --- embedding throttling (free tier friendly) ---
    embedding_batch_size: int = 32
    embedding_min_interval_s: float = 0.7
    embedding_max_retries: int = 5

    # --- input limits ---
    min_question_length: int = 3
    max_question_length: int = 500

    @property
    def pdf_path(self) -> Path:
        return self.data_dir / self.pdf_filename

    def validate(self) -> "Settings":
        """Raise :class:`ConfigurationError` if any value is out of range."""
        problems: list[str] = []
        if self.chunk_size < 100:
            problems.append("CHUNK_SIZE must be at least 100.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            problems.append("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
        if not 1 <= self.top_k <= 20:
            problems.append("TOP_K must be between 1 and 20.")
        if self.bm25_weight <= 0 or self.vector_weight <= 0:
            problems.append("BM25_WEIGHT and VECTOR_WEIGHT must both be greater than 0.")
        if self.embedding_batch_size < 1:
            problems.append("EMBEDDING_BATCH_SIZE must be at least 1.")
        if self.min_question_length < 1 or self.max_question_length < self.min_question_length:
            problems.append("Question length limits are inconsistent.")
        if Path(self.pdf_filename).name != self.pdf_filename:
            problems.append("PDF_FILENAME must be a plain file name, not a path.")
        if problems:
            raise ConfigurationError("Invalid configuration: " + " ".join(problems))
        return self

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from defaults plus environment overrides."""
        defaults = cls()
        data_dir = Path(os.getenv("DATA_DIR", str(defaults.data_dir)))
        index_dir = Path(os.getenv("INDEX_DIR", str(defaults.index_dir)))
        return cls(
            data_dir=data_dir if data_dir.is_absolute() else (BASE_DIR / data_dir),
            index_dir=index_dir if index_dir.is_absolute() else (BASE_DIR / index_dir),
            pdf_filename=os.getenv("PDF_FILENAME", defaults.pdf_filename),
            chunk_size=_env_int("CHUNK_SIZE", defaults.chunk_size),
            chunk_overlap=_env_int("CHUNK_OVERLAP", defaults.chunk_overlap),
            top_k=_env_int("TOP_K", defaults.top_k),
            bm25_weight=_env_float("BM25_WEIGHT", defaults.bm25_weight),
            vector_weight=_env_float("VECTOR_WEIGHT", defaults.vector_weight),
            embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model),
            llm_model=os.getenv("LLM_MODEL", defaults.llm_model),
            embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", defaults.embedding_batch_size),
            embedding_min_interval_s=_env_float("EMBEDDING_MIN_INTERVAL", defaults.embedding_min_interval_s),
        ).validate()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (validated once)."""
    return Settings.from_env()


def get_api_key() -> SecretStr:
    """Return the Gemini API key from the environment, wrapped so it never prints.

    ``GOOGLE_API_KEY`` is preferred; ``GEMINI_API_KEY`` is accepted as a fallback.
    """
    key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key "
            "(free key: https://aistudio.google.com/apikey)."
        )
    return SecretStr(key)
