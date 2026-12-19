"""STEP 1 - Data ingestion pipeline.

    PDF -> PyPDFLoader (one Document per page)
        -> fixed-size chunking (1000 chars, 200 overlap)
        -> Gemini embeddings (batched, throttled, retried)
        -> persisted index (chunks.json + embeddings.npy + manifest.json)

Run:  python -m rag.ingestion
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.chunking import fixed_chunking
from rag.config import Settings, get_settings
from rag.embedding import embed_texts
from rag.exceptions import ConfigurationError, IngestionError, RAGError
from rag.logging_utils import setup_logging
from rag.models import get_embeddings
from rag.store import save_index

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, float], None]


def validate_pdf_path(pdf_path: Path, settings: Settings) -> Path:
    """Return the resolved PDF path after security checks.

    * must exist and be a regular ``.pdf`` file
    * must live inside the configured data directory (blocks ``../`` traversal and
      symlinks pointing elsewhere)
    * must not exceed the configured size limit
    """
    resolved = pdf_path.resolve()
    data_root = settings.data_dir.resolve()

    if resolved.suffix.lower() != ".pdf":
        raise IngestionError("Only .pdf files can be ingested.")
    if data_root not in resolved.parents:
        raise IngestionError("The PDF must be inside the data/ folder.")
    if not resolved.is_file():
        raise IngestionError(
            f"PDF not found: put '{settings.pdf_filename}' in the data/ folder "
            "(or set PDF_FILENAME in .env to the correct file name)."
        )
    if resolved.stat().st_size > settings.max_pdf_mb * 1024 * 1024:
        raise IngestionError(f"The PDF is larger than the {settings.max_pdf_mb} MB limit.")
    return resolved


def load_pdf(pdf_path: Path, settings: Settings | None = None) -> list[Document]:
    """Load one :class:`Document` per page with clean, 1-based ``page`` metadata."""
    settings = settings or get_settings()
    resolved = validate_pdf_path(pdf_path, settings)
    try:
        pages = PyPDFLoader(str(resolved)).load()
    except Exception as exc:  # pypdf raises several unrelated error types
        logger.error("Could not parse PDF", exc_info=exc)
        raise IngestionError("The PDF could not be read. It may be corrupt or password protected.") from exc

    for page in pages:
        page_index = int(page.metadata.get("page", 0))
        # Keep only the file name: absolute paths leak the local directory layout.
        page.metadata = {"source": resolved.name, "page": page_index + 1}
    logger.info("Loaded %d pages from %s", len(pages), resolved.name)
    return pages


def run_ingestion(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    progress: ProgressFn | None = None,
) -> int:
    """Execute the whole pipeline and return the number of chunks indexed."""
    settings = settings or get_settings()
    report = progress or (lambda stage, fraction: None)

    report("Loading PDF", 0.05)
    pages = load_pdf(settings.pdf_path, settings)

    report("Chunking", 0.2)
    chunks = fixed_chunking(pages, settings)
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), settings.chunk_size, settings.chunk_overlap)

    embeddings = embeddings or get_embeddings(settings)
    report("Embedding", 0.3)
    vectors = embed_texts(
        embeddings,
        [c.page_content for c in chunks],
        batch_size=settings.embedding_batch_size,
        min_interval_s=settings.embedding_min_interval_s,
        max_retries=settings.embedding_max_retries,
        progress=lambda done, total: report("Embedding", 0.3 + 0.6 * done / total),
    )

    report("Saving index", 0.95)
    save_index(
        settings.index_dir,
        chunks,
        np.asarray(vectors, dtype=np.float32),
        {
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "source_file": settings.pdf_filename,
        },
    )
    report("Done", 1.0)
    return len(chunks)


def main() -> int:
    setup_logging()
    try:
        count = run_ingestion(progress=lambda stage, f: print(f"[{f * 100:5.1f}%] {stage}", flush=True))
    except (RAGError, ConfigurationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {count} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
