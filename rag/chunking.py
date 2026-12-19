"""Fixed-size chunking."""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

from rag.config import Settings, get_settings
from rag.exceptions import IngestionError

_NULLS = re.compile(r"\x00")
_SPACES = re.compile(r"[ \t\u00a0]+")


def clean_text(text: str) -> str:
    """Remove NUL bytes and collapse runs of spaces (PDF extraction artefacts)."""
    return _SPACES.sub(" ", _NULLS.sub("", text)).strip()


def fixed_chunking(pages: list[Document], settings: Settings | None = None) -> list[Document]:
    """Split page documents into fixed-size, overlapping character windows.

    ``CharacterTextSplitter(separator="")`` never looks for natural boundaries: it
    cuts every ``chunk_size`` characters and repeats the last ``chunk_overlap``
    characters at the start of the next chunk. That is exactly *fixed-size
    chunking*. Pages are split one at a time, so a chunk never crosses a page and
    always carries the right page number.

    Each output chunk gets a sequential ``chunk_id`` in its metadata.
    """
    settings = settings or get_settings()
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        is_separator_regex=False,
        add_start_index=True,
    )

    cleaned = [
        Document(page_content=clean_text(page.page_content), metadata=dict(page.metadata))
        for page in pages
        if page.page_content and page.page_content.strip()
    ]
    if not cleaned:
        raise IngestionError("The PDF has no extractable text (it may be a scanned image).")

    chunks = [c for c in splitter.split_documents(cleaned) if c.page_content.strip()]
    for chunk_id, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_id
    return chunks
