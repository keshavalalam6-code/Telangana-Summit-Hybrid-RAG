"""Index persistence without pickle.

LangChain's ``FAISS.save_local`` / ``load_local`` use pickle, which can execute
arbitrary code when a tampered file is loaded (hence the
``allow_dangerous_deserialization`` flag). This module avoids that entirely:

* ``chunks.json``      chunk text + metadata (plain JSON)
* ``embeddings.npy``   vectors, loaded with ``allow_pickle=False``
* ``manifest.json``    format version, model/chunk settings and SHA-256 of both files

The FAISS index is rebuilt in memory from the stored vectors on load (fast for a
report-sized corpus). Hashes detect accidental corruption and casual tampering;
they are not a substitute for file permissions on the index folder.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from rag.exceptions import IndexIntegrityError, IndexNotFoundError

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
CHUNKS_FILE = "chunks.json"
VECTORS_FILE = "embeddings.npy"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class IndexData:
    """Everything needed to rebuild the retrievers."""

    documents: list[Document]
    vectors: np.ndarray
    manifest: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, writer) -> None:
    """Write via a temp file in the same folder, then atomically replace."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def index_exists(index_dir: Path) -> bool:
    return all((index_dir / name).is_file() for name in (CHUNKS_FILE, VECTORS_FILE, MANIFEST_FILE))


def save_index(index_dir: Path, documents: list[Document], vectors: np.ndarray, settings_info: dict) -> None:
    """Persist chunks and vectors. The manifest is written last, so a crash mid-way leaves no valid index."""
    if len(documents) != len(vectors):
        raise ValueError("documents and vectors must have the same length")

    index_dir.mkdir(parents=True, exist_ok=True)
    payload = [{"text": d.page_content, "metadata": d.metadata} for d in documents]
    chunks_path, vectors_path, manifest_path = (index_dir / n for n in (CHUNKS_FILE, VECTORS_FILE, MANIFEST_FILE))

    _atomic_write(chunks_path, lambda h: h.write(json.dumps(payload, ensure_ascii=False, indent=1).encode("utf-8")))
    _atomic_write(vectors_path, lambda h: np.save(h, np.asarray(vectors, dtype=np.float32), allow_pickle=False))

    manifest = {
        "format_version": FORMAT_VERSION,
        "num_chunks": len(documents),
        "vector_dim": int(vectors.shape[1]) if len(vectors) else 0,
        "sha256": {CHUNKS_FILE: _sha256(chunks_path), VECTORS_FILE: _sha256(vectors_path)},
        **settings_info,
    }
    _atomic_write(manifest_path, lambda h: h.write(json.dumps(manifest, indent=2).encode("utf-8")))
    logger.info("Saved index with %d chunks to %s", len(documents), index_dir.name)


def load_index(index_dir: Path, *, expected: dict | None = None) -> IndexData:
    """Load and verify the index.

    ``expected`` (e.g. ``{"embedding_model": ...}``) must match the manifest, because
    query vectors from a different model would be meaningless against stored ones.
    """
    if not index_exists(index_dir):
        raise IndexNotFoundError("Vector index not found. Build it first (python -m rag.ingestion or the sidebar button).")

    try:
        manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexIntegrityError("The index manifest is unreadable. Rebuild the index.") from exc

    if manifest.get("format_version") != FORMAT_VERSION:
        raise IndexIntegrityError("The index was created by a different version. Rebuild the index.")

    for name in (CHUNKS_FILE, VECTORS_FILE):
        recorded = str(manifest.get("sha256", {}).get(name, ""))
        if not hmac.compare_digest(recorded, _sha256(index_dir / name)):
            raise IndexIntegrityError(f"{name} failed its integrity check (corrupt or modified). Rebuild the index.")

    for key, value in (expected or {}).items():
        if manifest.get(key) != value:
            raise IndexIntegrityError(
                f"The index was built with {key}={manifest.get(key)!r}, but the current setting is {value!r}. Rebuild the index."
            )

    try:
        raw = json.loads((index_dir / CHUNKS_FILE).read_text(encoding="utf-8"))
        vectors = np.load(index_dir / VECTORS_FILE, allow_pickle=False)
        documents = [Document(page_content=str(item["text"]), metadata=dict(item["metadata"])) for item in raw]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IndexIntegrityError("The index files are malformed. Rebuild the index.") from exc

    if vectors.ndim != 2 or len(vectors) != len(documents) or len(documents) != manifest.get("num_chunks"):
        raise IndexIntegrityError("The index files are inconsistent. Rebuild the index.")
    return IndexData(documents=documents, vectors=vectors, manifest=manifest)
