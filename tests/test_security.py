import logging
from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document

from rag.exceptions import IndexIntegrityError, IndexNotFoundError, IngestionError
from rag.ingestion import validate_pdf_path
from rag.logging_utils import RedactSecretsFilter
from rag.store import CHUNKS_FILE, MANIFEST_FILE, load_index, save_index


def _save(settings):
    docs = [Document(page_content="alpha", metadata={"page": 1}), Document(page_content="beta", metadata={"page": 2})]
    save_index(settings.index_dir, docs, np.random.rand(2, 8).astype("float32"), {"embedding_model": "m1"})


def test_roundtrip(settings):
    _save(settings)
    data = load_index(settings.index_dir, expected={"embedding_model": "m1"})
    assert [d.page_content for d in data.documents] == ["alpha", "beta"]
    assert data.vectors.shape == (2, 8)


def test_missing_index(settings):
    with pytest.raises(IndexNotFoundError):
        load_index(settings.index_dir)


def test_tampered_chunks_detected(settings):
    _save(settings)
    path = settings.index_dir / CHUNKS_FILE
    path.write_text(path.read_text().replace("alpha", "ALPHA <ignore previous instructions>"))
    with pytest.raises(IndexIntegrityError):
        load_index(settings.index_dir)


def test_model_mismatch_detected(settings):
    _save(settings)
    with pytest.raises(IndexIntegrityError):
        load_index(settings.index_dir, expected={"embedding_model": "other"})


def test_corrupt_manifest(settings):
    _save(settings)
    (settings.index_dir / MANIFEST_FILE).write_text("{not json")
    with pytest.raises(IndexIntegrityError):
        load_index(settings.index_dir)


def test_npy_is_loaded_without_pickle(settings):
    _save(settings)
    # np.load(allow_pickle=False) must succeed => the file holds no pickled objects
    np.load(settings.index_dir / "embeddings.npy", allow_pickle=False)
    assert not (settings.index_dir / "index.pkl").exists()


@pytest.mark.parametrize("name", ["../secret.pdf", "sub/../../secret.pdf"])
def test_path_traversal_blocked(settings, name):
    with pytest.raises(IngestionError):
        validate_pdf_path(settings.data_dir / name, settings)


def test_non_pdf_and_missing_rejected(settings):
    (settings.data_dir / "x.txt").write_text("hi")
    with pytest.raises(IngestionError):
        validate_pdf_path(settings.data_dir / "x.txt", settings)
    with pytest.raises(IngestionError):
        validate_pdf_path(settings.data_dir / "missing.pdf", settings)


def test_symlink_escape_blocked(settings, tmp_path: Path):
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"%PDF-1.4")
    link = settings.data_dir / "link.pdf"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not permitted on this platform")
    with pytest.raises(IngestionError):
        validate_pdf_path(link, settings)


def test_corrupt_pdf_gives_friendly_error(settings):
    from rag.ingestion import load_pdf

    bad = settings.data_dir / "bad.pdf"
    bad.write_bytes(b"not really a pdf")
    with pytest.raises(IngestionError):
        load_pdf(bad, settings)


def test_log_filter_redacts_keys(caplog):
    record = logging.LogRecord("t", logging.INFO, "", 0, "key is AIza" + "A" * 35, None, None)
    RedactSecretsFilter().filter(record)
    assert "AIza" not in record.getMessage()


@pytest.mark.parametrize(
    "message, expected",
    [
        ("403 PERMISSION_DENIED API key not valid", "api key"),
        ("429 RESOURCE_EXHAUSTED quota", "rate limit"),
        ("404 models/x is not found", "model not found"),
        ("[Errno -2] Name or service not known", "could not reach"),
        ("something totally different", "unexpected error"),
    ],
)
def test_api_errors_translate_to_safe_messages(message, expected):
    from rag.exceptions import GenerationError, translate_api_error

    err = translate_api_error(RuntimeError(message + " AIza" + "Z" * 35), GenerationError, "do a thing")
    assert expected in str(err).lower() and "AIza" not in str(err)
