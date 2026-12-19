"""Shared fixtures. Everything here runs offline: fake embeddings, fake LLM, temp folders."""

from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import Settings  # noqa: E402

REAL_PDF = ROOT / "data" / "Invest Telangana Global Summit 2026 Report.pdf"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    if REAL_PDF.exists():
        shutil.copy(REAL_PDF, data_dir / REAL_PDF.name)
    return replace(Settings(), data_dir=data_dir, index_dir=tmp_path / "index", embedding_min_interval_s=0.0).validate()


@pytest.fixture()
def fake_embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=64)


requires_pdf = pytest.mark.skipif(not REAL_PDF.exists(), reason="reference PDF not present in data/")
