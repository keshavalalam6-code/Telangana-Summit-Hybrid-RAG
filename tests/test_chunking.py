import pytest
from langchain_core.documents import Document

from rag.chunking import clean_text, fixed_chunking
from rag.exceptions import IngestionError
from rag.ingestion import load_pdf
from tests.conftest import requires_pdf


def _pages(n_chars: int) -> list[Document]:
    return [Document(page_content="abcdefghij" * (n_chars // 10), metadata={"page": 1, "source": "x.pdf"})]


def test_chunks_never_exceed_size_and_overlap_exactly(settings):
    chunks = fixed_chunking(_pages(3000), settings)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= settings.chunk_size for c in chunks)
    # consecutive windows share exactly `chunk_overlap` characters
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.page_content[-settings.chunk_overlap :] == nxt.page_content[: settings.chunk_overlap]


def test_chunk_ids_sequential_and_page_kept(settings):
    pages = [Document(page_content="a" * 1500, metadata={"page": 1}), Document(page_content="b" * 1500, metadata={"page": 2})]
    chunks = fixed_chunking(pages, settings)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))
    assert {c.metadata["page"] for c in chunks} == {1, 2}
    assert all(set(c.page_content) in ({"a"}, {"b"}) for c in chunks)  # no chunk crosses a page


def test_empty_pdf_text_raises(settings):
    with pytest.raises(IngestionError):
        fixed_chunking([Document(page_content="   \n ", metadata={})], settings)


def test_clean_text_removes_nulls_and_extra_spaces():
    assert clean_text("a\x00b   c\u00a0d") == "ab c d"


@requires_pdf
def test_real_pdf_loads_and_chunks(settings):
    pages = load_pdf(settings.pdf_path, settings)
    assert [p.metadata["page"] for p in pages] == [1, 2, 3]
    assert all(p.metadata["source"].endswith(".pdf") and "/" not in p.metadata["source"] for p in pages)
    chunks = fixed_chunking(pages, settings)
    assert len(chunks) >= 3
    assert any("9.7 lakh crore" in c.page_content for c in chunks)
