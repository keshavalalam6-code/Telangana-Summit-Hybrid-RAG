"""Headless Streamlit test: drives the real app.py with fake models (no network, no key)."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT, requires_pdf


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.fixture()
def app_env(monkeypatch, tmp_path):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza" + "k" * 35)
    import rag.config

    rag.config.get_settings.cache_clear()
    fake = DeterministicFakeEmbedding(size=32)
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda *_: fake)
    monkeypatch.setattr("rag.ingestion.get_embeddings", lambda *_: fake)
    monkeypatch.setattr("rag.rag_chain.get_llm", lambda *_: GenericFakeChatModel(messages=iter([AIMessage(content="It was about 9.7 lakh crore (p. 1).")])))
    yield
    rag.config.get_settings.cache_clear()


def test_app_starts_without_index(app_env):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("No index yet" in i.value for i in at.info)


@requires_pdf
def test_build_index_then_ask(app_env):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    _button(at, "Build / Rebuild index").click().run()
    assert not at.exception and any("Indexed" in s.value for s in at.sidebar.success)

    at.text_input[0].set_value("What was the total investment?")
    _button(at, "Ask").click().run()
    assert not at.exception and not at.error
    assert any("9.7 lakh crore" in m.value for m in at.markdown)
    assert any("Sources" in e.label for e in at.expander)


def test_blank_question_warns_instead_of_crashing(app_env):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    _button(at, "Ask").click().run()
    assert not at.exception and any("type a question" in w.value.lower() for w in at.warning)
