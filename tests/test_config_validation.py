from dataclasses import replace

import pytest

from rag.config import Settings, get_api_key
from rag.exceptions import ConfigurationError, InvalidQueryError
from rag.validation import sanitize_question


def test_defaults_are_valid():
    assert Settings().validate().chunk_size == 1000


@pytest.mark.parametrize(
    "changes",
    [{"chunk_overlap": 1000}, {"chunk_size": 50}, {"top_k": 0}, {"bm25_weight": 0.0}, {"pdf_filename": "../evil.pdf"}],
)
def test_invalid_settings_rejected(changes):
    with pytest.raises(ConfigurationError):
        replace(Settings(), **changes).validate()


def test_env_override_and_bad_number(monkeypatch):
    monkeypatch.setenv("TOP_K", "6")
    assert Settings.from_env().top_k == 6
    monkeypatch.setenv("TOP_K", "six")
    with pytest.raises(ConfigurationError):
        Settings.from_env()


def test_api_key_missing_and_secret_not_printed(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        get_api_key()
    monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "x" * 35)
    key = get_api_key()
    assert "AIza" not in repr(key) and "AIza" not in str(key)


def test_sanitize_ok_and_whitespace_collapsed():
    assert sanitize_question("  What   is\n the\ttotal? ") == "What is the total?"


@pytest.mark.parametrize("bad", ["", "   ", "ab", None, 123, "x" * 501])
def test_sanitize_rejects(bad):
    with pytest.raises(InvalidQueryError):
        sanitize_question(bad)


def test_sanitize_strips_control_and_invisible_chars():
    assert sanitize_question("Hello\x00 wor\u200bld\u202e?") == "Hello world?"
