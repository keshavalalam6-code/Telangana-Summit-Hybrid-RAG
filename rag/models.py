"""Factories for the Gemini embedding and chat models (LangChain integrations)."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from rag.config import Settings, get_api_key, get_settings


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Gemini embedding model. The key is passed as a ``SecretStr`` and never logged."""
    settings = settings or get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=get_api_key(),
    )


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Gemini chat model with a deterministic temperature, timeout and bounded retries."""
    settings = settings or get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=get_api_key(),
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
