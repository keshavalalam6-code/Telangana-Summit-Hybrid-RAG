"""STEP 2a - Hybrid retrieval: BM25 (keyword) + FAISS (semantic) with LangChain's EnsembleRetriever."""

from __future__ import annotations

import logging
import re

from langchain_classic.retrievers import (
    EnsembleRetriever,  # moved here in LangChain 1.x
)
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from rag.config import Settings, get_settings
from rag.exceptions import RetrievalError
from rag.models import get_embeddings
from rag.store import IndexData, load_index

logger = logging.getLogger(__name__)

# Keeps numbers such as "9.7" together and drops punctuation that would stop
# "MoU," from matching "MoU" (BM25's default tokenizer is a plain whitespace split).
_TOKEN = re.compile(r"\w+(?:\.\d+)?")

# Filler words carry no signal for keyword ranking and only add noise to BM25 scores.
_STOP_WORDS = frozenset(
    "a an and are as at be by did do does for from how in is it of on or that the this to was were what when where which who why with".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case, split into word/number tokens and drop stop words."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP_WORDS]


def build_vector_store(index: IndexData, embeddings: Embeddings) -> FAISS:
    """Create an in-memory FAISS store from vectors that were persisted as plain numpy data.

    ``normalize_L2=True`` makes L2 distance rank identically to cosine similarity.
    """
    pairs = [(doc.page_content, vector.tolist()) for doc, vector in zip(index.documents, index.vectors, strict=True)]
    return FAISS.from_embeddings(
        pairs,
        embeddings,
        metadatas=[doc.metadata for doc in index.documents],
        normalize_L2=True,
    )


def build_hybrid_retriever(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    index: IndexData | None = None,
) -> BaseRetriever:
    """Load the persisted index and return an ``EnsembleRetriever`` (BM25 + FAISS).

    ``EnsembleRetriever`` runs both retrievers and merges their rankings with
    weighted Reciprocal Rank Fusion, so exact-term matches and semantic matches
    both surface in the final list.
    """
    settings = settings or get_settings()
    embeddings = embeddings or get_embeddings(settings)
    index = index or load_index(settings.index_dir, expected={"embedding_model": settings.embedding_model})

    try:
        bm25 = BM25Retriever.from_documents(index.documents, preprocess_func=tokenize, k=settings.top_k)
        vector = build_vector_store(index, embeddings).as_retriever(search_kwargs={"k": settings.top_k})
        return EnsembleRetriever(
            retrievers=[bm25, vector],
            weights=[settings.bm25_weight, settings.vector_weight],
        )
    except Exception as exc:
        logger.error("Failed to build hybrid retriever", exc_info=exc)
        raise RetrievalError("Could not build the hybrid retriever from the stored index. Rebuild the index.") from exc
