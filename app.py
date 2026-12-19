"""STEP 3 - Streamlit application.   Run:  streamlit run app.py"""

from __future__ import annotations

import logging
import time

import streamlit as st

from rag.config import get_api_key, get_settings
from rag.exceptions import (
    ConfigurationError,
    IndexIntegrityError,
    IndexNotFoundError,
    RAGError,
)
from rag.ingestion import run_ingestion
from rag.logging_utils import setup_logging
from rag.rag_chain import RAGAssistant
from rag.retrieval import build_hybrid_retriever
from rag.store import index_exists

setup_logging()
logger = logging.getLogger("app")

MIN_SECONDS_BETWEEN_QUESTIONS = 2.0  # protects the free-tier quota from rapid repeat clicks

st.set_page_config(page_title="Invest Telangana RAG Assistant", page_icon="📊")
st.title("📊 Hybrid RAG Assistant")
st.caption("Ask questions about the Invest Telangana Global Summit 2026 report (BM25 + FAISS hybrid retrieval).")

try:
    settings = get_settings()
except ConfigurationError as exc:
    st.error(str(exc))
    st.stop()


@st.cache_resource(show_spinner="Loading index and models...")
def get_assistant() -> RAGAssistant:
    return RAGAssistant(build_hybrid_retriever(settings), settings=settings)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Setup")
    try:
        get_api_key()
        st.success("API key found")
    except ConfigurationError as exc:
        st.error(str(exc))

    if st.button("Build / Rebuild index", width="stretch"):
        bar = st.progress(0.0, text="Starting...")
        try:
            count = run_ingestion(settings, progress=lambda stage, frac: bar.progress(min(frac, 1.0), text=stage))
            get_assistant.clear()
            st.success(f"Indexed {count} chunks.")
        except RAGError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected ingestion error")
            st.error("Something went wrong while building the index. Check the terminal for details.")
        finally:
            bar.empty()

    st.markdown("---")
    st.write(f"**Chunking:** fixed, {settings.chunk_size} chars, {settings.chunk_overlap} overlap")
    st.write(f"**Hybrid weights:** BM25 {settings.bm25_weight} / vector {settings.vector_weight}")
    st.write(f"**Top-k per retriever:** {settings.top_k}")
    st.write(f"**Index ready:** {'yes' if index_exists(settings.index_dir) else 'no'}")

# ------------------------------------------------------------------ main form
if not index_exists(settings.index_dir):
    st.info("No index yet. Click **Build / Rebuild index** in the sidebar first.")

with st.form("ask_form", clear_on_submit=False):
    question = st.text_input("Your question", max_chars=settings.max_question_length, placeholder="What was the total investment announced?")
    submitted = st.form_submit_button("Ask")

if submitted:
    now = time.monotonic()
    if now - st.session_state.get("last_ask", 0.0) < MIN_SECONDS_BETWEEN_QUESTIONS:
        st.warning("Please wait a moment before asking again.")
    elif not question.strip():
        st.warning("Please type a question.")
    else:
        st.session_state["last_ask"] = now
        try:
            with st.spinner("Searching the report..."):
                result = get_assistant().ask(question)
            st.subheader("Answer")
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander(f"Sources ({len(result['sources'])} chunks)"):
                    for doc in result["sources"]:
                        st.markdown(f"**Page {doc.metadata.get('page', '?')}** · chunk {doc.metadata.get('chunk_id', '?')}")
                        st.text(doc.page_content)  # st.text never renders markdown/HTML
        except (IndexNotFoundError, IndexIntegrityError) as exc:
            get_assistant.clear()
            st.error(str(exc))
        except (RAGError, ConfigurationError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected error")
            st.error("Something went wrong. Please try again.")
