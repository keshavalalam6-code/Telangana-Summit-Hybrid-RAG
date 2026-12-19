"""Command line interface.

    python main.py ingest
    python main.py ask "What is the total investment announced at the summit?"
    python main.py ask "Which sectors had MoUs signed?" --sources
"""

from __future__ import annotations

import argparse
import sys

from rag.exceptions import RAGError
from rag.ingestion import run_ingestion
from rag.logging_utils import setup_logging
from rag.rag_chain import RAGAssistant
from rag.retrieval import build_hybrid_retriever
from rag.validation import sanitize_question


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid RAG assistant for the Invest Telangana Global Summit 2026 report.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Build the vector index from the PDF in data/")
    ask = sub.add_parser("ask", help="Ask a question about the report")
    ask.add_argument("question", help="Your question (quote it)")
    ask.add_argument("--sources", action="store_true", help="Also print the retrieved chunks")
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "ingest":
            count = run_ingestion(progress=lambda stage, f: print(f"[{f * 100:5.1f}%] {stage}", flush=True))
            print(f"Indexed {count} chunks.")
            return 0

        question = sanitize_question(args.question)  # fail fast, before touching the index or the network
        assistant = RAGAssistant(build_hybrid_retriever())
        result = assistant.ask(question)
        print(result["answer"])
        if args.sources:
            print("\n--- Sources ---")
            for doc in result["sources"]:
                print(f"[page {doc.metadata.get('page', '?')}, chunk {doc.metadata.get('chunk_id', '?')}] {doc.page_content[:200]!r}")
        return 0
    except RAGError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
