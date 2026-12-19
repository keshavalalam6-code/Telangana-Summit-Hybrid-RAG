# Hybrid RAG Assistant (BM25 + FAISS) with Gemini and Streamlit

Question answering over the **Invest Telangana Global Summit 2026 Report** (PDF), built with LangChain.

| Step | What it does | Code |
| --- | --- | --- |
| 1. Ingestion | PDF → **fixed-size chunks** (1000 chars, 200 overlap) → Gemini embeddings → persisted index | `rag/ingestion.py`, `rag/chunking.py` |
| 2. Retrieval | **Hybrid**: BM25 (keywords) + FAISS (semantic) merged by LangChain `EnsembleRetriever` (weights 0.4 / 0.6) | `rag/retrieval.py`, `rag/rag_chain.py` |
| 3. UI | Streamlit app: build index, ask, see source pages | `app.py` |

> **Why hybrid?** BM25 is strong on exact names and numbers ("406 MW", "AdaniConneX"); vector search handles paraphrases ("which firm is building the biggest server farm?"). Combining both improves recall over either alone.

## Quick start (Windows / macOS / Linux, VS Code friendly)

```bash
# 1. open the folder in VS Code, then a terminal:
python -m venv venv
venv\Scripts\activate            # Windows (PowerShell: venv\Scripts\Activate.ps1)
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

# 2. add your free Gemini key (https://aistudio.google.com/apikey)
copy .env.example .env           # macOS/Linux: cp .env.example .env
# edit .env  ->  GOOGLE_API_KEY=your-key

# 3. build the index (once; the PDF is already in data/)
python -m rag.ingestion

# 4. run the app
streamlit run app.py             # opens http://localhost:8501
```

The sidebar button **Build / Rebuild index** does step 3 from the UI.

CLI alternatives:

```bash
python main.py ask "What is the total investment announced at the summit?" --sources
python query.py "Which sectors had MoUs signed?"
```

## Architecture

```
 INGESTION                                                QUERY
 PDF ─► PyPDFLoader (1 Document / page)                   question ─► sanitize_question
      ─► CharacterTextSplitter(separator="",                              │
         size=1000, overlap=200)  [fixed chunking]                        ▼
      ─► Gemini embeddings (batched + retry)             EnsembleRetriever  (weighted RRF)
      ─► index_store/                                     ├─ BM25Retriever      w=0.4
           chunks.json      (text + metadata)             └─ FAISS retriever    w=0.6
           embeddings.npy   (vectors, no pickle)                    │ top chunks
           manifest.json    (SHA-256 + settings)                    ▼
                                                      prompt | ChatGoogleGenerativeAI | StrOutputParser
                                                                    ▼
                                                           answer + source pages
```

### Project layout

```
app.py              Streamlit UI                 main.py / ingest.py / query.py   CLI
rag/
  config.py         settings + API key (env only, validated)
  exceptions.py     custom errors + safe provider-error translation
  validation.py     question sanitising / limits
  logging_utils.py  logging with secret redaction
  models.py         Gemini embedding + chat model factories
  chunking.py       fixed-size chunking
  embedding.py      batched embedding with throttling + backoff
  store.py          pickle-free index persistence + integrity checks
  ingestion.py      pipeline orchestration (python -m rag.ingestion)
  retrieval.py      BM25 + FAISS -> EnsembleRetriever
  rag_chain.py      prompt + LCEL answer chain + RAGAssistant
tests/              54 offline tests (no API key needed)
data/               the PDF            index_store/   generated, git-ignored
docs/ARCHITECTURE.md                   examples/sample_questions.md
```

## How it meets the evaluation criteria

**1. Task completeness**
Ingestion with fixed chunking, hybrid retrieval, grounded answer generation with page-level sources, and a Streamlit UI (build index, ask, view sources), plus a CLI, tests and CI.

**2. Secure coding**
- API key only from the environment (`.env` is git-ignored); held as `SecretStr`; redacted from logs.
- **No pickle.** LangChain's `FAISS.load_local` needs `allow_dangerous_deserialization=True` because it unpickles. This project stores vectors as `.npy` (`allow_pickle=False`) and text as JSON, then rebuilds FAISS in memory with `FAISS.from_embeddings`. A SHA-256 manifest detects corruption or tampering.
- PDF path checks: must be a `.pdf` inside `data/`, no `../` traversal or symlink escape, size limit.
- Question sanitising: control and invisible Unicode characters removed (hides prompt-injection payloads), length-limited.
- Prompt-injection hardening: context and question are delimited as data, closing tags in retrieved text are escaped, model is told to ignore instructions inside them.
- UI shows retrieved text with `st.text` (no markdown/HTML injection); users never see stack traces or raw provider errors.
- Simple cooldown between questions to protect the free-tier quota.

**3. Code modularity**
One responsibility per module (config, validation, chunking, embedding, storage, ingestion, retrieval, chain, UI). Models and retrievers are injected, so every layer is testable with fakes.

**4. Error handling**
`RAGError` hierarchy (`ConfigurationError`, `IngestionError`, `IndexNotFoundError`, `IndexIntegrityError`, `RetrievalError`, `GenerationError`, `InvalidQueryError`). Provider errors (bad key, 429 quota, wrong model, network) are translated into actionable messages; technical detail goes to the log only. Transient embedding errors are retried with exponential backoff; auth errors fail fast. Empty retrieval skips the LLM call. Empty/blocked model output is handled.

**5. Correct LangChain API usage**
- `PyPDFLoader`, `CharacterTextSplitter` (`langchain_text_splitters`), `BM25Retriever`, `FAISS`
- `EnsembleRetriever` imported from **`langchain_classic.retrievers`** (it was removed from `langchain.retrievers` in LangChain 1.0)
- `GoogleGenerativeAIEmbeddings` / `ChatGoogleGenerativeAI` from `langchain_google_genai`
- LCEL: `RunnableParallel | ChatPromptTemplate | llm | StrOutputParser`; retrievers called through the standard `.invoke()`

## Configuration

Secrets live in `.env`. Everything else has a default and can be overridden by environment variable (see `.env.example`).

| Setting | Default |
| --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` |
| `TOP_K` (per retriever) | `4` |
| `BM25_WEIGHT` / `VECTOR_WEIGHT` | `0.4` / `0.6` |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` |
| `LLM_MODEL` | `gemini-2.5-flash` |

Changing chunk size, overlap or the embedding model requires re-running ingestion (the app tells you if the index no longer matches).

## Tests

```bash
pip install -r requirements-dev.txt
pytest          # 54 tests, ~3 s, no API key or internet needed
ruff check .
```

Covered: fixed-chunk size/overlap, validation, path traversal, tamper detection, embedding retry logic, error translation, hybrid retrieval on the real PDF, prompt construction, and the Streamlit app driven headlessly.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `GOOGLE_API_KEY is not set` | Create `.env` from `.env.example` (no quotes or spaces around `=`). |
| `Vector index not found` | Run `python -m rag.ingestion` or click **Build / Rebuild index**. |
| `Gemini model not found` | Model names change; set `LLM_MODEL` / `EMBEDDING_MODEL` in `.env` to a currently available model. |
| `rate limit or quota reached` | Free tier limit. Wait a minute and retry (embedding already throttles itself). |
| `failed its integrity check` | The index changed or is corrupt. Rebuild it. |

## Limitations and ideas

- Fixed chunking can split a table row or sentence at a boundary; the 200-character overlap reduces but does not remove this. Semantic or recursive splitting would fix it (swap the splitter in `rag/chunking.py`).
- The index is kept in memory and rebuilt on start-up, which is fine for a report-sized document but not for thousands of pages.
- Possible extensions: reranking, multi-PDF support, chat history.

## Author

Keshava lalam — https://github.com/keshavalalam6-code/Telangana-Summit-Hybrid-RAG

