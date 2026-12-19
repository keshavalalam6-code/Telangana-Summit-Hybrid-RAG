# Architecture and design decisions

## Data flow

1. **Load** - `PyPDFLoader` returns one `Document` per page. Metadata is reduced to `{source: <file name>, page: <1-based>}`; absolute paths are dropped so they cannot leak into the UI or logs.
2. **Fixed chunking** - `CharacterTextSplitter(separator="", chunk_size=1000, chunk_overlap=200)`. An empty separator disables natural-boundary splitting, giving true fixed-size windows (step = 800 characters). Pages are split independently so a chunk never spans two pages. Each chunk gets `chunk_id` and `start_index`.
3. **Embed** - `embed_texts` sends batches of 32 with a short pause between batches and retries transient errors (429/503/timeouts) with exponential backoff. Bad API keys fail immediately.
4. **Persist** - `chunks.json` + `embeddings.npy` + `manifest.json` (written last, atomically). The manifest records the embedding model, chunk settings and SHA-256 of both data files.
5. **Load** - hashes are verified, the embedding model must match the current setting, and FAISS is rebuilt in memory using `FAISS.from_embeddings(..., normalize_L2=True)`.
6. **Retrieve** - `EnsembleRetriever([BM25Retriever, FAISS retriever], weights=[0.4, 0.6])`. It merges the two ranked lists with weighted Reciprocal Rank Fusion and de-duplicates identical chunks.
7. **Generate** - retrieved chunks are formatted as `[Page N] text` inside `<context>` tags; `ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser`. Temperature is 0.

## Decisions

| Decision | Reason |
| --- | --- |
| No `FAISS.save_local` / `load_local` | They pickle the docstore; loading a modified file can run arbitrary code. Plain JSON + numpy removes that class of risk. |
| `langchain_classic` for `EnsembleRetriever` | The class no longer exists in `langchain.retrievers` in LangChain 1.x. |
| Custom BM25 tokenizer | Default is a whitespace split, so `MoU,` and `MoU` would not match. Ours lower-cases, strips punctuation, keeps decimals (`9.7`) and drops stop words. |
| Retrieval outside the LCEL chain | Lets an empty result return "not found" without spending an LLM call, and gives separate error handling for retrieval vs generation. |
| Weights 0.4 / 0.6 | Report questions mix exact figures (BM25) and paraphrases (vectors); semantic slightly favoured. Tunable via env. |
| `st.text` for sources | Retrieved PDF text is untrusted; `st.text` never interprets markdown or HTML. |

## Error model

All expected failures raise a `RAGError` subclass with a message that is safe to show. `translate_api_error` maps provider exceptions (key, quota, model, network) to those messages and logs the original with traceback. The UI catches `RAGError` and shows the message; anything else is logged and shown as a generic retry message.

## Testing strategy

Everything runs offline: `DeterministicFakeEmbedding` for vectors, `GenericFakeChatModel` for the LLM, `tmp_path` for the index, and `streamlit.testing.AppTest` for the UI. The reference PDF is used for realistic chunking and retrieval tests.
