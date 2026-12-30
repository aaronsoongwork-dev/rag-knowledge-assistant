# Enterprise Knowledge Assistant (RAG)

An AI assistant that answers employee questions from internal company documents (HR policies,
handbooks, SOPs, technical docs, product specs) and **cites the exact page or section** each fact
comes from. Built to practise the core techniques of Retrieval-Augmented Generation.

```
 upload ──► parse (PDF/DOCX/TXT/MD) ──► chunk (LangChain) ──► embed ──► Pinecone / local vectors
                                                     └──────────────► BM25 keyword index
 question ─► (follow-up? rewrite with history) ─► BM25 top-20 ─┐
                                               └► vector top-20 ┴► RRF fusion ─► Cohere rerank ─► top 6
                                                                         └► Claude + native citations ─► answer [1][2]
```

| Skill | Where it lives |
|---|---|
| Document processing (page / heading aware) | `app/ingestion/loaders.py` |
| Chunking with overlap + contextual chunk headers | `app/ingestion/chunker.py`, `Chunk.search_text` in `app/models.py` |
| Embeddings (Cohere, Pinecone Inference, local) | `app/embeddings.py` |
| Vector database (Pinecone serverless, local NumPy) | `app/vectorstore.py` |
| BM25 keyword search, written from scratch | `app/retrieval/bm25.py` |
| Reciprocal Rank Fusion | `app/retrieval/fusion.py` |
| Cross-encoder reranking (Cohere Rerank) | `app/retrieval/rerank.py` |
| Hybrid retrieval pipeline | `app/retrieval/retriever.py` |
| Citation grounding (Claude citations API) | `app/llm.py` |
| Follow-up questions / context management | `app/conversation.py`, `ClaudeLLM.rewrite_query` |
| Retrieval evaluation (Hit@1, Recall@k, MRR) | `app/evaluation.py`, `eval/run_eval.py` |
| API + web UI | `app/main.py`, `app/static/` |

## Quick start (Windows PowerShell)

```powershell
cd rag-knowledge-assistant
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

**Claude credentials** (needed for answers; search works without them): sign in with
`ant auth login` (Anthropic's CLI, a Claude Console account, no key to create), or put
`ANTHROPIC_API_KEY=...` in `.env`. Usage is billed to that Console organization.

**Optional keys** in `.env`: `PINECONE_API_KEY` (vector database) and `COHERE_API_KEY`
(embeddings + reranking). Without them the app still works end to end: a local vector store, an offline
hashing embedder and no reranker. For free semantic embeddings without Cohere, `pip install fastembed`
(downloads a ~130 MB model on first use).

```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, drop the files from `sample_docs/` onto the upload box, and ask:
"How many vacation days do new employees get?", then follow up with "What about part-timers?".
The **Search only** tab shows what BM25, vector and hybrid retrieval return, without calling Claude.

### Command line

```powershell
.\.venv\Scripts\python -m app.cli ingest sample_docs
.\.venv\Scripts\python -m app.cli search "lost laptop" --mode bm25
.\.venv\Scripts\python -m app.cli ask "What is the Atlas API rate limit?"
.\.venv\Scripts\python -m app.cli chat
.\.venv\Scripts\python -m app.cli status
```

### Tests and evaluation

```powershell
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python eval\run_eval.py --verbose
```

The tests run fully offline (no API keys, no network): Claude is replaced by a fake client that returns
real SDK response objects. The eval indexes `sample_docs/` into a temporary store and compares
retrievers on 22 labelled questions in `eval/dataset.json`. Add `--with-answers` to also ask Claude
every question and measure whether it cites the right document (this makes 22 paid API calls).

## How it works

**1. Ingestion.** PDFs are read page by page with PyMuPDF (text blocks keep paragraph structure,
hyphenated line breaks are re-joined). DOCX files are split at headings, with tables flattened to
`cell | cell` rows. Markdown splits at `#` headings and plain text at ALL-CAPS heading lines. Every
section keeps its page number or heading, so citations can say "p. 2" or "Paid time off". Files are
de-duplicated by SHA-256.

**2. Chunking.** LangChain's `RecursiveCharacterTextSplitter` (1000 characters, 150 overlap) splits
each section, preferring paragraph, line and sentence boundaries. Chunks never cross a page or heading.
For indexing, each chunk is prefixed with its file name and heading ("contextual chunk header"), which
helps when the body never names its topic.

**3. Indexing.** Chunk text lives in SQLite (`data/knowledge.db`), the source of truth. Vectors go to
Pinecone (index created on first upload, sized to the embedding model) or to a local exact-search
store. The BM25 index is rebuilt from SQLite at start-up and after every change. The app records which
embedding model built the index and refuses to mix models; switch models, then run
`python -m app.cli reindex`.

**4. Hybrid retrieval.** BM25 catches exact terms (error codes, product names, "429"); vectors catch
paraphrases ("work from home" and "remotely"). Their two top-20 lists are merged with **Reciprocal Rank
Fusion**: `score = Σ 1 / (60 + rank)`. RRF uses only ranks, so BM25 scores and cosine similarities
never need normalising. **Cohere Rerank**, a cross-encoder that reads query and passage together, then
re-orders the top 20 fused candidates, and the best 6 go to Claude.

**5. Grounded answers.** Each passage is sent to Claude as its own `document` block with
`citations: {enabled: true}`. The API returns text blocks whose citations point to a document index,
which maps back to the chunk. Every `[n]` in the UI therefore refers to a passage that was really
retrieved, with the quoted sentence shown under Sources. The system prompt tells Claude to answer only
from the documents and to say so when they don't contain the answer. If nothing is retrieved, Claude
is not called at all.

**6. Follow-ups.** The last 6 turns per session are kept in memory. A follow-up like "what about
contractors?" is first rewritten by Claude (low effort) into a standalone query, so retrieval
searches for the right thing; the history is also passed to the answer call so the reply reads
naturally.

**Model settings.** `claude-opus-5-5` with adaptive thinking (always on for this model) and
`effort: medium` for answers and `low` for query rewriting. Requests opt in to server-side refusal
fallbacks (`fallbacks: "default"`), so a safety decline is retried on a fallback model in the same
call. Turn this off with `USE_REFUSAL_FALLBACKS=false`. All settings are listed in `.env.example`.

## API

| Method | Path | Body / result |
|---|---|---|
| `GET` | `/api/status` | configuration, document and chunk counts |
| `GET` | `/api/documents` | indexed documents |
| `POST` | `/api/documents` | multipart `files` (one or more); per-file result |
| `DELETE` | `/api/documents/{id}` | removes the document from SQLite, vectors and BM25 |
| `POST` | `/api/search` | `{query, mode: hybrid|bm25|vector, rerank, top_k}` |
| `POST` | `/api/chat` | `{question, session_id?}` → answer, sources, retrieval details |
| `DELETE` | `/api/chat/{session_id}` | forget a conversation |
| `POST` | `/api/reindex` | re-embed every chunk |

Interactive docs at http://127.0.0.1:8000/docs.

## Ideas to extend it

- Stream answers to the UI (`client.beta.messages.stream`, `citations_delta` events).
- Metadata filters (department, document type) in Pinecone queries.
- Pinecone's sparse vectors instead of the in-process BM25 index, for millions of chunks.
- An LLM-judged faithfulness metric on top of the retrieval metrics.
- OCR for scanned PDFs.
- Access control: only retrieve chunks the employee is allowed to see.

The sample documents describe a fictional company, Lumenfield Labs, and are generated by
`scripts/make_sample_docs.py`.
