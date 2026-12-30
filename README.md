# Enterprise Knowledge Assistant (RAG)

An AI assistant that answers employee questions from internal company documents (HR policies,
handbooks, SOPs, technical docs, product specs) and **cites the exact page or section** each fact
comes from. Built to practise the core techniques of Retrieval-Augmented Generation.

```
 upload ──► parse (PDF/DOCX/TXT/MD) ──► chunk (LangChain) ──► embed ──► Pinecone / local vectors
                                                     └──────────────► BM25 keyword index
 question ─► (follow-up? rewrite with history) ─► BM25 top-20 ─┐
                                               └► vector top-20 ┴► RRF fusion ─► Cohere rerank ─► top 6
                                                                         └► Gemini + [n] citations ─► answer [1][2]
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
| Grounded answers with validated citations (Gemini) | `app/llm.py` |
| Follow-up questions / context management | `app/conversation.py`, `GeminiLLM.rewrite_query` |
| Retrieval evaluation (Hit@1, Recall@k, MRR) | `app/evaluation.py`, `eval/run_eval.py` |
| API + web UI | `app/main.py`, `app/static/` |

## Quick start (Windows PowerShell)

```powershell
cd rag-knowledge-assistant
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

**Gemini API key** (needed for answers; search works without it): create one in
[Google AI Studio](https://aistudio.google.com/apikey) and put `GEMINI_API_KEY=...` in `.env`
(`GOOGLE_API_KEY` also works). `.env` is git-ignored, so the key is never committed.

**Optional keys** in `.env`: `PINECONE_API_KEY` (vector database) and `COHERE_API_KEY`
(embeddings + reranking). Without them the app still works end to end: a local vector store, an offline
hashing embedder and no reranker. For free semantic embeddings without Cohere, `pip install fastembed`
(downloads a ~130 MB model on first use).

```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, drop the files from `sample_docs/` onto the upload box, and ask:
"How many vacation days do new employees get?", then follow up with "What about part-timers?".
The **Search only** tab shows what BM25, vector and hybrid retrieval return, without calling Gemini.

### Choosing a Gemini model

Set `GEMINI_MODEL` in `.env` (default: `gemini-3.8-flash`). Which models a key can use differs by
account, and Google retires older models for new users, so list what your key supports:

```powershell
.\.venv\Scripts\python -c "from google import genai; from app.config import load_settings; c = genai.Client(api_key=load_settings().gemini_api_key); [print(m.name) for m in c.models.list() if 'generateContent' in (m.supported_actions or [])]"
```

If a model returns *503 "experiencing high demand"*, that is temporary on Google's side: try again
later or switch to a lighter model such as `gemini-3.5-flash-lite`. A *404 "not found"* means the
name isn't available to your key. Restart the server after editing `.env`.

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

The 46 tests run fully offline (no API keys, no network): Gemini is replaced by a fake client that
returns real `google-genai` response objects. The eval indexes `sample_docs/` into a temporary store
and compares retrievers on 22 labelled questions in `eval/dataset.json`. Add `--with-answers` to also
ask Gemini every question and measure whether it cites the right document (this makes 22 Gemini API
calls).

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
`python -m app.cli reindex` (or click **Reindex now** in the sidebar).

**4. Hybrid retrieval.** BM25 catches exact terms (error codes, product names, "429"); vectors catch
paraphrases ("work from home" and "remotely"). Their two top-20 lists are merged with **Reciprocal Rank
Fusion**: `score = Σ 1 / (60 + rank)`. RRF uses only ranks, so BM25 scores and cosine similarities
never need normalising. **Cohere Rerank**, a cross-encoder that reads query and passage together, then
re-orders the top 20 fused candidates, and the best 6 go to Gemini.

**5. Grounded answers.** The retrieved passages are sent to Gemini numbered, as
`<source id="1" title="file (location)">…</source>`, and the system prompt tells it to answer only
from them and to cite each claim with `[n]`. The app then parses those markers:

- a marker counts only if every number in it is a real source id; anything else (such as `[2026]`)
  stays plain text, so a citation can never point at a passage that wasn't retrieved;
- sources are renumbered in the order they are first cited, and the UI shows the full passage for each;
- if nothing is retrieved, Gemini is not called at all, and if the documents don't hold the answer,
  the prompt makes it say so instead of guessing.

These citations are prompt-based: the model chooses which source to cite, so it can occasionally
attach a marker to the wrong passage. `eval/run_eval.py --with-answers` measures how often it cites the
expected document.

**6. Follow-ups.** The last 6 turns per session are kept in memory. A follow-up like "what about
contractors?" is first rewritten by Gemini into a standalone query, so retrieval searches for the
right thing; the history is also passed to the answer call so the reply reads naturally.

**Model settings.** `GEMINI_MODEL` selects the model and `ANSWER_MAX_TOKENS` (default 16000) caps
each answer; on thinking models that budget also covers the model's reasoning tokens. Requests that
Gemini blocks for safety are shown as declined, and are not added to the conversation history. All
settings are listed in `.env.example`.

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

- Stream answers to the UI (`client.models.generate_content_stream`).
- Quote the exact supporting sentence for each citation, not just the passage.
- Metadata filters (department, document type) in Pinecone queries.
- Pinecone's sparse vectors instead of the in-process BM25 index, for millions of chunks.
- An LLM-judged faithfulness metric on top of the retrieval metrics.
- OCR for scanned PDFs.
- Access control: only retrieve chunks the employee is allowed to see.

The sample documents describe a fictional company, Lumenfield Labs, and are generated by
`scripts/make_sample_docs.py`.
