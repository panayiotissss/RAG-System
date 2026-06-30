# RAG-System

A retrieval-augmented generation (RAG) service for answering questions over company documentation. PDFs are ingested and embedded offline into a SQLite store; a FastAPI service then answers user questions using **module-scoped retrieval** — each question is restricted to only the documents the user is allowed to see — and generates answers with OpenAI GPT-4o, grounded strictly in the retrieved context.

The service is designed to be called by a backend (e.g. a C# application), which supplies the user, session, target modules, and the OpenAI API key per request.

---

## How it works

The system has two phases: an **offline ingestion** phase that builds the knowledge base, and an **online serving** phase that answers questions.

```mermaid
flowchart TD
    subgraph Ingestion["Offline ingestion — ingest.py"]
        A[PDFs in ./docs] --> B[Extract text<br/>PyMuPDF]
        B --> C[Sentence-aware chunking<br/>1000 chars / 200 overlap]
        C --> D[Embed chunks<br/>text-embedding-3-small]
        D --> E[(SQLite: chunks table)]
    end

    subgraph Serving["Online serving — main.py + rag.py"]
        F[Backend caller] -->|POST /ask| G[FastAPI]
        G --> H[Resolve modules → source files]
        H --> I[Embed question]
        E -. loaded into memory on startup .-> J[Cosine top-k retrieval]
        I --> J
        J --> K[Build prompt + recent history]
        K --> L[GPT-4o]
        L --> M[Answer]
        M --> G
        G --> N[(SQLite: sessions + messages)]
    end
```

**Module-scoped retrieval** is the core access-control idea: the `modules` table maps a module name to one or more source PDFs. When a question arrives tagged with `module_names`, only chunks from the mapped PDFs are eligible for retrieval, so a user can never get answers from documentation outside their requested modules.

---

## Features

- **PDF ingestion pipeline** — recursive PDF discovery, text extraction (PyMuPDF), sentence-aware chunking with overlap, and batch embedding.
- **Module-scoped retrieval** — questions are filtered to an allowed set of source documents before ranking.
- **Grounded answers** — the system prompt restricts the model to the supplied documentation and instructs it to decline when the answer isn't present.
- **Conversation memory** — recent turns are kept in memory and persisted to SQLite, with automatic crash recovery from the database.
- **API-key auth** — endpoints are protected by an internal API key via the `X-API-Key` header.
- **Daily rate limiting** — capped at 30 user messages per user per day.
- **Automatic retention cleanup** — a background scheduler deletes sessions and messages older than three months.
- **Resilient OpenAI calls** — exponential-backoff retries on rate-limit errors.
- **Logging** — to both a log file and stdout (visible in Docker Desktop).

---

## Tech stack

- **Python** + **FastAPI**
- **OpenAI** — `text-embedding-3-small` for embeddings, `gpt-4o` for generation
- **SQLite** — stores chunks, embeddings (as JSON), sessions, and messages
- **PyMuPDF (fitz)** — PDF text extraction
- **APScheduler** — scheduled retention cleanup
- **Tenacity** — retry logic
- **python-dotenv** — local environment loading

---

## Project structure

```
RAG-System/
├── ingest.py          # Offline pipeline: PDF → chunks → embeddings → SQLite
├── rag.py             # Retrieval + prompt building + OpenAI generation
├── main.py            # FastAPI app: /ask and /history endpoints
└── requirements.txt   # Dependencies
```

### Database schema

| Table | Purpose |
|-------|---------|
| `chunks` | Document chunks with their embeddings (`embedding_json`), source file, and chunk index. |
| `modules` | Maps `module_name` → `source_file`. Populated manually when adding a new PDF. |
| `sessions` | One row per conversation: session id, user, title, and module(s). |
| `messages` | Every user and assistant message, linked to a session. |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment variables

| Variable | Used by | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | `ingest.py` | OpenAI key for embedding documents during ingestion. |
| `INTERNAL_API_KEY` | `main.py` | Shared secret required in the `X-API-Key` header on every request. |
| `DB_PATH` | all | Path to the SQLite database. Defaults to `./chat.db` locally; `/app/data/chat.db` inside Docker. |

> **Why is the OpenAI key sent per request?** This service is packaged as a Docker container deployed on **each customer's own server**. Because the same image ships to every customer, no OpenAI key is baked into the image — instead, each customer's backend passes its own key with each `/ask` call. This keeps secrets out of the distributed image and lets every customer use (and pay for) their own OpenAI account. Only the offline ingestion step reads `OPENAI_API_KEY` from the environment, since ingestion is run when building the knowledge base, not by customers at runtime.

### 3. Ingest documents

Place your PDFs in a `./docs` folder (subfolders are searched recursively), then run:

```bash
python ingest.py
```

This extracts text, chunks it (1000 characters with 200-character overlap), embeds each chunk, creates the database tables, and stores everything in SQLite.

> After ingesting a new PDF, add the corresponding `module_name` → `source_file` rows to the `modules` table so the document becomes reachable through a module.

### 4. Run the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Chunks are loaded from the database into memory on startup.

---

## API

All endpoints require the header `X-API-Key: <INTERNAL_API_KEY>`.

### `POST /ask`

Ask a question scoped to one or more modules.

**Request body**

```json
{
  "user_id": 1,
  "session_id": 123,
  "question": "How do I configure the system?",
  "module_names": [],
  "openai_api_key": "sk-..."
}
```

**Response**

```json
{
  "answer": "..."
}
```

Notes:
- Questions are capped at **500 characters**.
- Each user is limited to **30 messages per day** (HTTP `429` when exceeded).
- If no relevant chunks are found for the requested modules, a fallback message is returned instead of calling the model.

### `GET /history/{user_id}`

Returns all of a user's sessions, each with its title, modules, and full message list ordered by time.

**Response (shape)**

```json
[
  {
    "session_id": 123,
    "title": "How do I configure the system?",
    "modulename": [],
    "created_at": "...",
    "messages": [
      { "role": "user", "content": "...", "created_at": "..." },
      { "role": "assistant", "content": "...", "created_at": "..." }
    ]
  }
]
```

---

## Retrieval details

- **Embedding model:** `text-embedding-3-small`
- **Chunking:** 1000 characters per chunk, 200-character overlap, split on sentence boundaries
- **Similarity:** cosine similarity computed in Python over all in-memory chunks
- **Top-k:** the 5 most similar chunks (after module filtering) are passed as context
- **History window:** the last 6 messages (≈3 turns) are included in the prompt
- **Generation:** `gpt-4o`, `temperature=0`, `max_tokens=600`

---

## Deployment notes

- The app is intended to run in **Docker** with a **persistent volume** mounted at `/app/data/chat.db`, so sessions and messages survive restarts.
- The ingested `chunks` can be baked into the image at build time, while `sessions` and `messages` are written at runtime.
- The retention scheduler runs every 30 days and removes data older than 3 months.

---

## License

No license specified.
