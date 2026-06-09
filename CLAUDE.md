# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

Requires Python 3.13+ and `uv`. On Windows, use Git Bash to run shell commands.

```bash
uv sync
cp .env.example .env  # then add your ANTHROPIC_API_KEY
```

## Running

```bash
# From repo root (Git Bash on Windows)
./run.sh

# Or manually
cd backend && uv run uvicorn app:app --reload --port 8000
```

Web UI: `http://localhost:8000` | API docs: `http://localhost:8000/docs`

## Testing

Tests live in `backend/tests/`. No server or API keys needed — all external dependencies are mocked.

```bash
# Run all tests
uv run pytest backend/tests/ -v

# Run a single test file
uv run pytest backend/tests/test_course_search_tool.py -v
uv run pytest backend/tests/test_ai_generator_tool_use.py -v
uv run pytest backend/tests/test_rag_content_queries.py -v

# Run tests matching a keyword
uv run pytest backend/tests/ -v -k "error"
```

Install dev dependencies first if pytest is not available:

```bash
uv sync --group dev
```

### Test files

| File | What it tests |
|---|---|
| `test_course_search_tool.py` | `CourseSearchTool.execute()` — search results, filters, error paths, source population |
| `test_ai_generator_tool_use.py` | `AIGenerator` two-call tool-use loop, message structure, error propagation |
| `test_rag_content_queries.py` | `RAGSystem.query()` end-to-end with mocked Anthropic + ChromaDB |

## Architecture

This is a full-stack RAG (Retrieval-Augmented Generation) chatbot. The FastAPI backend serves the static frontend from `../frontend` and exposes two endpoints: `POST /api/query` and `GET /api/courses`.

### Request flow

1. User query arrives at `app.py` → `RAGSystem.query()`
2. `RAGSystem` builds a prompt and calls `AIGenerator.generate_response()` with a `search_course_content` tool
3. Claude decides whether to invoke the tool; if it does, `ToolManager.execute_tool()` routes to `CourseSearchTool.execute()`
4. `CourseSearchTool` calls `VectorStore.search()`, which first resolves a fuzzy course name via semantic search on `course_catalog`, then queries `course_content` with optional metadata filters
5. Tool results are fed back to Claude for a final answer; sources are surfaced from `ToolManager.get_last_sources()`

### Key components

| File | Responsibility |
|---|---|
| `backend/rag_system.py` | Top-level orchestrator; wires all components together |
| `backend/ai_generator.py` | Anthropic API calls, tool-use loop, system prompt |
| `backend/vector_store.py` | ChromaDB wrapper; two collections: `course_catalog` (metadata) and `course_content` (chunks) |
| `backend/search_tools.py` | `Tool` ABC, `CourseSearchTool`, `ToolManager` registry |
| `backend/document_processor.py` | Parses `.txt`/`.pdf`/`.docx` course files; chunks text with sentence-aware overlap |
| `backend/session_manager.py` | In-memory conversation history keyed by session ID |
| `backend/models.py` | Pydantic models: `Course`, `Lesson`, `CourseChunk` |
| `backend/config.py` | Single `Config` dataclass; reads `.env` |

### Course document format

Documents in `docs/` must follow this header convention for `DocumentProcessor` to parse them correctly:

```
Course Title: <title>
Course Link: <url>
Course Instructor: <name>

Lesson 1: <title>
Lesson Link: <url>
<lesson content...>

Lesson 2: <title>
...
```

The course title doubles as the unique ID in ChromaDB. On startup, `app.py` loads all `.txt/.pdf/.docx` files from `../docs`, skipping already-indexed courses.

### Configuration knobs (`backend/config.py`)

- `ANTHROPIC_MODEL` — Claude model used for generation (default: `claude-sonnet-4-20250514`)
- `EMBEDDING_MODEL` — sentence-transformers model for ChromaDB embeddings (default: `all-MiniLM-L6-v2`)
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — text chunking parameters (800 / 100 chars)
- `MAX_RESULTS` — number of vector search results returned per query (5)
- `MAX_HISTORY` — conversation turns kept per session (2)
- `CHROMA_PATH` — local ChromaDB storage directory (`./chroma_db`, relative to `backend/`)
