# Project Architecture & Workflow

This project is a **LangGraph-powered natural-language-to-MongoDB chatbot** with a FastAPI web UI. It translates plain-English questions into MongoDB aggregation pipelines, validates and executes them safely against MongoDB, and summarizes the results using Google Gemini.

---

## 1. High-Level Architecture

The project is organized into three main layers:

1. **Offline Catalog Builder (`build_catalog.py`)**
   - Scans configured MongoDB databases (`DB_NAMES` or `DB_NAME` in `.env`).
   - Samples documents from each collection, infers field names, types, and common values, and builds a compact text "card" describing each collection.
   - Embeds each card using Gemini embeddings (`gemini-embedding-001`) and saves the index to `catalog.json`.
   - Supports optional `collection_descriptions.json` and `notes/<collection>.txt` for extra context.

2. **Agentic Query Engine (`agent.py`)**
   - Built with **LangGraph** (`StateGraph(State)` in `build_graph()`).
   - Uses **Google Gemini** (`ChatGoogleGenerativeAI` with fallback models configured via `LLM_MODEL` / `LLM_FALLBACK_MODELS`).
   - Connects to MongoDB via `pymongo` (`MongoClient`).

3. **Web Server & UI (`server.py` & `static/index.html`)**
   - **FastAPI** app served by **Uvicorn** on `http://127.0.0.1:8000`.
   - `GET /`: Serves `static/index.html`.
   - `GET /api/info`: Pings MongoDB and returns connection status, mode (`catalog` vs `single`), database/collection counts, and configured models.
   - `POST /api/ask`: Receives `{ "question": "..." }`, runs `graph.invoke(agent.initial_state(req.question))`, and returns the final answer, generated pipeline, selected collection, execution trace, and up to `PREVIEW_ROWS` (50) result documents.

---

## 2. LangGraph Workflow

The graph in `build_graph()` acts like an **assembly line with a built-in retry loop**:

```
START
 ├── (if catalog.json exists) ──> keywords ──> retrieve ──> choose ──┐
 └── (no catalog.json) ─────────> default_collection ───────────────┴──> generate
                                                                          │
                                                                          v
                                                                       validate
                                                                      /   │   \
                                            (ok) ──> execute <───────┘    │    └──> give_up ──> END
                                                    /   │   \             │         (max retries)
                                  (ok) ──> answer <┘    │    └────────────┘
                                            │           │    (error & attempts < MAX_ATTEMPTS)
                                            v           └──────────> generate (retry)
                                           END
```

### Step-by-Step Flow

1. **Pick the right collection**
   - **Multi-collection mode** (when `catalog.json` exists):
     - `keywords`: Extracts search keywords from your question.
     - `retrieve`: Embeds the query/keywords and finds the top `ROUTER_TOP_K` (default `5`) matching collections from `catalog.json`.
     - `choose`: Uses the LLM to pick the best collection from the candidates and records `route_reason`.
   - **Single-collection mode** (no `catalog.json`):
     - `default_collection`: Uses `COLLECTION_NAME` from `.env` and infers its schema.

2. **Write the MongoDB query (`generate`)**
   - The LLM looks at your question, the chosen collection's schema, and any optional `notes/<collection>.txt` (plus any previous error if retrying), then writes a MongoDB aggregation pipeline.

3. **Safety & sanity check (`validate`)**
   - Before touching the database, `static_check` verifies:
     - Only read-only stages in `ALLOWED_STAGES` (`$match`, `$group`, `$project`, `$sort`, `$limit`, etc.) are used.
     - Dangerous or cross-collection operators in `BLOCKED_OPERATORS` (`$out`, `$merge`, `$where`, `$function`, `$accumulator`, `$lookup`, `$graphLookup`, `$unionWith`) are blocked.
     - Field names exist in the known schema.
   - If validation fails and `attempts < MAX_ATTEMPTS` (default `3`), it loops back to `generate` with the error so the LLM can fix its mistake.

4. **Run the query (`execute`)**
   - Executes the aggregation pipeline on MongoDB with a server-side timeout (`MAX_TIME_MS = 8000` ms) and appends `DEFAULT_LIMIT = 100` if no `$limit` is present.
   - If MongoDB throws a `PyMongoError` or returns 0 results on the first try (`diagnose_empty`), it loops back to `generate` to retry with the feedback, up to `MAX_ATTEMPTS`.
   - If it still fails after `MAX_ATTEMPTS`, it routes to `give_up` and explains why.

5. **Write the final answer (`answer`)**
   - Once MongoDB returns the data, the LLM reads the results (up to `MAX_RESULT_CHARS = 30000`) and writes a clear, human-friendly answer to your question.
