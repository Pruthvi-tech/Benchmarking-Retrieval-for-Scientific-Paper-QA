# FastAPI Backend Documentation — Scientific-Paper QA RAG Benchmarking Platform

## 1. Windows PowerShell Startup Command

Run from the repository root (`E:\Major project`):

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Or from inside `E:\Major project\backend`:

```powershell
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Bulk Experiments Policy:** Starting the backend never triggers bulk experiments, never regenerates saved benchmark artifacts, and makes zero Gemini API calls on startup.
- **API Keys:** Configured via `backend/.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`) and never exposed in any API response or OpenAPI payload.

---

## 2. Base & Documentation URLs

- **Backend Base URL:** `http://127.0.0.1:8000`
- **API v1 Prefix:** `http://127.0.0.1:8000/api/v1`
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc Documentation:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON Schema:** `http://127.0.0.1:8000/openapi.json`

---

## 3. API Endpoint Inventory

### System & Health
- `GET /` — Service summary and documentation links.
- `GET /api/v1/health` — Database readiness & counts, FAISS index status, provider availability, and Gemini `6.05s` limiter interval.
- `GET /api/v1/config` — Supported chunking strategies, retrieval methods, embedding-chunking compatibility matrix, generation modes, and limits (no secrets).

### Corpus Explorer
- `GET /api/v1/corpus/stats` — Corpus paper/question/chunk counts, splits, and experiment counts.
- `GET /api/v1/corpus/papers` — Paginated, searchable (`?search=...&split=...&page=1&page_size=20`) paper listing.
- `GET /api/v1/corpus/papers/{paper_id}` — Paper abstract, full sections, metadata, and chunk counts by strategy.
- `GET /api/v1/corpus/papers/{paper_id}/questions` — Benchmark questions and multi-annotator ground truths for a paper.

### Research Question Answering
- `POST /api/v1/qa/ask` — Single-question retrieval + answer generation (`generation_mode`: `"extractive"` offline or `"gemini"` with global `6.05s` rate limiter, max 1 generation API call, zero automatic judge calls).

### Retrieval Analysis
- `POST /api/v1/retrieval/search` — Retrieval-only ranked evidence chunks and scores without invoking any generator or LLM.
- `GET /api/v1/retrieval/benchmarks` — Frozen Step 4.1 606-question benchmark matrix, supplementary multi-chunk matrix, and corrected OFAT retrieval results.
- `GET /api/v1/retrieval/comparisons` — OFAT Group A/B/C/D retrieval tables and before/after FAISS `IDSelectorArray` dense fix comparisons.

### Answer Evaluation & Faithfulness Analysis
- `GET /api/v1/evaluation/answers/benchmarks` — Step 4.2 answer benchmark matrix and per-config EM/F1/Precision/Recall summaries.
- `POST /api/v1/evaluation/answers/score` — Score a predicted answer against a frozen benchmark `question_id` or optional `custom_reference_answer` (distinguishes ungrounded custom questions cleanly).
- `GET /api/v1/faithfulness/saved` — Saved Step 4.3/5.1 LLM-as-a-Judge faithfulness sample summaries and individual verdicts.
- `POST /api/v1/faithfulness/evaluate` — Explicit, on-demand single-response faithfulness evaluation (rate-limited for `gemini`, also supports `"mock"`).

### Experiments & Step 5.2 Dashboard
- `GET /api/v1/experiments` — List all completed OFAT and historical pilot experiments.
- `GET /api/v1/experiments/{experiment_id}` — Full experiment config and aggregate metrics summary.
- `GET /api/v1/experiments/{experiment_id}/results` — Paginated per-question experiment results joined with question text and ground-truth references.
- `GET /api/v1/experiments/analysis/dashboard` — Served Step 5.2 research analysis dashboard JSON (`step5_2_research_analysis_dashboard.json`).
- `GET /api/v1/experiments/analysis/comparisons` — Group A/B/C/D comparisons, cross-dimensional tradeoffs, rankings, hypothesis checks, and research limitations.

### Blind Human Validation
- `GET /api/v1/human-validation/samples` — Blind annotation samples (all LLM judge fields stripped).
- `POST /api/v1/human-validation/samples/{sample_id}` — Save or update human faithfulness verdict, optional relevance (`0.0–1.0`), and notes (`ofat_v2_human_annotations_submitted.json` & `.csv`).
- `GET /api/v1/human-validation/agreement` — Human-vs-LLM Cohen's Kappa and paired comparisons strictly restricted to samples with submitted human labels (`pending_human_labels` when 0 submitted).
- `POST /api/v1/human-validation/sync-db` — Sync genuine submitted human-vs-LLM pairs to SQLite `human_validation_samples`.

---

## 4. Example Request & Response Payloads

### Retrieve Evidence Without LLM (`POST /api/v1/retrieval/search`)
Request:
```json
{
  "query": "What neural architecture is proposed for discourse relation recognition?",
  "paper_id": "1804.05918",
  "chunking_strategy": "section_aware",
  "retrieval_method": "hybrid",
  "embedding_model": "all-MiniLM-L6-v2",
  "top_k": 3
}
```
Response:
```json
{
  "query": "What neural architecture is proposed for discourse relation recognition?",
  "paper_id": "1804.05918",
  "chunking_strategy": "section_aware",
  "retrieval_method": "hybrid",
  "embedding_model": "all-MiniLM-L6-v2",
  "top_k": 3,
  "retrieval_latency_ms": 28.4,
  "candidates_count": 3,
  "candidates": [
    {
      "evidence_id": null,
      "chunk_id": "1804.05918_section_0003",
      "paper_id": "1804.05918",
      "section_title": "Implicit Discourse Relation Recognition",
      "rank": 1,
      "score": 0.032787,
      "truncated": false,
      "content": "..."
    }
  ],
  "retrieval_metrics": null
}
```

### Single-Question RAG (`POST /api/v1/qa/ask`)
Request (offline extractive example):
```json
{
  "question_text": "What discourse relations does it work best/worst for?",
  "paper_id": "1804.05918",
  "question_id": "f17ca24b135f9fe6bb25dc5084b13e1637ec7744",
  "chunking_strategy": "section_aware",
  "retrieval_method": "hybrid",
  "embedding_model": "all-MiniLM-L6-v2",
  "top_k": 5,
  "max_context_tokens": 1800,
  "generation_mode": "extractive"
}
```

### Invalid Embedding + Chunking Rejection (`400 Bad Request`)
Request (`BAAI/bge-small-en-v1.5` does not have a `fixed` FAISS index):
```json
{
  "question_text": "Test question",
  "paper_id": "1804.05918",
  "chunking_strategy": "fixed",
  "retrieval_method": "dense",
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "top_k": 5,
  "generation_mode": "extractive"
}
```
Response (`400 Bad Request`):
```json
{
  "detail": "Unsupported combination: embedding_model='BAAI/bge-small-en-v1.5' does not have a pre-built FAISS index for chunking_strategy='fixed'. Supported chunking strategies for 'BAAI/bge-small-en-v1.5': ['section_aware']."
}
```

---

## 5. Connecting the Frontend Dashboard (Step 6.2)

1. Start the FastAPI server on `http://127.0.0.1:8000`.
2. Default CORS already allows local dev origins (`http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:8501`, `http://127.0.0.1:8501`). Override via `CORS_ORIGINS="http://localhost:5173,..."` if using another port.
3. Frontend env variable (e.g. Vite `VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1` or Next.js `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1`).
4. On initial page load, query `/api/v1/health`, `/api/v1/config`, `/api/v1/corpus/stats`, and `/api/v1/experiments/analysis/dashboard` — all read-only, sub-second, and zero Gemini cost.
5. In the interactive QA playground, populate dropdowns strictly from `/api/v1/config` (`embedding_chunking_matrix`) so unsupported combinations are disabled cleanly and users can toggle `extractive` (instant, zero quota) vs. `gemini` (rate-limited). Only call `POST /api/v1/faithfulness/evaluate` on an explicit user button click ("Evaluate Faithfulness").
