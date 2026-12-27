# System Architecture & Technical Reference — ResearchQA

This document describes the **actual implemented architecture** of **ResearchQA — Scientific Retrieval Benchmarking**.

---

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    User["Researcher / Reviewer Browser"] --> FE["React + Vite + Tailwind UI (127.0.0.1:5173)"]
    FE -->|"HTTP/JSON + CORS (VITE_API_BASE_URL)"| API["FastAPI REST API (/api/v1 on 127.0.0.1:8000)"]

    subgraph BackendServices["Backend Application Layer"]
        API --> Health["Health & Config Router"]
        API --> Corpus["Corpus Explorer Router"]
        API --> QA["Research QA & Retrieval Routers"]
        API --> Eval["Evaluation, Experiments & Human Validation Routers"]

        QA --> Safeguards["Validation & GlobalGeminiRateLimiter (>=6.05s)"]
        QA --> RAG["RAGPipeline & RetrievalManager"]
        Eval --> Artifacts["ArtifactRepository (Read-Only Cache)"]
        Eval --> HV["Blind Human Validation Service"]
    end

    subgraph Storage["Local Persistence & Retrieval Stores"]
        RAG --> SQLite[("SQLite DB: scientific_qa.db")]
        Corpus --> SQLite
        HV --> SQLite
        HV --> HVFiles["ofat_v2_human_annotations_submitted.json/.csv"]
        RAG --> FAISS_Default[("FAISS Indices: MiniLM (fixed/section/semantic)")]
        RAG --> FAISS_Alt[("FAISS Alt Index: BGE-small (section_aware)")]
        Artifacts --> JSONArtifacts["Frozen Step 4.1-5.2 JSON Reports"]
    end

    Safeguards -->|"Explicit User Request Only (Max 1 Gen or 1 Judge Call)"| Gemini["Google Gemini REST (gemini-3.5-flash-lite)"]
    RAG -->|"Offline Fallback"| Extractive["ExtractiveBaselineGenerator"]
```

---

## 2. Single-Question RAG & Optional Judging Workflow

```mermaid
sequenceDiagram
    participant U as User Browser (/ask)
    participant API as FastAPI (/api/v1/qa/ask)
    participant Val as Safeguards & Validation
    participant RM as RetrievalManager (BM25 / FAISS)
    participant Gen as Generator (Extractive or Paced Gemini)
    participant J as Explicit Judge (/api/v1/faithfulness/evaluate)

    U->>API: Submit question + paper_id + chunking/retrieval/embedding/K
    API->>Val: Validate compatibility matrix & FAISS index readiness
    alt Invalid Embedding + Chunking Combination
        Val-->>U: HTTP 400 Bad Request (no silent fallback)
    else Valid Configuration
        API->>RM: Paper-scoped retrieval (top_k chunks via IDSelectorArray/BM25/RRF)
        RM-->>API: Ranked candidates + retrieval latency
        API->>Gen: Build bounded context (max 1800 est. tokens) & generate
        alt Gemini Mode
            Gen->>Gen: GlobalGeminiRateLimiter (>= 6.05s spacing, max_retries=0)
        end
        Gen-->>API: Answer, [E1..Ek] citations, abstention flag, token usage
        API-->>U: Structured response (faithfulness_evaluated=false)
    end

    opt Explicit User Click: Evaluate Faithfulness
        U->>J: POST /api/v1/faithfulness/evaluate (Mock or Gemini Judge)
        J-->>U: Verdict, relevance, supported/unsupported claims, justification
    end
```

---

## 3. Retrieval & `IDSelectorArray` Dense Pipeline

```mermaid
flowchart LR
    Query["Question Query + Target paper_id"] --> Method{"Retrieval Method"}
    Method -->|"bm25"| BM25["Per-Paper BM25Scorer"]
    Method -->|"dense"| Dense["SentenceTransformer Query Vector"]
    Method -->|"hybrid"| Both["BM25 + Dense"]

    Dense --> Selector["Cached paper_id -> faiss.IDSelectorArray"]
    Selector -->|"Strict In-Paper Slot Filtering"| FAISS["FAISS IndexFlatIP Search(top_k)"]

    Both --> BM25
    Both --> Selector
    BM25 --> RRF["Reciprocal Rank Fusion (k=60)"]
    FAISS --> RRF

    BM25 --> Out["Top-K Ranked Candidates"]
    FAISS --> Out
    RRF --> Out
```

---

## 4. Controlled OFAT & Multi-Stage Evaluation Pipeline

```mermaid
flowchart TD
    Step41["Step 4.1: Frozen 3x3 Retrieval Matrix (606q) + Supplementary Multi-Chunk (70q)"]
    Step42["Step 4.2: Normalized Answer Evaluation (EM / Token F1 / Max-Over-Annotators)"]
    Step43["Step 4.3: LLM-as-a-Judge Schema + Blind Human Validation Worksheet (N=20)"]
    Step51["Step 5.1: 10 Deduplicated OFAT Configs (Groups A, B, C, D + D_dense_control)"]
    Step52["Step 5.2: Complete 200/200 Gen + 50/50 Judge + Dashboard Analysis JSON"]

    Step41 --> Step51
    Step42 --> Step51
    Step43 --> Step51
    Step51 --> Step52
```

- **Group A (Chunking):** `fixed`, `section_aware` (baseline), `semantic` (Hybrid RRF, MiniLM, K=5)
- **Group B (Retrieval Method):** `bm25`, `dense`, `hybrid` (baseline) (`section_aware`, MiniLM, K=5)
- **Group C (Top-K Depth):** `1`, `3`, `5` (baseline), `10` (`section_aware`, Hybrid RRF, MiniLM)
- **Group D & D Dense Control (Embedding):** `all-MiniLM-L6-v2` vs. `BAAI/bge-small-en-v1.5` under both Hybrid RRF and standalone Dense (`section_aware`, K=5)

---

## 5. SQLite Database Schema (`backend/data/scientific_qa.db`)

```mermaid
erDiagram
    PAPERS ||--o{ QUESTIONS : contains
    PAPERS ||--o{ CHUNKS : partitioned_into
    QUESTIONS ||--o{ GROUND_TRUTHS : has_annotations
    GROUND_TRUTHS ||--o{ CHUNK_EVIDENCE_MAPPINGS : aligned_to
    CHUNKS ||--o{ CHUNK_EVIDENCE_MAPPINGS : maps_evidence
    EXPERIMENTS ||--o{ EXPERIMENT_RESULTS : records
    QUESTIONS ||--o{ EXPERIMENT_RESULTS : evaluated_on
    EXPERIMENT_RESULTS ||--o| HUMAN_VALIDATION_SAMPLES : blind_reviewed_in
```

- **papers (175 rows):** `paper_id`, `title`, `abstract`, `full_sections_json`, `metadata_json`, `split`
- **questions (606 rows):** `question_id`, `paper_id`, `question_text`, `question_type`
- **ground_truths (1,061 rows):** `answer_id`, `question_id`, `reference_answer`, `answer_type`, `gold_evidence_spans_json`, `is_answerable`
- **chunks (18,028 rows):** `chunk_id`, `paper_id`, `chunking_strategy`, `chunk_index`, `section_title`, `content`, `token_count`
- **chunk_evidence_mappings:** `mapping_id`, `chunk_id`, `answer_id`, `overlap_ratio`, `is_gold_evidence`, `match_type` (`exact`, `high_overlap`, `partial_overlap`, `none`)
- **experiments (12 rows) & experiment_results (240 rows):** `exp_pilot_extractive_20_v1`, `exp_pilot_gemini_20_v1`, and 10 `exp_ofat_v2_*` configurations with per-question retrieval metrics, generated answers, EM, token F1, and faithfulness status/scores
- **human_validation_samples (0 rows currently):** Populated strictly after genuine blind human annotation sync (`/api/v1/human-validation/sync-db`)

---

## 6. API & Frontend Architecture Summary

- **FastAPI Backend (`backend/app/`):** 24 routes organized into 7 modular routers (`health`, `corpus`, `qa`, `retrieval`, `evaluation`, `experiments`, `human_validation`) backed by `ArtifactRepository`, `RAGService`, and `safeguards.py` (`GlobalGeminiRateLimiter`, secret redaction, strict `400` validation). See [backend/API_DOCS.md](../backend/API_DOCS.md).
- **React Frontend (`frontend/src/`):** Typed `apiClient`, collapsible Navy navigation sidebar (`Layout.tsx`), Recharts visualizations, loading skeletons, retryable error banners, and 8 functional routes (`/`, `/ask`, `/corpus`, `/retrieval`, `/answers`, `/faithfulness`, `/experiments`, `/human-validation`).

---

## 7. Startup & Cost Safety Guarantees
1. **Zero Startup API Calls:** Launching Uvicorn or `Start_Project.bat` performs only SQLite table/connection verification.
2. **No Auto-Execution of Bulk Experiments:** Bulk runners live strictly in `backend/scripts/*.py` CLI entrypoints.
3. **Explicit Opt-In Judging:** Live `/qa/ask` performs at most 1 generation request; faithfulness judging runs only on explicit `/faithfulness/evaluate` invocation.
4. **No Key Exposure:** API keys stay in `backend/.env` and are redacted from any error strings before reaching HTTP responses.
