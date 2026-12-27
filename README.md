# Benchmarking Retrieval for Scientific-Paper QA

**Benchmarking Retrieval for Scientific-Paper QA** is a reproducible, end-to-end scientific Retrieval-Augmented Generation (RAG) benchmarking platform and interactive web workbench built over the QASPER scientific-paper dataset. It evaluates how **document chunking strategies**, **retrieval algorithms**, **Top-K retrieval depth**, and **embedding models** affect evidence grounding, answer quality, faithfulness, context efficiency, and latency.

Phase 1 delivers a frozen 175-paper benchmark corpus, full-corpus (606-question) retrieval evaluation, a controlled One-Factor-at-a-Time (OFAT) RAG study across 10 configurations (`200` Gemini-generated answers and `50` automated judge audits), a FastAPI REST backend, and an academic React dashboard.

---

## 1. Project Overview

Evaluating retrieval modules in isolation does not reveal how downstream Large Language Models (LLMs) respond to fractured paragraph boundaries, varying packed token budgets, or missing scientific evidence. This benchmark system integrates:

- **Frozen Multi-Annotator Benchmark:** `175` QASPER papers, `606` questions, `1,061` human reference answers, and `18,028` indexed chunks stored in SQLite (`backend/data/scientific_qa.db`) and FAISS indices.
- **Controlled Experimental Pipeline:** Systematic OFAT experiments isolating chunking (`fixed`, `section_aware`, `semantic`), retrieval (`bm25`, `dense`, `hybrid`), Top-K (`1, 3, 5, 10`), and embeddings (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`).
- **Interactive Academic Web Application:** A clean, zero-startup-cost FastAPI + React/TypeScript workbench for browsing papers, running live Offline Extractive or rate-limited Gemini QA with evidence citations, inspecting retrieval rankings, and comparing saved experiments.

---

## 2. Problem Statement & Objectives

Scientific papers contain dense technical claims, equations, structured sections, and cross-paragraph tables/figures where arbitrary chunking can sever key context or flood prompts with noise.

**Phase-1 Objectives:**
1. Construct a deterministic, paper-scoped scientific QA benchmark corpus from QASPER (`175` papers, `606` questions) with automated evidence alignment mappings.
2. Quantify retrieval accuracy (`Recall@K`, `MRR`, `Hit@K`) across 3 chunking strategies and 3 retrieval paradigms on the full 606-question corpus, plus a supplementary multi-chunk coverage diagnostic.
3. Evaluate downstream answer quality (`Exact Match`, `Token F1`, `Precision`, `Recall`) and LLM-as-a-Judge faithfulness across 10 controlled OFAT configurations using a deterministic `20`-question stratified cohort (`seed=42`).
4. Deliver an offline-capable, rate-limit-protected web application packaged for one-click local demonstration on Windows.

---

## 3. System Architecture

```mermaid
flowchart TD
    User["Researcher / Reviewer Browser"] --> FE["Academic Web Frontend (React + Vite on 127.0.0.1:5173)"]
    FE -->|"HTTP/JSON + CORS (VITE_API_BASE_URL)"| API["FastAPI REST API (/api/v1 on 127.0.0.1:8000)"]

    subgraph Backend["Backend Application Layer"]
        API --> Health["Health & Config Endpoints"]
        API --> Corpus["Corpus Explorer Endpoints"]
        API --> QA["QA & Retrieval Endpoints"]
        API --> Eval["Evaluation & Experiment Endpoints"]

        QA --> Safeguards["Matrix Validation & GlobalGeminiRateLimiter (>= 6.05s)"]
        QA --> RAG["RAGPipeline & RetrievalManager"]
        Eval --> Artifacts["Saved Benchmark JSON Cache"]
    end

    subgraph Storage["Local Storage & Retrieval Stores"]
        RAG --> SQLite[("SQLite DB: scientific_qa.db")]
        Corpus --> SQLite
        RAG --> FAISS1[("FAISS MiniLM Indices: fixed / section_aware / semantic")]
        RAG --> FAISS2[("FAISS BGE Index: section_aware")]
        Artifacts --> JSON["Processed Benchmark & Dashboard Reports"]
    end

    Safeguards -->|"Explicit Request Only (Max 1 Call)"| Gemini["Google Gemini REST (gemini-3.5-flash-lite)"]
    RAG -->|"Offline Default"| Extractive["Offline Extractive Generator"]
```

For sequence diagrams, retrieval fusion details, and the SQLite ER schema, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 4. Key Features & Web Dashboard

- **Zero Startup LLM Usage:** Starting the backend or frontend performs only local database and index readiness checks—no background API calls or bulk runs trigger automatically.
- **Offline-First Operation:** Supports deterministic local retrieval (`BM25` + `FAISS`) and `Offline Extractive` question answering with zero API keys or internet access.
- **Free-Tier Gemini Safeguards:** Enforces a global `>= 6.05s` spacing between Gemini request starts, `temperature=0.0`, single-call limits on live `/ask` queries, and strict key redaction from errors and responses.
- **Strict Configuration Validation:** Rejects unsupported `(embedding_model, chunking_strategy)` combinations with `HTTP 400` rather than silently substituting another model.

### Academic Dashboard UI (7 Functional Pages)

Built with a warm ivory (`#F4F3ED`), off-white (`#FFFEFA`), forest green (`#287963`), and Georgia serif academic theme with horizontal top navigation and collapsed advanced diagnostics:

1. **Overview (`/`):** Corpus KPIs (`175` papers, `606` questions, `18,028` chunks, `10 / 10` configurations tested), Chunking & Retrieval comparison charts, best-observed pilot highlight, and collapsed research hypotheses & limitations.
2. **Ask Research AI (`/ask`):** Two-column workspace with searchable paper selection, benchmark/custom questions, chunking/retrieval/embedding/Top-K controls, Offline Extractive vs. Gemini toggle, clickable `[E1..Ek]` citations, EM/F1/Precision/Recall cards, ranked evidence passages, and collapsed telemetry + opt-in faithfulness check.
3. **Corpus (`/corpus`):** Paginated, searchable paper list with dataset split filtering, simplified metadata headers, abstracts, associated benchmark questions, **Ask Research AI** shortcuts, and collapsed full paper sections.
4. **Retrieval (`/retrieval`):** Interactive retrieval-only inspector (zero Gemini API calls) featuring a dynamic paper-scoped **Benchmark Question** dropdown (with custom query fallback and automatic stale-state clearing on paper change), expandable ranked passages, 606q retrieval charts, and collapsed dense bugfix diagnostics.
5. **Answers (`/answers`):** Pilot and human-reference EM/F1 cards, clear Exact Match explanation, 10-config answer quality chart, paginated per-question comparisons, and collapsed custom scorer & baseline progression.
6. **Faithfulness (`/faithfulness`):** Four aggregate faithfulness metric cards, readable configuration summary table, expandable per-sample judge rationales and claim breakdowns, and a concise disclosure that Gemini handled both generation and judging without independent human verification. *(Note: The standalone Human Validation frontend route was removed in Phase 1; `/human-validation` redirects safely to `/faithfulness`, while backend human-validation infrastructure remains intact for Phase 2.)*
7. **Experiments (`/experiments`):** Readable, sortable configuration matrix (`Chunking`, `Retrieval`, `Embedding`, `Top-K`, `Recall@K`, `MRR`, `EM`, `F1`), up-to-4 side-by-side comparison cards, CSV export, clear 606q retrieval vs. 20q generation scope distinction, and collapsed token usage & context-size scatter analysis.

---

## 5. Technology Stack

- **Backend:** Python 3.13, FastAPI (`>=0.115.0`), Uvicorn (`>=0.30.0`), Pydantic v2 (`>=2.8.0`), SQLAlchemy (`>=2.0.30`), SQLite
- **Retrieval & ML:** `rank-bm25`, `faiss-cpu`, `sentence-transformers`, `torch`, `numpy`, `pandas`, `scikit-learn`
- **Generation & Judging:** Deterministic local extractive generator (`lexical_sentence_extractive_v1`), Google Gemini REST (`gemini-3.5-flash-lite`)
- **Frontend:** React 18, TypeScript (`5.6`), Vite (`5.4`), Tailwind CSS (`3.4`), Recharts (`2.13`), Lucide React, React Router v6, Vitest

---

## 6. Chunking Strategies, Retrieval Methods & Embeddings

### Chunking Strategies (`18,028` Total Chunks)
| Strategy | Implementation | Total Chunks | Mean Context at K=5, Budget=1,800 (20q) |
|---|---|---:|---:|
| **Fixed-size (`fixed`)** | ~512-token windows with 50-token overlap | 1,963 | `3.0` chunks / `1,717.6` est. tokens |
| **Section-aware (`section_aware`)** | Preserves paper section boundaries & headings | 3,407 | `4.9` chunks / `1,440.2` est. tokens |
| **Semantic (`semantic`)** | Embedding similarity segmentation across sentences | 12,658 | `5.0` chunks / `485.1` est. tokens |

### Retrieval Methods (Within-Paper Scoped)
- **BM25 (`bm25`):** Lexical per-paper sparse ranking via `rank-bm25`.
- **Dense FAISS (`dense`):** Inner-product cosine search over normalized vectors filtered strictly to the target paper via cached per-paper `faiss.IDSelectorArray`.
- **Hybrid RRF (`hybrid`):** Reciprocal Rank Fusion (`k=60`) combining BM25 and Dense rankings.

### Embedding Models
- **`all-MiniLM-L6-v2` (384-dim):** Indexed across `fixed`, `section_aware`, and `semantic` strategies.
- **`BAAI/bge-small-en-v1.5` (384-dim):** Indexed for `section_aware` in `backend/data/faiss_indices_alt/BAAI_bge-small-en-v1.5/`.

---

## 7. QASPER Dataset Statistics

Source: **Allen Institute for AI (`allenai/qasper`, v0.3 dev partition)**, deterministically sampled by sorted `paper_id`:

- **Papers:** `175` (`2,181` sections, `8,525` paragraphs)
- **Questions:** `606` (`319` extractive, `138` abstractive, `94` unanswerable, `55` yes/no by primary category)
- **Human Reference Answers:** `1,061` annotations (`563` extractive, `265` abstractive, `121` yes/no, `112` unanswerable) and `1,560` gold evidence spans (`556` / `91.75%` questions carry gold evidence spans)
- **Retrieval Evaluation Cohorts (`606` total):**
  - `50` globally unanswerable questions + `556` answerable questions
  - `2` tabular body-alignment failures excluded across chunkers
  - Strategy-specific single-chunk broad eligible counts: `554` (`fixed`), `553` (`section_aware`), `484` (`semantic`)
  - **Common Single-Chunk Broad Cohort:** `N = 484` (questions eligible under all 3 chunking strategies)
  - **Semantic-Fragmented Multi-Chunk Diagnostic:** `N = 70` (`Fixed Broad - Semantic Broad`)
- **Controlled LLM Generation Cohort:** Deterministic stratified `seed=42` sample of `20` questions (`17` answerable, `3` unanswerable; `14` in the common single-chunk broad cohort).

---

## 8. Evaluation Metrics

- **Retrieval Metrics:** `Recall@K`, `Hit@K`, and `MRR` (`K=1, 3, 5, 10`) under *Tier-1 Strict* (exact span match) and *Tier-2 Broad* (exact + high-overlap supporting chunks) definitions, plus supplementary multi-chunk coverage (`Cov_max@K`, `Cov_union@K`, per-annotator greedy reference).
- **Answer Quality Metrics:** Normalized QASPER/SQuAD **Exact Match (EM)**, token **F1**, **Precision**, and **Recall**, aggregated max-over-annotators across all four answer categories. On `N=446` multi-annotator questions, human leave-one-out inter-annotator reference agreement measures `EM = 0.2444` and `F1 = 0.4523` (reported as a descriptive reference distribution, not a strict ceiling).
- **Faithfulness & Relevance Metrics:** Automated LLM-as-a-Judge verdicts (`FAITHFUL=1.0`, `PARTIALLY_FAITHFUL=0.5`, `UNFAITHFUL=0.0`), relevance (`0.0–1.0`), and claim-level support citations.

---

## 9. Actual Benchmark Results

> **Cohort Scope Distinction:** Retrieval metrics (`Recall@K`, `MRR`) below are evaluated on the **full 606-question corpus (`N=484` common single-chunk broad cohort)**, whereas answer quality (`EM`, `F1`), context token volume, and abstention counts come from the **20-question stratified generation pilot (`seed=42`, `gemini-3.5-flash-lite`, `temperature=0.0`, `max_context_tokens=1800`)**.

### Controlled OFAT Matrix (10 Configurations · 200 Generations · 50 Automated Judge Audits)

| Chunking | Retrieval | Embedding | Top-K | 606q C-484 Recall@K | 606q C-484 MRR | 20q Ctx Tokens | 20q EM | 20q F1 | Answered / Abstained |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-size | Hybrid RRF | MiniLM-L6-v2 | 5 | `0.5875` | `0.7000` | `1,717.6` | `0.30` | `0.3861` | `12 / 8` |
| Section-aware *(Baseline)* | Hybrid RRF | MiniLM-L6-v2 | 5 | `0.4137` | `0.4747` | `1,440.2` | `0.25` | `0.3619` | `13 / 7` |
| Section-aware | Hybrid RRF | MiniLM-L6-v2 | 10 | `0.7008` | `0.4985` | `1,650.8` | `0.25` | `0.3545` | `13 / 7` |
| Section-aware | BM25 | MiniLM-L6-v2 | 5 | `0.5104` | `0.5727` | `1,454.1` | `0.25` | `0.3337` | `14 / 6` |
| Section-aware | Hybrid RRF | MiniLM-L6-v2 | 3 | `0.2634` | `0.4428` | `896.7` | `0.25` | `0.3208` | `12 / 8` |
| Section-aware | Hybrid RRF | MiniLM-L6-v2 | 1 | `0.0986` | `0.3182` | `325.2` | `0.25` | `0.3020` | `7 / 13` |
| Section-aware | Hybrid RRF | BGE-small-en-v1.5 | 5 | `0.4100` | `0.4752` | `1,395.8` | `0.20` | `0.2934` | `12 / 8` |
| Semantic | Hybrid RRF | MiniLM-L6-v2 | 5 | `0.1648` | `0.2117` | `485.1` | `0.25` | `0.2914` | `8 / 12` |
| Section-aware | Dense FAISS | BGE-small-en-v1.5 | 5 | `0.2822` | `0.3458` | `1,360.0` | `0.20` | `0.2571` | `8 / 12` |
| Section-aware | Dense FAISS | MiniLM-L6-v2 | 5 | `0.2791` | `0.3472` | `1,413.8` | `0.20` | `0.2547` | `8 / 12` |

### Key Measured Takeaways
- **FAISS `IDSelectorArray` Scoping Fix:** Filtering FAISS dense search strictly within each target paper raised strategy-eligible MiniLM dense Recall@5 from `0.0163` to `0.2703` (`+0.2540`) and BGE dense Recall@5 from `0.0201` to `0.2740` (`+0.2539`).
- **Sparse vs. Dense vs. Hybrid:** Even post-fix, lexical **BM25** (`Recall@5=0.5104`, `MRR=0.5727`) and **Hybrid RRF** (`Recall@5=0.4137`, `20q F1=0.3619`) outperformed standalone **Dense** (`Recall@5=0.2791`, `20q F1=0.2547`) on scientific terminology.
- **Top-K Depth vs. Prompt Budget:** Increasing `K=1 -> 10` boosted 606q Recall@K monotonically (`0.0986 -> 0.7008`), while 20q F1 peaked at **`K=5` (`0.3619`)** before tapering slightly at `K=10` (`0.3545`) due to `1,800`-token budget truncation.
- **Token Capacity Confound:** Fixed chunking led on 20q EM (`0.30`) and F1 (`0.3861`), aided by ~1.19x–3.54x larger packed prompt context (`1,717.6` tokens vs. `1,440.2` section-aware and `485.1` semantic).
- **20q Generator Progression:** Offline Extractive Baseline (`EM=0.00`, `F1=0.0507`) &rarr; Pre-Fix Gemini Pilot (`EM=0.20`, `F1=0.2900`) &rarr; Post-Fix Gemini Baseline (`EM=0.25`, `F1=0.3619`).

---

## 10. Folder Structure

```text
├── Start_Project.bat                # One-click Windows production startup script
├── Stop_Project.bat                 # Safe PID-verified Windows shutdown script
├── README.md                        # Project overview, benchmarks & setup documentation
├── DEMO_GUIDE.md                    # Demonstration walkthrough (online & offline)
├── .gitignore                       # Excludes secrets, venvs, node_modules, DBs & raw/index binaries
├── docs/
│   └── ARCHITECTURE.md              # System diagrams, RAG flow & SQLite ER schema
├── scripts/
│   └── project_launcher.py          # Windows health check & process supervisor
├── backend/
│   ├── API_DOCS.md                  # FastAPI endpoints & payload examples
│   ├── requirements.txt             # Python dependencies
│   ├── .env.example                 # Placeholder backend environment template
│   ├── app/
│   │   ├── main.py                  # FastAPI application entrypoint
│   │   ├── config.py                # Pydantic settings & compatibility matrix
│   │   ├── api/endpoints/           # 7 modular routers (health, corpus, qa, retrieval, evaluation, experiments, human_validation)
│   │   ├── core/                    # chunking, dataset, retrieval, generation, evaluation, experiments
│   │   ├── db/                      # SQLAlchemy models & session management
│   │   ├── schemas/                 # Request & response schemas
│   │   └── services/                # Safeguards, rate limiter, RAG & artifact services
│   ├── data/                        # Local SQLite DB, QASPER raw/processed files & FAISS indices (ignored by Git)
│   ├── scripts/                     # CLI corpus prep, index builders & experiment runners
│   └── tests/                       # 16 backend unit & integration test suites
└── frontend/
    ├── .env.example                 # Placeholder frontend environment template
    ├── index.html                   # HTML shell & Scholar Desk page title
    ├── package.json                 # React, Vite, Tailwind CSS, Recharts & Vitest manifest
    ├── package-lock.json            # Locked npm dependency tree
    ├── tailwind.config.js           # Scholar Desk palette & typography configuration
    └── src/
        ├── App.tsx                  # 7 Scholar Desk routes + /human-validation redirect
        ├── api/client.ts            # Typed REST client
        ├── components/              # Layout navbar, MetricCard, InfoTooltip & StatePanels
        ├── pages/                   # Overview, Ask, Corpus, Retrieval, Answers, Faithfulness, Experiments
        ├── types/api.ts             # TypeScript API contracts
        ├── utils/formatters.ts      # Readable config label & strategy formatters
        └── test/App.test.tsx        # Vitest integration tests
```

---

## 11. Installation & Data Reproduction

### Prerequisites
- **Python:** 3.11+ (verified on Python 3.13)
- **Node.js & npm:** Node.js LTS (`v20+`) with `npm`

### 1. Clone & Set Up Backend Environment
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### 2. Set Up Frontend Dependencies & Build Production Bundle
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

### 3. Environment Variables (Keep Real Keys Out of Git)
Copy the template files before running locally:
```powershell
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```
- In **`frontend/.env`**: `VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1`
- In **`backend/.env`**: Keep `GENERATOR_PROVIDER=mock` for purely offline operation, or set `GENERATOR_PROVIDER=gemini` and add your local `GEMINI_API_KEY=<your-key>`. **Never commit `.env` files.**

### 4. Reproducing Datasets, Database & Indices (When Starting from a Clean Clone)
Because raw QASPER archives, SQLite binaries, and FAISS indices are excluded from Git by `.gitignore`, regenerate them locally from AllenAI QASPER using the CLI scripts in `backend/scripts/`:
```powershell
.venv\Scripts\python.exe backend\scripts\prepare_qasper_benchmark.py
.venv\Scripts\python.exe backend\scripts\generate_all_chunks.py
.venv\Scripts\python.exe backend\scripts\ingest_benchmark.py
.venv\Scripts\python.exe backend\scripts\build_faiss_indices.py
.venv\Scripts\python.exe backend\scripts\build_alt_embedding_index.py
```
Embedding weights (`all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`) download automatically on first use to your local Hugging Face cache (`~/.cache/huggingface`).

---

## 12. Windows Startup & Shutdown

### One-Click Launcher
- **Start:** Double-click **`Start_Project.bat`** (or execute it in PowerShell). It checks `.venv`, SQLite readiness, `node.exe`, and `frontend/dist/index.html`, starts FastAPI (`127.0.0.1:8000`) and Vite Preview (`127.0.0.1:5173`), verifies health checks, and opens the browser.
- **Stop:** Double-click **`Stop_Project.bat`** to terminate only the tracked project processes cleanly without removing database records or logs.

### Manual PowerShell Commands
```powershell
# Terminal 1 — FastAPI Backend
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend Preview (Production Build)
npm --prefix frontend run preview -- --host 127.0.0.1 --port 5173
```

---

## 13. Phase-1 Achievements

- Built a reproducible 175-paper, 606-question scientific QA benchmark in SQLite + FAISS across 3 chunking strategies (`18,028` chunks) and 2 lightweight CPU embedding models.
- Diagnosed and resolved cross-paper FAISS filtering via per-paper `faiss.IDSelectorArray`, recovering `+0.254` absolute dense Recall@5 across the 606-question benchmark.
- Completed all 10 controlled OFAT configurations (`200 / 200` Gemini generations, `50 / 50` faithfulness judge audits) with `426,842` tracked cumulative tokens and full per-question evaluation storage.
- Delivered a 7-page academic web application with zero startup API usage, rate-limited Gemini integration, offline extractive fallback, dynamic paper-scoped retrieval question selection, and one-click Windows launchers.

---

## 14. Research Limitations

1. **Retrieval vs. Generation Scale:** Retrieval experiments evaluate all `606` questions (`N=484` common cohort), whereas Gemini generation runs cover `20` stratified questions (`seed=42`) to fit free-tier RPD quotas.
2. **Packed Context Volume Difference:** At `K=5, budget=1800`, Fixed chunks pack `1,717.6` tokens vs. `1,440.2` (Section-aware) and `485.1` (Semantic), influencing generation F1 alongside chunk boundaries.
3. **Same-Model Automated Judging:** Gemini (`gemini-3.5-flash-lite`) was used for both generation and judging. Ratings are automated and not independently human-verified.
4. **Small Audit Sample:** `N=5` audited questions per configuration (`50 / 200` responses total).
5. **Within-Paper Scope & Alignment Limits:** Following QASPER's formulation, retrieval searches within each target arXiv paper; `50` questions are globally unanswerable, `2` tabular questions fail body-chunk alignment, and `70` answerable questions fragment across multiple semantic chunks.

---

## 15. Proposed Phase-2 Improvements

- **Independent Human Validation Study:** Collect genuine blind expert annotations using the existing backend `/api/v1/human-validation` workflow and compute Cohen's Kappa against automated judge verdicts.
- **Cross-Family Faithfulness Auditing:** Evaluate generated answers with an independent model family to eliminate same-model leniency bias.
- **Matched-Token-Budget Generation Study:** Compare Fixed, Section-aware, and Semantic chunking under equal packed token budgets during LLM generation (extending the retrieval multi-chunk matched-budget methodology).
- **Full-Corpus Generation Expansion:** Scale controlled answer evaluation beyond the 20-question pilot (`50–100+` questions) and explore cross-paper open-corpus retrieval.
