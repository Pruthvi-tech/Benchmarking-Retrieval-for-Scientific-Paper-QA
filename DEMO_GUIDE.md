# Faculty Demonstration Guide — ResearchQA

A step-by-step live walkthrough script (~8–10 minutes) showcasing every implemented layer of **Benchmarking Retrieval for Scientific-Paper QA (ResearchQA)**.

---

## Pre-Demo Checklist
1. Double-click **`Start_Project.bat`** in `E:\Major project`.
   - Confirm terminal prints `[OK]` for both Backend (`http://127.0.0.1:8000`) and Frontend (`http://127.0.0.1:5173`), then opens `http://127.0.0.1:5173` automatically.
   - Verify the top-right green badge reads **`API Connected (175 papers)`**.
2. **(Optional Offline Demo Preparation):** If internet or Gemini free-tier quota is unavailable during the presentation, keep **Offline Extractive** selected on *Ask Research AI* and **Mock Judge (Offline Test)** for the explicit faithfulness button. All 8 pages, 606q benchmarks, 10 OFAT results, retrieval-only search, and blind validation work 100% offline.

---

## Live Demonstration Sequence

### Step 1 — Overview Dashboard (`/`)
- Point out the live KPI cards loaded directly from SQLite and saved artifacts:
  - **175** scientific papers, **606** benchmark questions (**1,061** ground truths), **18,028** indexed chunks.
  - **10 / 10** completed controlled OFAT configurations (`200` generations, `50` faithfulness judge audits, `0 / 20` pending blind human validation).
- Walk through the 3 charts:
  - **Group A (Chunking):** Explain why Fixed chunking scored highest F1 (`0.3861`) alongside larger `1717.6`-token context packing vs. Section-Aware (`0.3619`, `1440.2` tok) and Semantic (`0.2914`, `485.1` tok).
  - **Group B (Retrieval Method):** Highlight Sparse BM25 & Hybrid RRF vs. Dense semantic matching on scientific terminology.
  - **Group C (Top-K Scaling):** Show recall rising monotonically (`0.0986 -> 0.7008`) while 20q F1 peaks at **K=5** before token cost jumps at K=10.

### Step 2 — Browse Corpus Explorer (`/corpus`)
- Search for `"Tweet2Vec"` (or any NLP paper keyword) to demonstrate backend SQL search and pagination.
- Click paper `1605.03481`, inspect its **Abstract**, collapsible **Paper Sections**, and **Benchmark Questions** with multi-annotator reference answers.
- Click **`Test in Ask AI ->`** on `"What is the word-level baseline?"` to deep-link directly into the interactive QA workspace.

### Step 3 — Ask Research AI (`/ask`) & Evidence Citations
- Point out the default recommended pilot configuration (**Fixed + Hybrid + MiniLM + K=5**) and its trade-off banner.
- **Demonstrate Strict Configuration Guardrail:** Switch Embedding Model to `BAAI/bge-small-en-v1.5` while `fixed` chunking is active -> show the immediate validation warning (and backend `HTTP 400` rejection if submitted), proving no silent substitution occurs. Switch back to `all-MiniLM-L6-v2`.
- **Run QA (Online or Offline):**
  - *Live Gemini mode:* Select **Gemini 3.5 Flash Lite** and click **Run RAG Pipeline** (uses 1 paced API call).
  - *Offline alternative:* Keep **Offline Extractive** and click **Run RAG Pipeline** (uses 0 API calls).
- Show the generated answer, click inline citation pills (e.g. `[E1]`, `[E3]`) to jump to & expand the exact retrieved evidence chunk, and highlight latency (`retrieval_latency_ms` + `generation_latency_ms`), context tokens, and QASPER reference score (`EM` / `F1`).
- *(Optional Faithfulness Demo)* Click **Evaluate Faithfulness** (with **Mock Judge** offline or **Gemini Judge** online) to demonstrate explicit opt-in verification without auto-running on every query.

### Step 4 — Compare Retrieval Strategies (`/retrieval`)
- Run a **Retrieve Only** query (no LLM invoked) to inspect raw ranked chunks, retrieval scores, and sub-50ms retrieval latency.
- Explain the two benchmark charts below:
  1. Frozen Step 4.1 606-question Strict vs. Broad retrieval metrics (explaining Common `N=484` vs. Strategy-Eligible `554/553/484`).
  2. **Before vs. After FAISS `IDSelectorArray` Bugfix:** Show how fixing unscoped global FAISS retrieval rescued standalone dense Recall@5 (`0.0163 -> 0.2703` MiniLM; `0.0201 -> 0.2740` BGE).

### Step 5 — Answer Evaluation (`/answers`)
- Highlight peak pilot **EM (`30.0%`) / F1 (`38.61%`)**, QASPER human inter-annotator reference (`EM 24.44%`, `F1 45.23%`), and historical progression from Step 4.4 Extractive (`F1=0.0507`) to corrected Hybrid (`F1=0.3619`) and Fixed Hybrid (`F1=0.3861`).
- Click **Check Answer Score** with blank Question ID to show that ungrounded custom questions report `no_ground_truth` honestly instead of fabricating scores.
- Inspect per-question side-by-side Generated vs. Reference answers at the bottom.

### Step 6 — Saved Faithfulness Results (`/faithfulness`)
- Emphasize scientific rigor using both disclosure banners:
  1. **Self-Evaluation Bias:** `gemini-3.5-flash-lite` judged its own outputs (`50/50 FAITHFUL`), so this metric is not treated as independent human truth.
  2. **Pending Human Validation (`0 / 20`):** Independent calibration awaits reviewer submissions.
- Click through a sample audit to show **Supported Claims**, **Unsupported Claims**, **Chunk IDs**, and **Judge Justification**.

### Step 7 — Experiment Comparison & CSV Export (`/experiments`)
- Check 2–3 configurations in the table to compare them side by side in the **Side-by-Side Configuration Comparator**.
- Sort by `606q Recall` or `20q F1`, inspect the **Context Tokens vs. F1** scatter chart, and click **Export Filtered CSV** to download `researchqa_ofat_experiment_comparison.csv`.

### Step 8 — Blind Human Validation (`/human-validation`)
- Show a blind evaluation card (`Question`, `Generated Answer`, `Retrieved Passages`, `FAITHFUL / PARTIALLY_FAITHFUL / UNFAITHFUL` selector, relevance input, reviewer notes, and save/resume progress bar).
- Point out that LLM judge verdicts are strictly stripped until genuine human labels are submitted (do not submit fabricated demo clicks unless testing temporarily and clearing afterward).

---

## Wrap-Up & Safe Shutdown
- When finished, double-click **`Stop_Project.bat`** to shut down only the ResearchQA backend and frontend servers cleanly while preserving all databases, benchmarks, and logs.
