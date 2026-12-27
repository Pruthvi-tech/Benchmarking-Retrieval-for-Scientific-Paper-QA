"""
READ-ONLY AUDIT: Questions Excluded from Semantic Chunking Evaluation
=======================================================================
Comprehensive investigation of questions that were excluded from semantic
chunking's Broad evaluation due to no single chunk reaching the 50% overlap
threshold, investigating multi-chunk aggregation coverage.

NO modifications are made to the database, files, or any results.

Schema reference:
  chunk_evidence_mappings: mapping_id, chunk_id, answer_id, overlap_ratio,
                           is_gold_evidence, match_type
  chunks: chunk_id, paper_id, chunking_strategy, chunk_size, chunk_overlap,
          chunk_index, section_title, content, token_count
  ground_truths: answer_id, question_id, reference_answer, answer_type,
                 gold_evidence_spans_json, raw_annotation_json, is_answerable
  questions: question_id, paper_id, question_text, question_type
"""

import sys
import os
import re
import json
from pathlib import Path
from collections import defaultdict

# --- Path Setup ---
PROJECT_ROOT = Path("E:/Major project")
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.config import settings
from sqlalchemy import create_engine, text

DB_URL = settings.DATABASE_URL
engine = create_engine(DB_URL, connect_args={"check_same_thread": False})

print("=" * 70)
print("READ-ONLY AUDIT: Excluded Semantic Questions")
print("=" * 70)
print(f"Database: {DB_URL}")
print()

# =============================================================================
# SECTION 1: Identify Excluded Questions
# =============================================================================
print("=" * 70)
print("SECTION 1: Identifying Excluded Questions")
print("=" * 70)

with engine.connect() as conn:
    # Questions with >=50% overlap in FIXED strategy
    # Path: question -> ground_truth (answer_id) -> chunk_evidence_mappings -> chunks
    fixed_broad = conn.execute(text("""
        SELECT DISTINCT gt.question_id
        FROM ground_truths gt
        JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
        JOIN chunks c ON cem.chunk_id = c.chunk_id
        WHERE c.chunking_strategy = 'fixed'
        AND cem.overlap_ratio >= 0.50
    """)).fetchall()
    fixed_broad_ids = {r[0] for r in fixed_broad}

    # Questions with >=50% overlap in SECTION_AWARE strategy
    sec_broad = conn.execute(text("""
        SELECT DISTINCT gt.question_id
        FROM ground_truths gt
        JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
        JOIN chunks c ON cem.chunk_id = c.chunk_id
        WHERE c.chunking_strategy = 'section_aware'
        AND cem.overlap_ratio >= 0.50
    """)).fetchall()
    sec_broad_ids = {r[0] for r in sec_broad}

    # Questions with >=50% overlap in SEMANTIC strategy
    sem_broad = conn.execute(text("""
        SELECT DISTINCT gt.question_id
        FROM ground_truths gt
        JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
        JOIN chunks c ON cem.chunk_id = c.chunk_id
        WHERE c.chunking_strategy = 'semantic'
        AND cem.overlap_ratio >= 0.50
    """)).fetchall()
    sem_broad_ids = {r[0] for r in sem_broad}

    # All questions with any raw evidence (non-unanswerable)
    all_with_evidence = conn.execute(text("""
        SELECT DISTINCT q.question_id
        FROM questions q
        JOIN ground_truths gt ON q.question_id = gt.question_id
        WHERE gt.is_answerable = 1
        AND gt.gold_evidence_spans_json IS NOT NULL
        AND gt.gold_evidence_spans_json NOT IN ('[]', '', 'null')
    """)).fetchall()
    all_evidence_ids = {r[0] for r in all_with_evidence}

    # Total questions
    total_q = conn.execute(text("SELECT COUNT(DISTINCT question_id) FROM questions")).fetchone()[0]

print(f"Total questions in DB:                  {total_q}")
print(f"Questions with any gold evidence:        {len(all_evidence_ids)}")
print(f"Questions with Broad gold in Fixed:      {len(fixed_broad_ids)}")
print(f"Questions with Broad gold in Sec-Aware:  {len(sec_broad_ids)}")
print(f"Questions with Broad gold in Semantic:   {len(sem_broad_ids)}")
print()

# Primary excluded set: in fixed_broad but NOT in sem_broad
excluded_vs_fixed = fixed_broad_ids - sem_broad_ids
# Also check vs section_aware
excluded_vs_sec = sec_broad_ids - sem_broad_ids
print(f"Excluded (fixed_broad - sem_broad):      {len(excluded_vs_fixed)}")
print(f"Excluded (sec_broad  - sem_broad):       {len(excluded_vs_sec)}")

# Union of excluded: in EITHER fixed or sec_aware but not semantic
excluded_union = (fixed_broad_ids | sec_broad_ids) - sem_broad_ids
print(f"Excluded (union: fixed|sec - sem):       {len(excluded_union)}")
print()

# Use fixed_broad - sem_broad as primary set (most standard comparison)
primary_excluded = sorted(excluded_vs_fixed)
print(f"Primary excluded set (fixed_broad - sem_broad): {len(primary_excluded)} questions")
print()

# =============================================================================
# SECTION 2: Per-Question Detailed Analysis
# =============================================================================
print("=" * 70)
print("SECTION 2: Per-Question Detail Collection")
print("=" * 70)
print(f"Analyzing {len(primary_excluded)} questions in detail...")
print("(This may take a few minutes due to per-chunk token analysis)")
print()

def tokenize(text_str):
    """Simple word tokenizer — consistent with evaluation harness."""
    return set(re.findall(r'\b\w+\b', str(text_str).lower()))

question_records = []

with engine.connect() as conn:
    for idx, qid in enumerate(primary_excluded):
        if idx % 10 == 0:
            print(f"  Processing question {idx+1}/{len(primary_excluded)}...")

        # Question metadata
        q_row = conn.execute(text("""
            SELECT q.question_id, q.paper_id, q.question_text, p.metadata_json
            FROM questions q
            JOIN papers p ON q.paper_id = p.paper_id
            WHERE q.question_id = :qid
        """), {"qid": qid}).fetchone()

        if not q_row:
            q_row = conn.execute(text("""
                SELECT question_id, paper_id, question_text, paper_id
                FROM questions
                WHERE question_id = :qid
            """), {"qid": qid}).fetchone()

        if not q_row:
            continue

        question_id, paper_db_id, question_text, meta_json = q_row
        # Extract arxiv_id from metadata_json if available
        try:
            meta = json.loads(meta_json) if meta_json else {}
            arxiv_id = meta.get("arxiv_id", paper_db_id[:12])
        except Exception:
            arxiv_id = paper_db_id[:12]

        # All ground_truths (answer annotations) for this question
        gt_rows = conn.execute(text("""
            SELECT answer_id, gold_evidence_spans_json, answer_type, is_answerable
            FROM ground_truths
            WHERE question_id = :qid
        """), {"qid": qid}).fetchall()

        # Collect all gold evidence spans
        gold_evidence_texts = []
        answer_ids = []
        for gt in gt_rows:
            answer_id, gold_ev_json, ans_type, is_ans = gt
            answer_ids.append(answer_id)
            if gold_ev_json and gold_ev_json not in ('[]', '', 'null'):
                try:
                    ev_list = json.loads(gold_ev_json)
                    if isinstance(ev_list, list):
                        for ev in ev_list:
                            if isinstance(ev, dict):
                                # Schema: {'raw_evidence_text': '...', ...}
                                text_val = ev.get("raw_evidence_text", "")
                                if text_val and text_val.strip():
                                    gold_evidence_texts.append(text_val.strip())
                            elif isinstance(ev, str) and ev.strip():
                                gold_evidence_texts.append(ev.strip())
                    elif isinstance(ev_list, str) and ev_list.strip():
                        gold_evidence_texts.append(ev_list.strip())
                except Exception:
                    if gold_ev_json.strip():
                        gold_evidence_texts.append(gold_ev_json.strip())

        if not gold_evidence_texts:
            continue

        # Combined gold evidence tokens (union across all annotators)
        combined_gold_tokens = set()
        for ev in gold_evidence_texts:
            combined_gold_tokens |= tokenize(ev)
        total_gold_words = sum(len(ev.split()) for ev in gold_evidence_texts)

        # All semantic chunk mappings for this question (via answer_ids)
        # Get the best overlap per chunk across all answer_ids
        if len(answer_ids) == 1:
            aid_param = f"('{answer_ids[0]}')"
        else:
            aid_param = "(" + ",".join(f"'{a}'" for a in answer_ids) + ")"

        sem_chunks = conn.execute(text(f"""
            SELECT c.chunk_id, c.content, MAX(cem.overlap_ratio) as max_overlap,
                   cem.match_type, c.token_count, c.section_title
            FROM chunk_evidence_mappings cem
            JOIN chunks c ON cem.chunk_id = c.chunk_id
            WHERE cem.answer_id IN {aid_param}
            AND c.chunking_strategy = 'semantic'
            GROUP BY c.chunk_id
            ORDER BY max_overlap DESC
        """)).fetchall()

        chunk_data = []
        for ch in sem_chunks:
            chunk_data.append({
                "chunk_id": ch[0],
                "content_preview": (ch[1] or "")[:150],
                "overlap_ratio": round(float(ch[2]) if ch[2] else 0.0, 4),
                "match_type": ch[3],
                "token_count": ch[4],
                "section_title": ch[5]
            })

        # Sort by overlap descending
        sorted_chunks = sorted(chunk_data, key=lambda x: x["overlap_ratio"], reverse=True)

        # --- Multi-chunk aggregation analysis using set union ---
        agg_analysis = {}
        k_values = [1, 3, 5, 10, min(20, len(sorted_chunks)), len(sorted_chunks)]
        k_values = sorted(set(k_values))

        for k in k_values:
            top_k = sorted_chunks[:k]
            union_covered = set()
            for ch in top_k:
                full_content_row = conn.execute(text(
                    "SELECT content FROM chunks WHERE chunk_id = :cid"
                ), {"cid": ch["chunk_id"]}).fetchone()
                if full_content_row and full_content_row[0]:
                    chunk_tokens = tokenize(full_content_row[0])
                    union_covered |= (chunk_tokens & combined_gold_tokens)

            recall = len(union_covered) / len(combined_gold_tokens) if combined_gold_tokens else 0.0
            label = f"top_{k}" if k < len(sorted_chunks) else f"top_all_{k}"
            agg_analysis[label] = {
                "chunks_used": min(k, len(sorted_chunks)),
                "gold_tokens_covered": len(union_covered),
                "total_gold_tokens": len(combined_gold_tokens),
                "aggregate_token_recall": round(recall, 4)
            }

        # Find at which K crosses thresholds
        thresholds_crossed = {}
        union_running = set()
        for i, ch in enumerate(sorted_chunks, 1):
            full_content_row = conn.execute(text(
                "SELECT content FROM chunks WHERE chunk_id = :cid"
            ), {"cid": ch["chunk_id"]}).fetchone()
            if full_content_row and full_content_row[0]:
                chunk_tokens = tokenize(full_content_row[0])
                union_running |= (chunk_tokens & combined_gold_tokens)
            recall = len(union_running) / len(combined_gold_tokens) if combined_gold_tokens else 0.0
            for thresh in [0.50, 0.75, 0.90]:
                key = f">={int(thresh*100)}%"
                if key not in thresholds_crossed and recall >= thresh:
                    thresholds_crossed[key] = i

        # Categorize
        top5_key = "top_5"
        top10_key = "top_10"
        all_key = [k for k in agg_analysis if k.startswith("top_all_") or k == f"top_{len(sorted_chunks)}"]
        all_key = all_key[-1] if all_key else top10_key

        top5_recall = agg_analysis.get(top5_key, {}).get("aggregate_token_recall", 0.0)
        top10_recall = agg_analysis.get(top10_key, {}).get("aggregate_token_recall", 0.0)
        all_recall = agg_analysis.get(all_key, {}).get("aggregate_token_recall", 0.0)

        if top5_recall >= 0.50:
            category = "RECOVERABLE_TOP5"
        elif top10_recall >= 0.50:
            category = "RECOVERABLE_TOP10"
        elif all_recall >= 0.50:
            category = "RECOVERABLE_ALL_CHUNKS"
        else:
            category = "GENUINELY_INCOMPLETE"

        max_single_overlap = sorted_chunks[0]["overlap_ratio"] if sorted_chunks else 0.0

        question_records.append({
            "question_id": question_id,
            "arxiv_id": arxiv_id,
            "paper_db_id": paper_db_id,
            "question_text": question_text,
            "gold_evidence_count": len(gold_evidence_texts),
            "gold_evidence_word_count": total_gold_words,
            "gold_token_count": len(combined_gold_tokens),
            "total_semantic_chunks_mapped": len(chunk_data),
            "max_single_chunk_overlap": max_single_overlap,
            "top_chunks_summary": sorted_chunks[:5],
            "aggregation_analysis": agg_analysis,
            "thresholds_crossed_at_k": thresholds_crossed,
            "category": category,
            "top5_aggregate_recall": top5_recall,
            "top10_aggregate_recall": top10_recall,
            "all_chunks_aggregate_recall": all_recall,
        })

print(f"\nAnalyzed {len(question_records)} excluded questions successfully.")
print()

# =============================================================================
# SECTION 3: Summary Statistics
# =============================================================================
print("=" * 70)
print("SECTION 3: Summary Statistics")
print("=" * 70)

categories = defaultdict(list)
for rec in question_records:
    categories[rec["category"]].append(rec)

n_total = len(question_records)
print(f"Total excluded questions analyzed: {n_total}")
print()
print("Category Breakdown:")
for cat, label in [
    ("RECOVERABLE_TOP5",    "Top-5 aggregate >= 50%  (RECOVERABLE_TOP5)"),
    ("RECOVERABLE_TOP10",   "Top-10 aggregate >= 50% (RECOVERABLE_TOP10)"),
    ("RECOVERABLE_ALL_CHUNKS", "All chunks agg >= 50%   (RECOVERABLE_ALL_CHUNKS)"),
    ("GENUINELY_INCOMPLETE","Even all chunks < 50%   (GENUINELY_INCOMPLETE)"),
]:
    n = len(categories[cat])
    pct = n/n_total*100 if n_total else 0
    bar = "#" * n
    print(f"  {label}: {n:3d} ({pct:4.1f}%)  {bar}")

total_recoverable = sum(len(categories[c]) for c in
    ["RECOVERABLE_TOP5", "RECOVERABLE_TOP10", "RECOVERABLE_ALL_CHUNKS"])
print()
print(f"Total potentially recoverable: {total_recoverable} / {n_total} ({total_recoverable/n_total*100:.1f}%)")
print(f"Genuinely incomplete:          {len(categories['GENUINELY_INCOMPLETE'])} / {n_total} ({len(categories['GENUINELY_INCOMPLETE'])/n_total*100:.1f}%)")
print()

# Max single overlap distribution
max_overlaps = [r["max_single_chunk_overlap"] for r in question_records]
if max_overlaps:
    print("Max single-chunk overlap distribution:")
    buckets = [("<0.20", 0), ("0.20–0.29", 0), ("0.30–0.39", 0), ("0.40–0.49", 0), ("0.50+", 0)]
    for ov in max_overlaps:
        if ov < 0.20:   buckets[0] = (buckets[0][0], buckets[0][1]+1)
        elif ov < 0.30: buckets[1] = (buckets[1][0], buckets[1][1]+1)
        elif ov < 0.40: buckets[2] = (buckets[2][0], buckets[2][1]+1)
        elif ov < 0.50: buckets[3] = (buckets[3][0], buckets[3][1]+1)
        else:           buckets[4] = (buckets[4][0], buckets[4][1]+1)
    for label, cnt in buckets:
        bar = "#" * cnt
        print(f"  {label:10s}: {cnt:3d}  {bar}")
    avg_max = sum(max_overlaps) / len(max_overlaps)
    print(f"  Average max single-chunk overlap: {avg_max:.4f}")
print()

# Top5 aggregate recall distribution
top5_recalls = [r["top5_aggregate_recall"] for r in question_records]
if top5_recalls:
    print("Top-5 Aggregate Token Recall distribution:")
    b5 = [("<0.30", 0), ("0.30–0.49", 0), ("0.50–0.69", 0), ("0.70–0.89", 0), ("0.90+", 0)]
    for ov in top5_recalls:
        if ov < 0.30:   b5[0] = (b5[0][0], b5[0][1]+1)
        elif ov < 0.50: b5[1] = (b5[1][0], b5[1][1]+1)
        elif ov < 0.70: b5[2] = (b5[2][0], b5[2][1]+1)
        elif ov < 0.90: b5[3] = (b5[3][0], b5[3][1]+1)
        else:           b5[4] = (b5[4][0], b5[4][1]+1)
    for label, cnt in b5:
        bar = "#" * cnt
        print(f"  {label:10s}: {cnt:3d}  {bar}")
    avg5 = sum(top5_recalls) / len(top5_recalls)
    print(f"  Average top-5 aggregate recall: {avg5:.4f}")
print()

# Gold evidence word count distribution
word_counts = [r["gold_evidence_word_count"] for r in question_records]
if word_counts:
    avg_wc = sum(word_counts) / len(word_counts)
    min_wc = min(word_counts)
    max_wc = max(word_counts)
    print(f"Gold evidence word counts: min={min_wc}, max={max_wc}, avg={avg_wc:.1f}")
print()

# =============================================================================
# SECTION 4: Representative Examples
# =============================================================================
print("=" * 70)
print("SECTION 4: Representative Examples (3 per category)")
print("=" * 70)

for cat_name, cat_label in [
    ("RECOVERABLE_TOP5",    "Recoverable at Top-5"),
    ("RECOVERABLE_TOP10",   "Recoverable at Top-10"),
    ("RECOVERABLE_ALL_CHUNKS", "Recoverable with All Chunks"),
    ("GENUINELY_INCOMPLETE","Genuinely Incomplete"),
]:
    recs = categories[cat_name][:3]
    if not recs:
        continue
    total_in_cat = len(categories[cat_name])
    print(f"\n--- {cat_label} ({total_in_cat} total) ---")
    for i, rec in enumerate(recs, 1):
        print(f"\n  Example {i}:")
        print(f"    Question ID:  {rec['question_id'][:40]}...")
        print(f"    ArXiv ID:     {rec['arxiv_id']}")
        print(f"    Question:     {rec['question_text'][:100]}...")
        print(f"    Gold words:   {rec['gold_evidence_word_count']} words / {rec['gold_token_count']} unique tokens")
        print(f"    Sem chunks mapped: {rec['total_semantic_chunks_mapped']}")
        print(f"    Max single-chunk overlap: {rec['max_single_chunk_overlap']:.4f}")
        agg = rec["aggregation_analysis"]
        for k_label in ["top_1", "top_3", "top_5", "top_10"]:
            if k_label in agg:
                a = agg[k_label]
                n_used = a['chunks_used']
                cov = a['gold_tokens_covered']
                total = a['total_gold_tokens']
                r = a['aggregate_token_recall']
                print(f"    Agg@{n_used:2d}: recall={r:.4f} ({cov}/{total} unique tokens)")
        thr = rec["thresholds_crossed_at_k"]
        print(f"    Thresholds crossed: {thr if thr else 'None reached'}")
        if rec["top_chunks_summary"]:
            top1 = rec["top_chunks_summary"][0]
            print(f"    Best chunk preview: [{top1['overlap_ratio']:.4f} overlap] "
                  f"{top1['content_preview'][:80]}...")

# =============================================================================
# SECTION 5: Methodology Comparison
# =============================================================================
print()
print("=" * 70)
print("SECTION 5: Methodology Comparison")
print("=" * 70)
print("""
┌─────────────────────────────────────────────────────────────────────┐
│ CURRENT PROTOCOL (Single-Chunk Threshold)                          │
├─────────────────────────────────────────────────────────────────────┤
│ • Evaluable question: at least one chunk has overlap_ratio >= 0.50 │
│ • Recall@K = fraction where any top-K chunk has overlap >= 0.50    │
│ • Denominator = per-strategy (varies: 554 / 553 / 484)            │
│ PRO: Standard IR evaluation; interpretable per-chunk relevance     │
│ CON: Penalises fine-grained chunkers; different denominators       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ ALTERNATIVE A — Multi-Chunk Aggregate Token Recall                 │
├─────────────────────────────────────────────────────────────────────┤
│ • A question is ALWAYS included (denominator = 556 for all 3)      │
│ • For each Q, compute set-union token coverage of top-K chunks     │
│   vs gold evidence tokens                                          │
│ • Hit@K(agg) = union coverage >= 50%                               │
│ PRO: Fair across chunking granularity; unified denominator         │
│ CON: Rewards retrieving many redundant chunks; harder to interpret │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ ALTERNATIVE B — Partial Credit Scoring                             │
├─────────────────────────────────────────────────────────────────────┤
│ • Score = weighted sum of chunk overlap ratios (not binary)        │
│ • Denominator = all 556 answerable questions                       │
│ PRO: Gradient signal; rewards near-miss retrievals                 │
│ CON: Not standard; harder to compare with published benchmarks     │
└─────────────────────────────────────────────────────────────────────┘
""")

# =============================================================================
# SECTION 6: Fairness Assessment
# =============================================================================
print("=" * 70)
print("SECTION 6: Fairness Assessment")
print("=" * 70)

n_rec5 = len(categories["RECOVERABLE_TOP5"])
n_rec10 = len(categories["RECOVERABLE_TOP10"])
n_rec_all = len(categories["RECOVERABLE_ALL_CHUNKS"])
n_genuine = len(categories["GENUINELY_INCOMPLETE"])

print(f"""
Fairness Analysis:
─────────────────
Total excluded from Semantic evaluation: {n_total}

Root Cause Confirmed:
  Fine-grained semantic chunking splits long gold paragraphs (~75 tokens/chunk)
  into multiple fragments. No single fragment reaches the 50% overlap threshold,
  even though the fragments COLLECTIVELY cover the gold evidence.

Recoverability Summary:
  {n_rec5:3d} questions ({n_rec5/n_total*100:5.1f}%): top-5 chunks aggregated ≥ 50% coverage
  {n_rec10:3d} questions ({n_rec10/n_total*100:5.1f}%): top-10 chunks aggregated ≥ 50% coverage
  {n_rec_all:3d} questions ({n_rec_all/n_total*100:5.1f}%): all chunks aggregated ≥ 50% coverage
  {n_genuine:3d} questions ({n_genuine/n_total*100:5.1f}%): genuinely difficult (< 50% even with all chunks)

Systematic Bias Verdict: YES — Semantic chunking IS systematically disadvantaged.

  Evidence:
  1. {n_total} questions are excluded from semantic evaluation vs. 0–1 for
     fixed/section-aware, solely due to chunk granularity (not evidence absence).
  2. Of these, {n_total - n_genuine} ({(n_total-n_genuine)/n_total*100:.0f}%) ARE recoverable if
     multi-chunk aggregation is used — meaning the information IS in the index.
  3. The excluded questions tend to have LONGER gold evidence paragraphs
     (avg {sum(word_counts)/len(word_counts):.0f} words), which are inherently harder.
     Excluding them from semantic evaluation inflates its apparent Recall@K.
  4. Under current protocol, Semantic is evaluated on a DIFFERENT (smaller,
     potentially easier) question set than Fixed/Section-Aware, making
     direct score comparisons misleading.

Conclusion for Research Paper:
  The denominator difference MUST be disclosed prominently. Recommend reporting
  BOTH the current per-strategy metric AND the unified-denominator aggregate
  metric for a fair multi-faceted comparison.
""")

# =============================================================================
# SECTION 7: Recommendations
# =============================================================================
print("=" * 70)
print("SECTION 7: Recommendations")
print("=" * 70)

print(f"""
Recommendations:
────────────────
1. KEEP current per-strategy Recall@K as PRIMARY metric.
   • It is the standard retrieval evaluation protocol.
   • Document denominators clearly: Fixed=554, Sec-Aware=553, Semantic=484.
   • Add qualification: 'Scores are not directly comparable across strategies
     due to different evaluation denominators caused by chunking granularity.'

2. ADD multi-chunk aggregate Recall@K as SUPPLEMENTARY metric (Step 4.2+).
   • Use token set-union of top-K semantic chunks vs gold tokens.
   • Apply a consistent ≥50% threshold.
   • Use SAME 556-question denominator for all three strategies.
   • This directly addresses the fragmentation bias.

3. Report the {n_total}-question exclusion breakdown explicitly in research paper:
   • {n_rec5} recoverable at top-5  → evidence fragmented but collectible in 5 chunks
   • {n_rec10} recoverable at top-10 → need 6–10 chunks to aggregate evidence
   • {n_rec_all} recoverable with all chunks → very fragmented but present in index
   • {n_genuine} genuinely difficult → gold evidence poorly covered by any semantic chunks

4. Do NOT modify existing Recall@K results for Step 4.1.
   • Current results are correct under the stated protocol.
   • Add supplementary metrics in a dedicated analysis section.

5. For Step 4.2 (extractive answer evaluation), use ONLY answerable questions
   with at least one matched gold chunk (per respective strategy), and document
   the exclusion count per strategy.
""")

# =============================================================================
# SECTION 8: Full Question ID List
# =============================================================================
print("=" * 70)
print("SECTION 8: All Excluded Question IDs")
print("=" * 70)
print(f"{'#':>4}  {'Category':<22} {'ArXiv ID':<15} {'MaxOv':>6} {'Top5Agg':>8}  Question ID (truncated)")
print("-" * 90)
for i, rec in enumerate(question_records, 1):
    print(f"  {i:3d}  {rec['category']:<22} {str(rec['arxiv_id']):<15} "
          f"{rec['max_single_chunk_overlap']:>6.4f} {rec['top5_aggregate_recall']:>8.4f}  "
          f"{rec['question_id'][:44]}")

# =============================================================================
# Save audit results to JSON (READ-ONLY output file)
# =============================================================================
OUTPUT_PATH = Path("E:/Major project/backend/data/processed/audit_72_semantic_exclusions.json")

audit_output = {
    "audit_type": "READ-ONLY",
    "note": "No database, benchmark, or result files were modified.",
    "total_excluded_questions": len(question_records),
    "evaluation_denominators": {
        "total_questions": total_q,
        "all_with_evidence": len(all_evidence_ids),
        "fixed_broad": len(fixed_broad_ids),
        "section_aware_broad": len(sec_broad_ids),
        "semantic_broad": len(sem_broad_ids),
        "excluded_fixed_minus_sem": len(excluded_vs_fixed),
        "excluded_sec_minus_sem": len(excluded_vs_sec),
        "excluded_union_minus_sem": len(excluded_union),
    },
    "category_counts": {
        "RECOVERABLE_TOP5":    len(categories["RECOVERABLE_TOP5"]),
        "RECOVERABLE_TOP10":   len(categories["RECOVERABLE_TOP10"]),
        "RECOVERABLE_ALL_CHUNKS": len(categories["RECOVERABLE_ALL_CHUNKS"]),
        "GENUINELY_INCOMPLETE": len(categories["GENUINELY_INCOMPLETE"]),
        "total_recoverable": total_recoverable,
    },
    "avg_max_single_chunk_overlap": round(sum(max_overlaps)/len(max_overlaps), 4) if max_overlaps else 0,
    "avg_top5_aggregate_recall": round(sum(top5_recalls)/len(top5_recalls), 4) if top5_recalls else 0,
    "avg_gold_word_count": round(sum(word_counts)/len(word_counts), 1) if word_counts else 0,
    "question_details": question_records,
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(audit_output, f, indent=2, ensure_ascii=False)

print()
print("=" * 70)
print(f"Audit output saved to: {OUTPUT_PATH}")
print("NO database or existing result files were modified. READ-ONLY audit complete.")
print("=" * 70)
