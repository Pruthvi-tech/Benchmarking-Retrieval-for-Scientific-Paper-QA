"""Supplementary Multi-Chunk Retrieval Evaluation Runner.

This script executes the isolated diagnostic multi-chunk retrieval benchmark:
1. Validates cohort assertions against the read-only database before running.
2. Evaluates the 70 Semantic-Fragmented questions against actual retrievers (BM25, Dense, Hybrid)
   and against the Per-Annotator Greedy Maximum-Coverage Reference.
3. Evaluates primary cross-strategy comparisons across Fixed, Section-Aware, and Semantic chunking
   on the exact common multi-chunk cohort (N=554) at common K in {1, 3, 5}.
4. Evaluates matched-token-budget horizons (B=500, B=1000) under the Prefix Whole-Chunk Packing Policy.
5. Saves all results to backend/data/processed/supplementary_multichunk_matrix.json.

ALL database operations are strictly READ-ONLY.
Step 4.1 files and benchmark assets are 100% frozen and untouched.
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

# Offline HF mode to prevent any network retries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sqlalchemy import create_engine, text
from app.config import settings
from app.db.database import SessionLocal
from app.core.retrieval.manager import retrieval_manager
from app.core.evaluation.multi_chunk_metrics import (
    accumulate_chunks_by_budget,
    compute_max_annotator_coverage,
    compute_per_annotator_greedy_oracle,
    compute_relative_retrieval_efficiency,
    tokenize_alphanumeric,
)

OUTPUT_MATRIX_PATH = BACKEND_ROOT / "data" / "processed" / "supplementary_multichunk_matrix.json"


# =============================================================================
# 1. COHORT VALIDATION & ASSERTION SUITE
# =============================================================================

def validate_and_load_cohorts(db) -> Dict[str, Any]:
    """Validates all cohort memberships, sizes, disjointness, and completeness.
    
    Raises AssertionError immediately if any cohort count or relationship deviates.
    """
    print("\n" + "=" * 70)
    print("STEP 1: COHORT MEMBERSHIP & MATHEMATICAL ASSERTION VALIDATION")
    print("=" * 70)

    # 1. All questions in DB
    all_q_rows = db.execute(text("SELECT question_id, paper_id, question_text FROM questions")).fetchall()
    all_q_ids = {r[0] for r in all_q_rows}
    q_meta = {r[0]: {"paper_id": r[1], "question_text": r[2]} for r in all_q_rows}

    # 2. Globally Unanswerable questions (no valid gold evidence spans)
    unans_q_rows = db.execute(text("""
        SELECT q.question_id FROM questions q
        WHERE q.question_id NOT IN (
            SELECT DISTINCT question_id FROM ground_truths
            WHERE is_answerable = 1 AND gold_evidence_spans_json IS NOT NULL
            AND gold_evidence_spans_json NOT IN ('[]', '', 'null')
        )
    """)).fetchall()
    unans_q_ids = {r[0] for r in unans_q_rows}

    # 3. Answerable questions
    ans_q_ids = all_q_ids - unans_q_ids

    # 4. Mapped questions (>= 1 chunk with overlap_ratio > 0.0 in strategy)
    fixed_mapped = {
        r[0] for r in db.execute(text("""
            SELECT DISTINCT gt.question_id FROM ground_truths gt
            JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
            JOIN chunks c ON cem.chunk_id = c.chunk_id
            WHERE c.chunking_strategy = 'fixed' AND cem.overlap_ratio > 0.0
        """)).fetchall()
    }
    sec_mapped = {
        r[0] for r in db.execute(text("""
            SELECT DISTINCT gt.question_id FROM ground_truths gt
            JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
            JOIN chunks c ON cem.chunk_id = c.chunk_id
            WHERE c.chunking_strategy = 'section_aware' AND cem.overlap_ratio > 0.0
        """)).fetchall()
    }
    sem_mapped = {
        r[0] for r in db.execute(text("""
            SELECT DISTINCT gt.question_id FROM ground_truths gt
            JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
            JOIN chunks c ON cem.chunk_id = c.chunk_id
            WHERE c.chunking_strategy = 'semantic' AND cem.overlap_ratio > 0.0
        """)).fetchall()
    }
    common_554_ids = fixed_mapped & sec_mapped & sem_mapped

    # 5. Broad sets (Step 4.1 threshold: overlap_ratio >= 0.50)
    fixed_broad = {
        r[0] for r in db.execute(text("""
            SELECT DISTINCT gt.question_id FROM ground_truths gt
            JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
            JOIN chunks c ON cem.chunk_id = c.chunk_id
            WHERE c.chunking_strategy = 'fixed' AND cem.overlap_ratio >= 0.50
        """)).fetchall()
    }
    sem_broad = {
        r[0] for r in db.execute(text("""
            SELECT DISTINCT gt.question_id FROM ground_truths gt
            JOIN chunk_evidence_mappings cem ON gt.answer_id = cem.answer_id
            JOIN chunks c ON cem.chunk_id = c.chunk_id
            WHERE c.chunking_strategy = 'semantic' AND cem.overlap_ratio >= 0.50
        """)).fetchall()
    }

    cohort_484_ids = sem_broad
    cohort_70_ids = fixed_broad - sem_broad
    cohort_2_ids = ans_q_ids - common_554_ids

    # --- HARD ASSERTIONS ---
    assert len(all_q_ids) == 606, f"Expected 606 total questions, got {len(all_q_ids)}"
    assert len(unans_q_ids) == 50, f"Expected 50 unanswerable questions, got {len(unans_q_ids)}"
    assert len(ans_q_ids) == 556, f"Expected 556 answerable questions, got {len(ans_q_ids)}"
    assert len(common_554_ids) == 554, f"Expected 554 common multi-chunk questions, got {len(common_554_ids)}"
    assert len(cohort_484_ids) == 484, f"Expected 484 common broad questions, got {len(cohort_484_ids)}"
    assert len(cohort_70_ids) == 70, f"Expected 70 semantic fragmented questions, got {len(cohort_70_ids)}"
    assert len(cohort_2_ids) == 2, f"Expected 2 tabular unaligned questions, got {len(cohort_2_ids)}"

    # Set disjointness and union assertions
    assert len(cohort_484_ids & cohort_70_ids) == 0, "Cohort 484 and Cohort 70 must be strictly disjoint!"
    assert (cohort_484_ids | cohort_70_ids) == common_554_ids, "Cohort 484 + Cohort 70 must equal Cohort 554!"
    assert (common_554_ids | cohort_2_ids) == ans_q_ids, "Cohort 554 + Cohort 2 must equal Cohort 556!"
    assert (ans_q_ids | unans_q_ids) == all_q_ids, "Cohort 556 + Cohort 50 must equal Total 606 questions!"

    expected_cohort_2 = {'218615a005f7f00606223005fef22c07057d9d77', '867290103f762e1ddfa6f2ea30dd0a327f595182'}
    assert cohort_2_ids == expected_cohort_2, f"Cohort 2 IDs mismatch! Got {cohort_2_ids}"

    print("[SUCCESS] All 8 cohort assertions PASSED:")
    print(f"  • Total benchmark questions:              {len(all_q_ids)} (Confirmed 606)")
    print(f"  • Globally unanswerable cohort:            {len(unans_q_ids)} (Confirmed 50)")
    print(f"  • Answerable question corpus:             {len(ans_q_ids)} (Confirmed 556)")
    print(f"  • Common multi-chunk retrievable cohort:  {len(common_554_ids)} (Confirmed 554)")
    print(f"  • Common single-chunk broad cohort:       {len(cohort_484_ids)} (Confirmed 484)")
    print(f"  • Semantic-fragmented diagnostic cohort:  {len(cohort_70_ids)} (Confirmed 70)")
    print(f"  • Tabular evidence alignment failures:     {len(cohort_2_ids)} (Confirmed 2)")
    print(f"  • Disjointness (Cohort 484 ∩ Cohort 70):   0 (Confirmed Disjoint)")
    print(f"  • Completeness (484 ∪ 70 = 554):          TRUE")
    print("=" * 70)

    # Pre-load annotators' gold evidence tokens for all answerable questions
    gt_rows = db.execute(text("""
        SELECT question_id, answer_id, gold_evidence_spans_json, is_answerable
        FROM ground_truths
    """)).fetchall()

    gold_tokens_by_question: Dict[str, List[Set[str]]] = defaultdict(list)
    for qid, aid, ev_json, is_ans in gt_rows:
        if not is_ans or not ev_json or ev_json in ('[]', '', 'null'):
            continue
        try:
            ev_list = json.loads(ev_json)
            texts = []
            if isinstance(ev_list, list):
                for item in ev_list:
                    if isinstance(item, dict) and item.get("raw_evidence_text"):
                        texts.append(item["raw_evidence_text"].strip())
                    elif isinstance(item, str) and item.strip():
                        texts.append(item.strip())
            elif isinstance(ev_list, str) and ev_list.strip():
                texts.append(ev_list.strip())
            
            ann_tokens = set()
            for t in texts:
                ann_tokens |= tokenize_alphanumeric(t)
            
            if ann_tokens:
                gold_tokens_by_question[qid].append(ann_tokens)
        except Exception:
            pass

    return {
        "all_q_ids": all_q_ids,
        "q_meta": q_meta,
        "cohort_554_ids": common_554_ids,
        "cohort_484_ids": cohort_484_ids,
        "cohort_70_ids": cohort_70_ids,
        "cohort_2_ids": cohort_2_ids,
        "cohort_50_ids": unans_q_ids,
        "gold_tokens_by_question": gold_tokens_by_question,
    }


# =============================================================================
# 2. CANDIDATE CHUNK & TOKEN CACHE PRE-LOADER
# =============================================================================

def preload_chunks_cache(db) -> Tuple[Dict[str, int], Dict[Tuple[str, str], List[Dict[str, Any]]]]:
    """Pre-loads chunk token counts and candidate chunks grouped by (strategy, paper_id)."""
    print("Loading chunks and token count cache from SQLite...")
    rows = db.execute(text("""
        SELECT chunk_id, paper_id, chunking_strategy, content, token_count
        FROM chunks
    """)).fetchall()

    token_counts: Dict[str, int] = {}
    chunks_by_strat_paper: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for cid, pid, strat, content, t_count in rows:
        t_val = int(t_count) if t_count is not None else 0
        token_counts[cid] = t_val
        chunks_by_strat_paper[(strat, pid)].append({
            "chunk_id": cid,
            "content": content or "",
            "token_count": t_val,
        })

    print(f"Preloaded {len(token_counts)} chunks across {len(chunks_by_strat_paper)} (strategy, paper) pools.")
    return token_counts, chunks_by_strat_paper


# =============================================================================
# 3. CORE EVALUATION ENGINE
# =============================================================================

def evaluate_retrieval_set(
    db,
    strategy: str,
    method: str,
    question_ids: List[str],
    q_meta: Dict[str, Dict[str, str]],
    gold_tokens_by_question: Dict[str, List[Set[str]]],
    token_counts: Dict[str, int],
    chunks_by_strat_paper: Dict[Tuple[str, str], List[Dict[str, Any]]],
    eval_horizons_k: List[int],
    target_budgets_b: List[int],
    compute_oracle: bool = False,
) -> Dict[str, Any]:
    """Evaluates one (strategy, method) retrieval configuration across a list of questions."""
    retriever = retrieval_manager.get_retriever(strategy=strategy, method=method, db=db)
    max_k = max(eval_horizons_k)

    per_question_results = []
    
    # Accumulators for macro-averaging
    cov_max_accum = {k: 0.0 for k in eval_horizons_k}
    cov_union_accum = {k: 0.0 for k in eval_horizons_k}
    hit50_accum = {k: 0 for k in eval_horizons_k}
    hit75_accum = {k: 0 for k in eval_horizons_k}

    # Oracle accumulators
    oracle_cov_accum = {k: 0.0 for k in eval_horizons_k} if compute_oracle else {}
    oracle_hit50_accum = {k: 0 for k in eval_horizons_k} if compute_oracle else {}
    rre_accum = {k: 0.0 for k in eval_horizons_k} if compute_oracle else {}
    rre_valid_count = {k: 0 for k in eval_horizons_k} if compute_oracle else {}
    zero_oracle_count = {k: 0 for k in eval_horizons_k} if compute_oracle else {}
    zero_oracle_qids = {k: [] for k in eval_horizons_k} if compute_oracle else {}

    # Budget accumulators
    budget_accum = {
        b: {
            "cov_max": 0.0,
            "cov_union": 0.0,
            "hit50": 0,
            "hit75": 0,
            "tokens": 0,
            "chunks": 0,
            "fallback_rank1_count": 0,
            "over_budget_count": 0,
        }
        for b in target_budgets_b
    }

    t0 = time.time()

    for qid in question_ids:
        pid = q_meta[qid]["paper_id"]
        q_text = q_meta[qid]["question_text"]
        ann_gold_sets = gold_tokens_by_question.get(qid, [])

        # Retrieve top candidates (retrieve up to 20 to support budget packing)
        candidates = retriever.retrieve(query=q_text, top_k=max(20, max_k), paper_id=pid)
        
        # Build candidate dictionaries with token counts
        retrieved_chunk_dicts = []
        for c in candidates:
            retrieved_chunk_dicts.append({
                "chunk_id": c.chunk_id,
                "content": c.content or "",
                "token_count": token_counts.get(c.chunk_id, 0),
            })

        # --- 1. Fixed-Rank Evaluations ---
        q_rank_metrics = {}
        for k in eval_horizons_k:
            k_chunks = retrieved_chunk_dicts[:k]
            k_contents = [ch["content"] for ch in k_chunks]
            cov_max, cov_union = compute_max_annotator_coverage(k_contents, ann_gold_sets)
            h50 = 1 if cov_max >= 0.50 else 0
            h75 = 1 if cov_max >= 0.75 else 0

            cov_max_accum[k] += cov_max
            cov_union_accum[k] += cov_union
            hit50_accum[k] += h50
            hit75_accum[k] += h75

            q_rank_metrics[f"top_{k}"] = {
                "cov_max": round(cov_max, 4),
                "cov_union": round(cov_union, 4),
                "hit50": h50,
                "hit75": h75,
            }

            # Optional: Greedy Oracle Reference Calculation
            if compute_oracle:
                paper_pool = chunks_by_strat_paper.get((strategy, pid), [])
                oracle_cov = compute_per_annotator_greedy_oracle(paper_pool, ann_gold_sets, k=k)
                oracle_h50 = 1 if oracle_cov >= 0.50 else 0
                rre = compute_relative_retrieval_efficiency(cov_max, oracle_cov)

                oracle_cov_accum[k] += oracle_cov
                oracle_hit50_accum[k] += oracle_h50

                if rre is not None:
                    rre_accum[k] += rre
                    rre_valid_count[k] += 1
                else:
                    zero_oracle_count[k] += 1
                    zero_oracle_qids[k].append(qid)

                q_rank_metrics[f"top_{k}"]["greedy_oracle_cov"] = round(oracle_cov, 4)
                q_rank_metrics[f"top_{k}"]["rre"] = round(rre, 4) if rre is not None else None

        # --- 2. Matched-Budget Evaluations ---
        q_budget_metrics = {}
        for b in target_budgets_b:
            budget_res = accumulate_chunks_by_budget(retrieved_chunk_dicts, token_budget=b)
            b_contents = [ch["content"] for ch in budget_res["selected_chunks"]]
            b_cov_max, b_cov_union = compute_max_annotator_coverage(b_contents, ann_gold_sets)
            b_h50 = 1 if b_cov_max >= 0.50 else 0
            b_h75 = 1 if b_cov_max >= 0.75 else 0

            b_stat = budget_accum[b]
            b_stat["cov_max"] += b_cov_max
            b_stat["cov_union"] += b_cov_union
            b_stat["hit50"] += b_h50
            b_stat["hit75"] += b_h75
            b_stat["tokens"] += budget_res["accumulated_tokens"]
            b_stat["chunks"] += budget_res["chunks_count"]
            if budget_res["is_fallback_rank1"]:
                b_stat["fallback_rank1_count"] += 1
            if budget_res["is_over_budget"]:
                b_stat["over_budget_count"] += 1

            q_budget_metrics[f"budget_{b}"] = {
                "cov_max": round(b_cov_max, 4),
                "cov_union": round(b_cov_union, 4),
                "hit50": b_h50,
                "hit75": b_h75,
                "tokens": budget_res["accumulated_tokens"],
                "chunks_count": budget_res["chunks_count"],
                "is_fallback_rank1": budget_res["is_fallback_rank1"],
                "is_over_budget": budget_res["is_over_budget"],
            }

        per_question_results.append({
            "question_id": qid,
            "paper_id": pid,
            "rank_metrics": q_rank_metrics,
            "budget_metrics": q_budget_metrics,
        })

    elapsed = time.time() - t0
    n_q = len(question_ids)

    # Compute macro-averages
    macro_rank_results = {}
    for k in eval_horizons_k:
        macro_rank_results[f"top_{k}"] = {
            "mean_cov_max": round(cov_max_accum[k] / n_q, 4) if n_q else 0.0,
            "mean_cov_union": round(cov_union_accum[k] / n_q, 4) if n_q else 0.0,
            "multihit_50_rate": round(hit50_accum[k] / n_q, 4) if n_q else 0.0,
            "multihit_50_count": hit50_accum[k],
            "multihit_75_rate": round(hit75_accum[k] / n_q, 4) if n_q else 0.0,
        }
        if compute_oracle:
            v_cnt = rre_valid_count[k]
            macro_rank_results[f"top_{k}"]["greedy_oracle"] = {
                "mean_cov_greedy_max": round(oracle_cov_accum[k] / n_q, 4) if n_q else 0.0,
                "multihit_50_rate": round(oracle_hit50_accum[k] / n_q, 4) if n_q else 0.0,
                "multihit_50_count": oracle_hit50_accum[k],
                "mean_rre": round(rre_accum[k] / v_cnt, 4) if v_cnt else None,
                "rre_valid_denominator": v_cnt,
                "zero_oracle_excluded_count": zero_oracle_count[k],
                "zero_oracle_excluded_qids": zero_oracle_qids[k],
            }

    macro_budget_results = {}
    for b in target_budgets_b:
        b_stat = budget_accum[b]
        macro_budget_results[f"budget_{b}"] = {
            "mean_cov_max": round(b_stat["cov_max"] / n_q, 4) if n_q else 0.0,
            "mean_cov_union": round(b_stat["cov_union"] / n_q, 4) if n_q else 0.0,
            "multihit_50_rate": round(b_stat["hit50"] / n_q, 4) if n_q else 0.0,
            "multihit_50_count": b_stat["hit50"],
            "multihit_75_rate": round(b_stat["hit75"] / n_q, 4) if n_q else 0.0,
            "mean_accumulated_tokens": round(b_stat["tokens"] / n_q, 1) if n_q else 0.0,
            "mean_chunks_count": round(b_stat["chunks"] / n_q, 2) if n_q else 0.0,
            "fallback_rank1_count": b_stat["fallback_rank1_count"],
            "fallback_rank1_rate": round(b_stat["fallback_rank1_count"] / n_q, 4) if n_q else 0.0,
            "over_budget_count": b_stat["over_budget_count"],
            "over_budget_rate": round(b_stat["over_budget_count"] / n_q, 4) if n_q else 0.0,
        }

    return {
        "strategy": strategy,
        "method": method,
        "cohort_size": n_q,
        "evaluation_time_seconds": round(elapsed, 2),
        "macro_rank_results": macro_rank_results,
        "macro_budget_results": macro_budget_results,
        "per_question_results": per_question_results,
    }


# =============================================================================
# 4. MAIN BENCHMARK EXECUTION
# =============================================================================

def main():
    print("=" * 70)
    print("SUPPLEMENTARY MULTI-CHUNK RETRIEVAL BENCHMARK")
    print("Isolated Diagnostic Study (Step 4.1 Frozen Preservation Mode)")
    print("=" * 70)

    db = SessionLocal()
    try:
        # Step 1: Cohort Validation
        cohort_info = validate_and_load_cohorts(db)

        # Step 2: Preload chunk cache (read-only)
        token_counts, chunks_by_strat_paper = preload_chunks_cache(db)

        q_meta = cohort_info["q_meta"]
        gold_tokens = cohort_info["gold_tokens_by_question"]

        cohort_70 = sorted(list(cohort_info["cohort_70_ids"]))
        cohort_554 = sorted(list(cohort_info["cohort_554_ids"]))
        cohort_484 = sorted(list(cohort_info["cohort_484_ids"]))
        cohort_2 = sorted(list(cohort_info["cohort_2_ids"]))

        methods = ["bm25", "dense", "hybrid"]

        # ---------------------------------------------------------------------
        # PART 1: DIAGNOSTIC STUDY ON 70 SEMANTIC-FRAGMENTED QUESTIONS
        # ---------------------------------------------------------------------
        print("\n" + "=" * 70)
        print("PART 1: DIAGNOSTIC STUDY ON SEMANTIC-FRAGMENTED COHORT (N = 70)")
        print("Horizons: K in {1, 3, 5} (Primary) + K=10 (Extended) | Budgets: B in {500, 1000}")
        print("=" * 70)

        sem_diag_results = {}
        for method in methods:
            print(f"Evaluating Semantic + {method.upper()} on 70 Fragmented Questions...")
            res = evaluate_retrieval_set(
                db=db,
                strategy="semantic",
                method=method,
                question_ids=cohort_70,
                q_meta=q_meta,
                gold_tokens_by_question=gold_tokens,
                token_counts=token_counts,
                chunks_by_strat_paper=chunks_by_strat_paper,
                eval_horizons_k=[1, 3, 5, 10],
                target_budgets_b=[500, 1000],
                compute_oracle=True,
            )
            sem_diag_results[method] = res

        # ---------------------------------------------------------------------
        # PART 2: CROSS-STRATEGY COMPARISON ON COMMON COHORT (N = 554)
        # ---------------------------------------------------------------------
        print("\n" + "=" * 70)
        print("PART 2: UNIFIED CROSS-STRATEGY BENCHMARK ON COMMON COHORT (N = 554)")
        print("Strategies: Fixed, Section-Aware, Semantic | Common K in {1, 3, 5} | Budgets: B in {500, 1000}")
        print("=" * 70)

        strategies = ["fixed", "section_aware", "semantic"]
        cross_strat_results = {s: {} for s in strategies}

        for strat in strategies:
            for method in methods:
                print(f"Evaluating [{strat.upper()}] + [{method.upper()}] on N=554 Common Cohort...")
                res = evaluate_retrieval_set(
                    db=db,
                    strategy=strat,
                    method=method,
                    question_ids=cohort_554,
                    q_meta=q_meta,
                    gold_tokens_by_question=gold_tokens,
                    token_counts=token_counts,
                    chunks_by_strat_paper=chunks_by_strat_paper,
                    eval_horizons_k=[1, 3, 5],
                    target_budgets_b=[500, 1000],
                    compute_oracle=False,
                )
                cross_strat_results[strat][method] = res

        # ---------------------------------------------------------------------
        # PART 3: CONTROLLED REFERENCE ON COMMON BROAD COHORT (N = 484)
        # ---------------------------------------------------------------------
        print("\n" + "=" * 70)
        print("PART 3: CONTROLLED REFERENCE ON COMMON BROAD COHORT (N = 484)")
        print("=" * 70)

        cohort_484_results = {s: {} for s in strategies}
        for strat in strategies:
            for method in methods:
                print(f"Evaluating [{strat.upper()}] + [{method.upper()}] on N=484 Broad Cohort...")
                res = evaluate_retrieval_set(
                    db=db,
                    strategy=strat,
                    method=method,
                    question_ids=cohort_484,
                    q_meta=q_meta,
                    gold_tokens_by_question=gold_tokens,
                    token_counts=token_counts,
                    chunks_by_strat_paper=chunks_by_strat_paper,
                    eval_horizons_k=[1, 3, 5],
                    target_budgets_b=[500, 1000],
                    compute_oracle=False,
                )
                cohort_484_results[strat][method] = res

        # ---------------------------------------------------------------------
        # SAVE STRUCTURED ARTIFACT
        # ---------------------------------------------------------------------
        output_payload = {
            "metadata": {
                "benchmark_name": "Supplementary Multi-Chunk Retrieval Evaluation",
                "status": "COMPLETED",
                "execution_mode": "READ-ONLY database access, Step 4.1 frozen preservation",
                "token_count_source": "Database chunks.token_count (subword estimation: 0.5 * (words*1.33 + chars/4))",
                "primary_coverage_metric": "Cov_max@K (Max over valid human annotators)",
                "secondary_coverage_metric": "Cov_union@K (Union across valid human annotators)",
                "oracle_reference_type": "Per-Annotator Greedy Maximum-Coverage Approximation Reference",
                "budget_packing_policy": "Prefix Whole-Chunk Packing Policy with Mandatory Rank-1 Fallback",
                "lexical_coverage_disclaimer": "Unigram lexical coverage measures word overlap, not semantic equivalence or factual faithfulness.",
            },
            "cohort_definitions": {
                "total_questions": 606,
                "globally_unanswerable_cohort_size": 50,
                "answerable_question_corpus_size": 556,
                "common_multi_chunk_cohort_size": 554,
                "common_single_chunk_broad_cohort_size": 484,
                "semantic_fragmented_diagnostic_cohort_size": 70,
                "tabular_alignment_failure_cohort_size": 2,
                "tabular_alignment_failure_qids": cohort_2,
            },
            "semantic_diagnostic_cohort_70": {
                m: {
                    "macro_rank_results": sem_diag_results[m]["macro_rank_results"],
                    "macro_budget_results": sem_diag_results[m]["macro_budget_results"],
                }
                for m in methods
            },
            "cross_strategy_common_cohort_554": {
                s: {
                    m: {
                        "macro_rank_results": cross_strat_results[s][m]["macro_rank_results"],
                        "macro_budget_results": cross_strat_results[s][m]["macro_budget_results"],
                    }
                    for m in methods
                }
                for s in strategies
            },
            "reference_common_broad_cohort_484": {
                s: {
                    m: {
                        "macro_rank_results": cohort_484_results[s][m]["macro_rank_results"],
                        "macro_budget_results": cohort_484_results[s][m]["macro_budget_results"],
                    }
                    for m in methods
                }
                for s in strategies
            },
            "tabular_failure_cohort_2": {
                "question_ids": cohort_2,
                "note": "Failed paper parser alignment in Step 2.2. Zero chunk mappings across all strategies. Coverage = 0.0.",
            },
        }

        with open(OUTPUT_MATRIX_PATH, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 70)
        print(f"[SUCCESS] Supplementary benchmark matrix saved to:\n  {OUTPUT_MATRIX_PATH}")
        print("=" * 70)

        # ---------------------------------------------------------------------
        # PRINT CONSOLIDATED ACADEMIC TABLES
        # ---------------------------------------------------------------------
        print("\n" + "=" * 95)
        print("TABLE 1: DIAGNOSTIC STUDY ON 70 SEMANTIC-FRAGMENTED QUESTIONS (N = 70)")
        print("Primary Metric: Mean Cov_max@K | Comparison against Greedy Oracle Reference")
        print("=" * 95)
        print(f"{'Method / Evaluator':<28} | {'Top-1 Cov':>9} | {'Top-3 Cov':>9} | {'Top-5 Cov':>9} | {'Top-10 Cov':>10} | {'Hit@5(>=50%)':>12} | {'RRE@5':>8}")
        print("-" * 95)

        # Print Oracle Reference row (from bm25 run, oracle is retriever-independent)
        bm25_res = sem_diag_results["bm25"]["macro_rank_results"]
        o_t1 = bm25_res["top_1"]["greedy_oracle"]["mean_cov_greedy_max"]
        o_t3 = bm25_res["top_3"]["greedy_oracle"]["mean_cov_greedy_max"]
        o_t5 = bm25_res["top_5"]["greedy_oracle"]["mean_cov_greedy_max"]
        o_t10 = bm25_res["top_10"]["greedy_oracle"]["mean_cov_greedy_max"]
        o_h5 = bm25_res["top_5"]["greedy_oracle"]["multihit_50_rate"] * 100
        print(f"{'Greedy Oracle Reference':<28} | {o_t1:>9.4f} | {o_t3:>9.4f} | {o_t5:>9.4f} | {o_t10:>10.4f} | {o_h5:>11.1f}% | {'1.000 (Ref)':>8}")

        for m in methods:
            m_res = sem_diag_results[m]["macro_rank_results"]
            t1 = m_res["top_1"]["mean_cov_max"]
            t3 = m_res["top_3"]["mean_cov_max"]
            t5 = m_res["top_5"]["mean_cov_max"]
            t10 = m_res["top_10"]["mean_cov_max"]
            h5 = m_res["top_5"]["multihit_50_rate"] * 100
            rre5 = m_res["top_5"]["greedy_oracle"]["mean_rre"]
            rre_str = f"{rre5:.4f}" if rre5 is not None else "N/A"
            print(f"{'Semantic + ' + m.upper():<28} | {t1:>9.4f} | {t3:>9.4f} | {t5:>9.4f} | {t10:>10.4f} | {h5:>11.1f}% | {rre_str:>8}")

        print("=" * 95)

        print("\n" + "=" * 95)
        print("TABLE 2-A: CROSS-STRATEGY COMPARISON — FIXED-RANK HORIZONS (COMMON COHORT N = 554)")
        print("Primary Metric: Mean Cov_max@K (Common K in {1, 3, 5})")
        print("=" * 95)
        print(f"{'Strategy':<16} | {'Method':<8} | {'Top-1 Cov':>9} | {'Top-3 Cov':>9} | {'Top-5 Cov':>9} | {'Hit@3(>=50%)':>12} | {'Hit@5(>=50%)':>12}")
        print("-" * 95)
        for s in strategies:
            for m in methods:
                res = cross_strat_results[s][m]["macro_rank_results"]
                t1 = res["top_1"]["mean_cov_max"]
                t3 = res["top_3"]["mean_cov_max"]
                t5 = res["top_5"]["mean_cov_max"]
                h3 = res["top_3"]["multihit_50_rate"] * 100
                h5 = res["top_5"]["multihit_50_rate"] * 100
                print(f"{s:<16} | {m:<8} | {t1:>9.4f} | {t3:>9.4f} | {t5:>9.4f} | {h3:>11.1f}% | {h5:>11.1f}%")
        print("=" * 95)

        print("\n" + "=" * 95)
        print("TABLE 2-B: CROSS-STRATEGY COMPARISON — MATCHED-BUDGET HORIZONS (COMMON COHORT N = 554)")
        print("Budgets: B = 500 & B = 1000 Tokens | Prefix Whole-Chunk Packing Policy")
        print("=" * 95)
        print(f"{'Strategy':<16} | {'Method':<8} | {'B=500 Cov':>9} | {'B=500 Tokens':>12} | {'B=500 Hit@50%':>13} | {'B=1000 Cov':>10} | {'B=1000 Hit@50%':>14}")
        print("-" * 95)
        for s in strategies:
            for m in methods:
                b_res = cross_strat_results[s][m]["macro_budget_results"]
                cov500 = b_res["budget_500"]["mean_cov_max"]
                tok500 = b_res["budget_500"]["mean_accumulated_tokens"]
                h500 = b_res["budget_500"]["multihit_50_rate"] * 100
                cov1000 = b_res["budget_1000"]["mean_cov_max"]
                h1000 = b_res["budget_1000"]["multihit_50_rate"] * 100
                print(f"{s:<16} | {m:<8} | {cov500:>9.4f} | {tok500:>12.1f} | {h500:>12.1f}% | {cov1000:>10.4f} | {h1000:>13.1f}%")
        print("=" * 95)

    finally:
        db.close()


if __name__ == "__main__":
    main()
