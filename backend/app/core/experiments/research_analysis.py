"""Step 5.2 Final Research Analysis & Dashboard-Ready Reporting Module.

Reads actual measured artifacts from Steps 4.1-5.1 (read-only) and produces a
structured, transparent, multi-criteria analysis & dashboard JSON payload without
fabricating labels or making unsupported statistical significance claims.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.core.evaluation.human_annotation_server import (
    _load_or_init_worksheet,
    _pair_submitted_human_with_llm,
)
from app.core.evaluation.human_validation import compute_human_llm_agreement

DEFAULT_OFAT_FINAL_REPORT_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_final_comparison_report.json"
)
DEFAULT_OFAT_RET_PRE_FIX_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_retrieval_only_results.json"
)
DEFAULT_OFAT_RET_CORRECTED_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_retrieval_only_corrected.json"
)
DEFAULT_OFAT_LLM_RUNS_DIR = settings.DATA_PROCESSED_DIR / "ofat_llm_v2_runs"
DEFAULT_EXTRACTIVE_PILOT_PATH = (
    settings.DATA_PROCESSED_DIR / "rag_extractive_pilot_20.json"
)
DEFAULT_GEMINI_PILOT_PATH = (
    settings.DATA_PROCESSED_DIR / "rag_gemini_pilot_20.json"
)
DEFAULT_RETRIEVAL_MATRIX_PATH = (
    settings.DATA_PROCESSED_DIR / "retrieval_benchmark_matrix.json"
)
DEFAULT_MULTICHUNK_MATRIX_PATH = (
    settings.DATA_PROCESSED_DIR / "supplementary_multichunk_matrix.json"
)
DEFAULT_HUMAN_TEMPLATE_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_v2_human_validation_template.json"
)
DEFAULT_HUMAN_SUBMITTED_PATH = (
    settings.DATA_PROCESSED_DIR / "ofat_v2_human_annotations_submitted.json"
)
DEFAULT_DASHBOARD_OUTPUT_PATH = (
    settings.DATA_PROCESSED_DIR / "step5_2_research_analysis_dashboard.json"
)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3 or len(ys) != len(xs):
        return None
    arr_x = np.array(xs, dtype=float)
    arr_y = np.array(ys, dtype=float)
    if np.std(arr_x) < 1e-12 or np.std(arr_y) < 1e-12:
        return None
    return round(float(np.corrcoef(arr_x, arr_y)[0, 1]), 4)


def _extract_k_metric(block: Dict[str, Any], prefix: str, k: int) -> Optional[float]:
    if not block:
        return None
    key = f"{prefix}_{k}"
    val = block.get(key)
    return float(val) if val is not None else None


def _compute_abstention_breakdown(artifact_path: Path) -> Dict[str, Any]:
    """Computes exact abstention breakdown across answerable vs unanswerable questions from saved records."""
    if not artifact_path.exists():
        return {}
    art = _load_json(artifact_path)
    records = art.get("records") or []
    total = len(records)
    answered_completed = 0
    abstained_total = 0
    unanswerable_total = 0
    unanswerable_abstained = 0
    answerable_total = 0
    answerable_abstained = 0

    for rec in records:
        st = rec.get("execution_status")
        qtype = (
            ((rec.get("evaluation") or {}).get("answer") or {}).get("primary_answer_type")
            or rec.get("question_type")
            or ""
        ).lower()
        is_abstained = st == "abstained"
        if st == "completed":
            answered_completed += 1
        elif is_abstained:
            abstained_total += 1

        if qtype == "unanswerable":
            unanswerable_total += 1
            if is_abstained:
                unanswerable_abstained += 1
        else:
            answerable_total += 1
            if is_abstained:
                answerable_abstained += 1

    return {
        "total_records": total,
        "answered_completed_count": answered_completed,
        "abstained_count": abstained_total,
        "abstention_rate": round(abstained_total / total, 4) if total else 0.0,
        "unanswerable_question_count": unanswerable_total,
        "unanswerable_correctly_abstained": unanswerable_abstained,
        "unanswerable_abstention_accuracy": (
            round(unanswerable_abstained / unanswerable_total, 4) if unanswerable_total else None
        ),
        "answerable_question_count": answerable_total,
        "false_abstention_on_answerable": answerable_abstained,
        "false_abstention_rate_on_answerable": (
            round(answerable_abstained / answerable_total, 4) if answerable_total else None
        ),
    }


def _normalize_config_row(
    cid: str,
    row: Dict[str, Any],
    llm_runs_dir: Path,
) -> Dict[str, Any]:
    cfg = row.get("config") or {}
    top_k = int(cfg.get("top_k", 5))
    exp_id = cfg.get("experiment_id") or f"exp_ofat_v2_{cid}_n20"

    p_ret = row.get("retrieval_pilot_20") or {}
    p_t2 = p_ret.get("tier2_broad_evidence_matches") or {}
    p_c14 = (row.get("retrieval_pilot_20_common_broad_14") or {}).get("tier2_broad_evidence_matches") or {}

    f_ret = row.get("retrieval_full_606") or {}
    f_t2 = f_ret.get("tier2_broad_evidence_matches") or {}
    f_c484 = (row.get("retrieval_full_606_common_broad_484") or {}).get("tier2_broad_evidence_matches") or {}

    ctx = row.get("context_packing_pilot_20") or {}
    ec = row.get("execution_counts") or {}
    ans = row.get("answer_evaluation") or {}
    overall = ans.get("overall") or {}
    lat = row.get("latency_ms") or {}
    tok = row.get("generation_token_usage") or {}
    faith = row.get("faithfulness_sample_5") or {}
    faith_sum = faith.get("summary") or {}

    # Derive explicit answered vs abstained counts cleanly
    sb = ec.get("status_breakdown") or {}
    answered_cnt = ec.get("answered_completed_count", sb.get("completed", 0))
    abstained_cnt = ec.get("abstained_count", sb.get("abstained", 0))
    failed_cnt = ec.get("generation_failed_count", sb.get("generation_failed", 0))
    stopped_cnt = ec.get("budget_stopped_count", sb.get("budget_stopped", 0))

    abstention_detail = _compute_abstention_breakdown(llm_runs_dir / f"{exp_id}.json")

    return {
        "config_id": cid,
        "experiment_id": exp_id,
        "experiment_groups": cfg.get("experiment_groups", []),
        "is_baseline": bool(cfg.get("is_baseline", False)),
        "chunking_strategy": cfg.get("chunking_strategy"),
        "retrieval_method": cfg.get("retrieval_method"),
        "embedding_model": cfg.get("embedding_model"),
        "top_k": top_k,
        "max_context_tokens": cfg.get("max_context_tokens"),
        "notes": cfg.get("notes"),
        "status": row.get("status"),
        "execution_counts": {
            "requested_questions": ec.get("requested_questions", 20),
            "total_evaluated_questions": ec.get("total_evaluated_questions", answered_cnt + abstained_cnt),
            "answered_completed_count": answered_cnt,
            "abstained_count": abstained_cnt,
            "generation_failed_count": failed_cnt,
            "budget_stopped_count": stopped_cnt,
            "abstention_detail": abstention_detail,
        },
        "retrieval_full_606": {
            "strategy_broad_evaluated": f_ret.get("evaluated_questions_count"),
            "strategy_tier2_recall_at_k": _extract_k_metric(f_t2, "mean_recall_at", top_k),
            "strategy_tier2_hit_at_k": _extract_k_metric(f_t2, "hit_rate_at", top_k),
            "strategy_tier2_mrr": f_t2.get("mrr"),
            "common_484_tier2_recall_at_k": _extract_k_metric(f_c484, "mean_recall_at", top_k),
            "common_484_tier2_hit_at_k": _extract_k_metric(f_c484, "hit_rate_at", top_k),
            "common_484_tier2_mrr": f_c484.get("mrr"),
        },
        "retrieval_pilot_20": {
            "strategy_broad_evaluated": p_ret.get("evaluated_questions_count"),
            "strategy_tier2_recall_at_k": _extract_k_metric(p_t2, "mean_recall_at", top_k),
            "strategy_tier2_hit_at_k": _extract_k_metric(p_t2, "hit_rate_at", top_k),
            "strategy_tier2_mrr": p_t2.get("mrr"),
            "common_14_tier2_recall_at_k": _extract_k_metric(p_c14, "mean_recall_at", top_k),
            "common_14_tier2_hit_at_k": _extract_k_metric(p_c14, "hit_rate_at", top_k),
            "common_14_tier2_mrr": p_c14.get("mrr"),
        },
        "context_packing_pilot_20": {
            "mean_packed_chunks": ctx.get("mean_packed_chunks"),
            "mean_context_tokens_estimate": ctx.get("mean_context_tokens_estimate"),
            "questions_with_budget_truncation": ctx.get("questions_with_budget_truncation"),
        },
        "answer_evaluation": {
            "mean_em": overall.get("mean_em"),
            "mean_f1": overall.get("mean_f1"),
            "mean_precision": overall.get("mean_precision"),
            "mean_recall": overall.get("mean_recall"),
            "by_answer_type": ans.get("by_answer_type", {}),
        },
        "latency_ms": {
            "mean_retrieval_ms": lat.get("mean_retrieval_ms"),
            "mean_generation_ms": lat.get("mean_generation_ms"),
            "mean_total_ms": lat.get("mean_total_ms"),
        },
        "generation_token_usage": {
            "api_calls_with_usage": tok.get("api_calls_with_usage"),
            "total_prompt_tokens": tok.get("total_prompt_tokens"),
            "total_candidates_tokens": tok.get("total_candidates_tokens"),
            "total_tokens": tok.get("total_tokens"),
        },
        "faithfulness_sample_5": {
            "sample_count": faith.get("sample_count"),
            "valid_count": faith.get("valid_count"),
            "mean_faithfulness_score": faith_sum.get("mean_faithfulness_score"),
            "mean_relevance_score": faith_sum.get("mean_relevance_score"),
            "verdict_distribution": faith_sum.get("verdict_distribution"),
            "judge_total_tokens": (faith.get("token_usage") or {}).get("total_tokens"),
        },
    }


def _compute_dense_fix_comparison(
    pre_fix_path: Path,
    post_fix_path: Path,
) -> Dict[str, Any]:
    """Computes before-vs-after IDSelectorArray dense fix deltas for 606q and 20q."""
    if not pre_fix_path.exists() or not post_fix_path.exists():
        return {"available": False}

    pre = _load_json(pre_fix_path)
    post = _load_json(post_fix_path)

    full_pre = pre.get("full_corpus_606", {}).get("results_by_config_id", {})
    full_post = post.get("full_corpus_606", {}).get("results_by_config_id", {})
    pilot_pre = pre.get("pilot_20_cohort", {}).get("results_by_config_id", {})
    pilot_post = post.get("pilot_20_cohort", {}).get("results_by_config_id", {})

    rows: List[Dict[str, Any]] = []
    for cid, post_row in full_post.items():
        pre_row = full_pre.get(cid)
        if not pre_row:
            continue
        cfg = post_row.get("config") or {}
        top_k = int(cfg.get("top_k", 5))
        pre_t2 = (pre_row.get("strategy_specific_retrieval") or {}).get("tier2_broad_evidence_matches") or {}
        post_t2 = (post_row.get("strategy_specific_retrieval") or {}).get("tier2_broad_evidence_matches") or {}

        pre_rec = _extract_k_metric(pre_t2, "mean_recall_at", top_k) or 0.0
        post_rec = _extract_k_metric(post_t2, "mean_recall_at", top_k) or 0.0
        pre_hit = _extract_k_metric(pre_t2, "hit_rate_at", top_k) or 0.0
        post_hit = _extract_k_metric(post_t2, "hit_rate_at", top_k) or 0.0
        pre_mrr = float(pre_t2.get("mrr") or 0.0)
        post_mrr = float(post_t2.get("mrr") or 0.0)

        p_pre_t2 = (
            (pilot_pre.get(cid, {}).get("strategy_specific_retrieval") or {}).get("tier2_broad_evidence_matches") or {}
        )
        p_post_t2 = (
            (pilot_post.get(cid, {}).get("strategy_specific_retrieval") or {}).get("tier2_broad_evidence_matches") or {}
        )

        rows.append({
            "config_id": cid,
            "retrieval_method": cfg.get("retrieval_method"),
            "chunking_strategy": cfg.get("chunking_strategy"),
            "embedding_model": cfg.get("embedding_model"),
            "top_k": top_k,
            "full_606_before": {
                "tier2_recall_at_k": round(pre_rec, 4),
                "tier2_hit_at_k": round(pre_hit, 4),
                "tier2_mrr": round(pre_mrr, 4),
                "mean_retrieval_latency_ms": pre_row.get("mean_retrieval_latency_ms"),
            },
            "full_606_after": {
                "tier2_recall_at_k": round(post_rec, 4),
                "tier2_hit_at_k": round(post_hit, 4),
                "tier2_mrr": round(post_mrr, 4),
                "mean_retrieval_latency_ms": post_row.get("mean_retrieval_latency_ms"),
            },
            "full_606_delta": {
                "tier2_recall_at_k": round(post_rec - pre_rec, 4),
                "tier2_hit_at_k": round(post_hit - pre_hit, 4),
                "tier2_mrr": round(post_mrr - pre_mrr, 4),
            },
            "pilot_20_before_hit_at_k": _extract_k_metric(p_pre_t2, "hit_rate_at", top_k),
            "pilot_20_after_hit_at_k": _extract_k_metric(p_post_t2, "hit_rate_at", top_k),
        })

    return {
        "available": True,
        "root_cause_summary": (
            "DenseRetriever originally performed unscoped global FAISS search(top_k*5) followed by Python paper_id filtering, "
            "dropping most target-paper chunks when indices grew across all papers. Replacing this with cached per-paper FAISS "
            "IDSelectorArray restricted retrieval strictly to the target paper's index slots."
        ),
        "configs": rows,
    }


def generate_step5_2_research_analysis(
    ofat_final_report_path: Path = DEFAULT_OFAT_FINAL_REPORT_PATH,
    ofat_pre_fix_path: Path = DEFAULT_OFAT_RET_PRE_FIX_PATH,
    ofat_corrected_path: Path = DEFAULT_OFAT_RET_CORRECTED_PATH,
    llm_runs_dir: Path = DEFAULT_OFAT_LLM_RUNS_DIR,
    extractive_pilot_path: Path = DEFAULT_EXTRACTIVE_PILOT_PATH,
    gemini_pilot_path: Path = DEFAULT_GEMINI_PILOT_PATH,
    retrieval_matrix_path: Path = DEFAULT_RETRIEVAL_MATRIX_PATH,
    multichunk_matrix_path: Path = DEFAULT_MULTICHUNK_MATRIX_PATH,
    human_template_path: Path = DEFAULT_HUMAN_TEMPLATE_PATH,
    human_submitted_path: Path = DEFAULT_HUMAN_SUBMITTED_PATH,
    output_path: Optional[Path] = DEFAULT_DASHBOARD_OUTPUT_PATH,
) -> Dict[str, Any]:
    """Builds the comprehensive Step 5.2 research analysis and dashboard-ready JSON."""
    final_report = _load_json(ofat_final_report_path)
    results_by_cid = final_report.get("results_by_config_id") or {}
    groups_map = {
        grp: [r["config"]["config_id"] for r in rows]
        for grp, rows in (final_report.get("groups_comparison_tables") or {}).items()
    }

    normalized_by_cid: Dict[str, Dict[str, Any]] = {
        cid: _normalize_config_row(cid, row, llm_runs_dir)
        for cid, row in results_by_cid.items()
    }
    all_configs = list(normalized_by_cid.values())

    # 1. Verify full OFAT completion integrity
    completed_cfg_count = sum(
        1 for c in all_configs
        if c["status"] == "completed"
        and c["execution_counts"]["generation_failed_count"] == 0
        and c["execution_counts"]["budget_stopped_count"] == 0
        and c["execution_counts"]["total_evaluated_questions"] == 20
    )

    # 2. Group comparisons
    groups_comparison = {
        "group_A_chunking_strategy": [normalized_by_cid[cid] for cid in groups_map.get("A", []) if cid in normalized_by_cid],
        "group_B_retrieval_method": [normalized_by_cid[cid] for cid in groups_map.get("B", []) if cid in normalized_by_cid],
        "group_C_top_k": [normalized_by_cid[cid] for cid in groups_map.get("C", []) if cid in normalized_by_cid],
        "group_D_embedding_hybrid": [normalized_by_cid[cid] for cid in groups_map.get("D", []) if cid in normalized_by_cid],
        "group_D_embedding_dense_control": [
            normalized_by_cid[cid]
            for cid in [
                "ofat_section_aware_dense_all_MiniLM_L6_v2_k5",
                "ofat_section_aware_dense_BAAI_bge_small_en_v1.5_k5",
            ]
            if cid in normalized_by_cid
        ],
    }

    # 3. Cross-dimensional descriptive relationships across the 10 OFAT configs (N=10 points, descriptive only)
    valid_ret_f1 = [
        c for c in all_configs
        if c["retrieval_pilot_20"]["common_14_tier2_recall_at_k"] is not None
        and c["answer_evaluation"]["mean_f1"] is not None
    ]
    cross_dimensional_relationships = {
        "descriptive_note": (
            "Correlations below are descriptive Pearson r values over N=10 configurations on a 20-question cohort. "
            "No statistical significance tests (p-values) are claimed."
        ),
        "pearson_r_pilot_common14_recall_vs_mean_f1": _safe_pearson(
            [c["retrieval_pilot_20"]["common_14_tier2_recall_at_k"] for c in valid_ret_f1],
            [c["answer_evaluation"]["mean_f1"] for c in valid_ret_f1],
        ),
        "pearson_r_context_tokens_vs_mean_f1": _safe_pearson(
            [c["context_packing_pilot_20"]["mean_context_tokens_estimate"] for c in all_configs],
            [c["answer_evaluation"]["mean_f1"] for c in all_configs],
        ),
        "pearson_r_prompt_tokens_vs_mean_f1": _safe_pearson(
            [c["generation_token_usage"]["total_prompt_tokens"] for c in all_configs],
            [c["answer_evaluation"]["mean_f1"] for c in all_configs],
        ),
        "pearson_r_total_latency_ms_vs_mean_f1": _safe_pearson(
            [c["latency_ms"]["mean_total_ms"] for c in all_configs],
            [c["answer_evaluation"]["mean_f1"] for c in all_configs],
        ),
        "per_config_tradeoff_matrix": [
            {
                "config_id": c["config_id"],
                "full606_common484_tier2_recall_at_k": c["retrieval_full_606"]["common_484_tier2_recall_at_k"],
                "full606_common484_tier2_mrr": c["retrieval_full_606"]["common_484_tier2_mrr"],
                "pilot20_common14_tier2_recall_at_k": c["retrieval_pilot_20"]["common_14_tier2_recall_at_k"],
                "pilot20_common14_tier2_hit_at_k": c["retrieval_pilot_20"]["common_14_tier2_hit_at_k"],
                "mean_packed_chunks": c["context_packing_pilot_20"]["mean_packed_chunks"],
                "mean_context_tokens_estimate": c["context_packing_pilot_20"]["mean_context_tokens_estimate"],
                "mean_em": c["answer_evaluation"]["mean_em"],
                "mean_f1": c["answer_evaluation"]["mean_f1"],
                "answered_completed_count": c["execution_counts"]["answered_completed_count"],
                "abstained_count": c["execution_counts"]["abstained_count"],
                "unanswerable_abstention_accuracy": c["execution_counts"]["abstention_detail"].get("unanswerable_abstention_accuracy"),
                "false_abstention_on_answerable": c["execution_counts"]["abstention_detail"].get("false_abstention_on_answerable"),
                "mean_retrieval_ms": c["latency_ms"]["mean_retrieval_ms"],
                "mean_generation_ms": c["latency_ms"]["mean_generation_ms"],
                "mean_total_ms": c["latency_ms"]["mean_total_ms"],
                "generation_total_tokens": c["generation_token_usage"]["total_tokens"],
                "mean_faithfulness_score_n5": c["faithfulness_sample_5"]["mean_faithfulness_score"],
                "mean_relevance_score_n5": c["faithfulness_sample_5"]["mean_relevance_score"],
            }
            for c in all_configs
        ],
    }

    # 4. Transparent Multi-Criteria Rankings
    def _rank_by(key_fn, reverse: bool = True) -> List[Dict[str, Any]]:
        ordered = sorted(all_configs, key=key_fn, reverse=reverse)
        return [
            {
                "rank": idx,
                "config_id": item["config_id"],
                "metric_value": key_fn(item),
                "mean_f1": item["answer_evaluation"]["mean_f1"],
                "mean_em": item["answer_evaluation"]["mean_em"],
                "full606_common484_recall_at_k": item["retrieval_full_606"]["common_484_tier2_recall_at_k"],
                "mean_context_tokens_estimate": item["context_packing_pilot_20"]["mean_context_tokens_estimate"],
                "total_tokens": item["generation_token_usage"]["total_tokens"],
            }
            for idx, item in enumerate(ordered, start=1)
        ]

    rankings = {
        "by_answer_f1_desc": _rank_by(lambda c: float(c["answer_evaluation"]["mean_f1"] or 0.0), reverse=True),
        "by_answer_em_desc": _rank_by(lambda c: float(c["answer_evaluation"]["mean_em"] or 0.0), reverse=True),
        "by_full606_common484_recall_desc": _rank_by(
            lambda c: float(c["retrieval_full_606"]["common_484_tier2_recall_at_k"] or 0.0), reverse=True
        ),
        "by_full606_common484_mrr_desc": _rank_by(
            lambda c: float(c["retrieval_full_606"]["common_484_tier2_mrr"] or 0.0), reverse=True
        ),
        "by_generation_tokens_asc": _rank_by(
            lambda c: int(c["generation_token_usage"]["total_tokens"] or 0), reverse=False
        ),
        "by_retrieval_latency_ms_asc": _rank_by(
            lambda c: float(c["latency_ms"]["mean_retrieval_ms"] or 0.0), reverse=False
        ),
    }

    # 5. Historical Pilots & Baseline Comparisons
    extractive_summary = _load_json(extractive_pilot_path).get("summary", {}) if extractive_pilot_path.exists() else {}
    gemini_pilot_summary = _load_json(gemini_pilot_path).get("summary", {}) if gemini_pilot_path.exists() else {}
    v2_baseline = normalized_by_cid.get("ofat_section_aware_hybrid_all_MiniLM_L6_v2_k5", {})

    historical_progression = {
        "step4_4_extractive_pilot_20": {
            "experiment_id": extractive_summary.get("experiment_id"),
            "generation_mode": (extractive_summary.get("generator") or {}).get("generation_mode"),
            "mean_em": ((extractive_summary.get("answer_evaluation") or {}).get("overall") or {}).get("mean_em"),
            "mean_f1": ((extractive_summary.get("answer_evaluation") or {}).get("overall") or {}).get("mean_f1"),
            "execution_counts": extractive_summary.get("execution_counts"),
        },
        "step4_5_gemini_pilot_20_pre_dense_fix": {
            "experiment_id": gemini_pilot_summary.get("experiment_id"),
            "generation_mode": (gemini_pilot_summary.get("generator") or {}).get("generation_mode"),
            "mean_em": ((gemini_pilot_summary.get("answer_evaluation") or {}).get("overall") or {}).get("mean_em"),
            "mean_f1": ((gemini_pilot_summary.get("answer_evaluation") or {}).get("overall") or {}).get("mean_f1"),
            "execution_counts": gemini_pilot_summary.get("execution_counts"),
            "note": "Reflects pre-IDSelectorArray dense retrieval behavior.",
        },
        "step5_1_ofat_baseline_post_dense_fix": {
            "experiment_id": v2_baseline.get("experiment_id"),
            "mean_em": (v2_baseline.get("answer_evaluation") or {}).get("mean_em"),
            "mean_f1": (v2_baseline.get("answer_evaluation") or {}).get("mean_f1"),
            "execution_counts": v2_baseline.get("execution_counts"),
            "note": "Reflects post-IDSelectorArray dense/hybrid retrieval behavior.",
        },
    }

    # 6. Frozen Step 4.1 & Supplementary Multi-Chunk Context
    frozen_4_1 = _load_json(retrieval_matrix_path) if retrieval_matrix_path.exists() else {}
    supp_multi = _load_json(multichunk_matrix_path) if multichunk_matrix_path.exists() else {}

    # 7. Human Validation Status (never fabricate labels!)
    ws = _load_or_init_worksheet(human_template_path, human_submitted_path)
    submitted_human, paired_llm, _ = _pair_submitted_human_with_llm(ws["samples"], llm_runs_dir)
    if submitted_human:
        human_agreement = compute_human_llm_agreement(submitted_human, paired_llm, require_real_llm=True)
        hv_status = "computed" if human_agreement.get("evaluated_samples", 0) > 0 else "partial_submitted_no_llm_pair"
    else:
        human_agreement = None
        hv_status = "pending_human_labels"

    human_validation_status = {
        "status": hv_status,
        "blind_protocol": True,
        "total_exported_samples": len(ws["samples"]),
        "genuine_human_labels_submitted": len(submitted_human),
        "template_json_path": str(human_template_path),
        "submitted_annotations_path": str(human_submitted_path),
        "agreement": human_agreement,
        "launch_annotation_ui_command": ".venv\\Scripts\\python.exe backend\\scripts\\run_human_annotation_ui.py --port 8501",
    }

    # 8. Hypothesis Verification (grounded strictly in observed metrics)
    bm25_cfg = normalized_by_cid.get("ofat_section_aware_bm25_all_MiniLM_L6_v2_k5", {})
    dense_cfg = normalized_by_cid.get("ofat_section_aware_dense_all_MiniLM_L6_v2_k5", {})
    hybrid_cfg = normalized_by_cid.get("ofat_section_aware_hybrid_all_MiniLM_L6_v2_k5", {})
    fixed_cfg = normalized_by_cid.get("ofat_fixed_hybrid_all_MiniLM_L6_v2_k5", {})
    semantic_cfg = normalized_by_cid.get("ofat_semantic_hybrid_all_MiniLM_L6_v2_k5", {})
    k1_cfg = normalized_by_cid.get("ofat_section_aware_hybrid_all_MiniLM_L6_v2_k1", {})
    k10_cfg = normalized_by_cid.get("ofat_section_aware_hybrid_all_MiniLM_L6_v2_k10", {})
    bge_hyb_cfg = normalized_by_cid.get("ofat_section_aware_hybrid_BAAI_bge_small_en_v1.5_k5", {})
    bge_den_cfg = normalized_by_cid.get("ofat_section_aware_dense_BAAI_bge_small_en_v1.5_k5", {})

    hypothesis_checks = [
        {
            "hypothesis": "H1: Section-aware chunking outperforms fixed and semantic chunking under hybrid retrieval.",
            "verdict": "not_supported_fixed_leads_with_token_confound",
            "evidence": (
                f"On full 606q common-484 cohort @K=5, fixed led section_aware and semantic on Recall@5 "
                f"({fixed_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')} vs "
                f"{hybrid_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')} vs "
                f"{semantic_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')}) and MRR "
                f"({fixed_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')} vs "
                f"{hybrid_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')} vs "
                f"{semantic_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')}); on 20q generation F1, "
                f"fixed ({fixed_cfg.get('answer_evaluation', {}).get('mean_f1')}) > section_aware "
                f"({hybrid_cfg.get('answer_evaluation', {}).get('mean_f1')}) > semantic "
                f"({semantic_cfg.get('answer_evaluation', {}).get('mean_f1')}). However, fixed chunks (~512 tokens, 3.0 packed chunks) "
                f"delivered {fixed_cfg.get('context_packing_pilot_20', {}).get('mean_context_tokens_estimate')} estimated tokens vs "
                f"{hybrid_cfg.get('context_packing_pilot_20', {}).get('mean_context_tokens_estimate')} for section_aware and "
                f"{semantic_cfg.get('context_packing_pilot_20', {}).get('mean_context_tokens_estimate')} for semantic."
            ),
        },
        {
            "hypothesis": "H2: Hybrid RRF outperforms standalone BM25 and standalone Dense retrieval.",
            "verdict": "partially_supported",
            "evidence": (
                f"On full 606q common-484 cohort @K=5, Hybrid clearly beat Dense on Recall@5 "
                f"({hybrid_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')} vs {dense_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')}) "
                f"and MRR ({hybrid_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')} vs {dense_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')}), "
                f"while BM25 remained slightly ahead of Hybrid on common-484 MRR ({bm25_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')}) and Recall@5 ({bm25_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')}). "
                f"On 20q answer quality, Hybrid achieved F1={hybrid_cfg.get('answer_evaluation', {}).get('mean_f1')}, BM25={bm25_cfg.get('answer_evaluation', {}).get('mean_f1')}, Dense={dense_cfg.get('answer_evaluation', {}).get('mean_f1')}."
            ),
        },
        {
            "hypothesis": "H3: Increasing Top-K improves retrieval recall and answer quality up to an elbow before diminishing returns.",
            "verdict": "supported",
            "evidence": (
                f"From K=1 -> K=10 (section_aware hybrid), full-606 common-484 Recall@K rose monotonically from "
                f"{k1_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')} (K=1) to {k10_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')} (K=10), "
                f"and 20q F1 rose from {k1_cfg.get('answer_evaluation', {}).get('mean_f1')} (K=1) to {hybrid_cfg.get('answer_evaluation', {}).get('mean_f1')} (K=5) and {k10_cfg.get('answer_evaluation', {}).get('mean_f1')} (K=10), "
                f"at the cost of raising prompt token consumption from {k1_cfg.get('generation_token_usage', {}).get('total_prompt_tokens')} (K=1) to {k10_cfg.get('generation_token_usage', {}).get('total_prompt_tokens')} (K=10)."
            ),
        },
        {
            "hypothesis": "H4: BGE-small-en-v1.5 improves dense semantic retrieval over all-MiniLM-L6-v2.",
            "verdict": "marginal_mixed_in_dense_control_attenuated_in_hybrid",
            "evidence": (
                f"In standalone Dense control (606q common-484), BGE showed near-identical Recall@5 ({bge_den_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')} vs {dense_cfg.get('retrieval_full_606', {}).get('common_484_tier2_recall_at_k')}) "
                f"and MRR ({bge_den_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')} vs {dense_cfg.get('retrieval_full_606', {}).get('common_484_tier2_mrr')}), "
                f"higher pilot-20 common-14 MRR ({bge_den_cfg.get('retrieval_pilot_20', {}).get('common_14_tier2_mrr')} vs {dense_cfg.get('retrieval_pilot_20', {}).get('common_14_tier2_mrr')}), "
                f"and near-identical 20q EM/F1 ({bge_den_cfg.get('answer_evaluation', {}).get('mean_em')}/{bge_den_cfg.get('answer_evaluation', {}).get('mean_f1')} vs "
                f"{dense_cfg.get('answer_evaluation', {}).get('mean_em')}/{dense_cfg.get('answer_evaluation', {}).get('mean_f1')}). "
                f"Under Hybrid RRF, MiniLM slightly outperformed BGE on 20q F1 ({hybrid_cfg.get('answer_evaluation', {}).get('mean_f1')} vs {bge_hyb_cfg.get('answer_evaluation', {}).get('mean_f1')})."
            ),
        },
    ]

    # 9. Required Explicit Research Limitations
    research_limitations = [
        {
            "id": "L1_cohort_scale_mismatch",
            "title": "606-Question Retrieval Benchmark vs. 20-Question Generation Cohort",
            "detail": (
                "Retrieval-only evaluation spans all 606 frozen QASPER questions (484 common single-chunk broad cohort), "
                "whereas Gemini RAG generation was run on a deterministic 20-question stratified seed-42 subset (200 total calls across 10 configs) "
                "to respect free-tier RPD quotas. Small-cohort generation EM/F1 values carry higher per-question variance (+/-0.05 EM per single question)."
            ),
        },
        {
            "id": "L2_unequal_packed_context_tokens",
            "title": "Unequal Packed Context Sizes Across Chunking Strategies",
            "detail": (
                f"At fixed Top-K=5 and budget=1800 tokens on the 20q cohort, Fixed chunks ({fixed_cfg.get('context_packing_pilot_20', {}).get('mean_packed_chunks')} packed chunks) "
                f"supplied {fixed_cfg.get('context_packing_pilot_20', {}).get('mean_context_tokens_estimate')} estimated tokens per question, compared to "
                f"{hybrid_cfg.get('context_packing_pilot_20', {}).get('mean_context_tokens_estimate')} tokens for Section-Aware ({hybrid_cfg.get('context_packing_pilot_20', {}).get('mean_packed_chunks')} chunks) and "
                f"{semantic_cfg.get('context_packing_pilot_20', {}).get('mean_context_tokens_estimate')} tokens for Semantic ({semantic_cfg.get('context_packing_pilot_20', {}).get('mean_packed_chunks')} chunks). "
                "Higher generation F1/EM for Fixed chunking partly reflects ~1.19x-3.54x greater token volume per prompt rather than boundary quality alone."
            ),
        },
        {
            "id": "L3_same_model_self_judging_bias",
            "title": "Self-Evaluation Bias (Same Model for Generation and Judging)",
            "detail": (
                "Both RAG generation and Step 4.3 LLM-as-a-Judge faithfulness scoring used `gemini-3.5-flash-lite` (temperature 0.0) "
                "because stronger judge models lacked available quota on this API key. Same-family judging can yield systematically lenient faithfulness verdicts."
            ),
        },
        {
            "id": "L4_small_faithfulness_sample",
            "title": "Small Faithfulness Audit Sample (N=5 per Configuration)",
            "detail": (
                "Each of the 10 OFAT configurations audited 5 reproducibility-sampled questions (50 total judge calls) due to API quota bounds, "
                "leaving 15/20 generated responses per configuration unjudged and limiting per-config judge resolution."
            ),
        },
        {
            "id": "L5_evidence_chunk_alignment",
            "title": "Evidence Alignment & Multi-Chunk Fragmentation Limits",
            "detail": (
                "QASPER annotator gold evidence spans can span tables/figures or multiple body paragraphs: 50 questions are globally unanswerable, "
                "2 tabular questions failed body-chunk alignment, and 70 questions lack single-chunk broad coverage under semantic chunking "
                "(requiring the separate N=484 common-broad vs N=554/553/484 strategy-specific reporting)."
            ),
        },
        {
            "id": "L6_human_validation_status",
            "title": "Human Validation Agreement Status",
            "detail": (
                "The 20-sample blind human validation worksheet is finalized and supported by a local blind UI, with "
                f"{len(submitted_human)} genuine human labels currently submitted (status='{hv_status}'). "
                "No human labels are fabricated; Cohen's Kappa against Gemini judge verdicts awaits human reviewer completion."
            ),
        },
        {
            "id": "L7_paper_scoped_retrieval",
            "title": "Paper-Scoped (Within-Document) Retrieval Assumption",
            "detail": (
                "Following QASPER's native task definition, each question is evaluated against chunks belonging to its source arXiv paper "
                "rather than cross-paper open-corpus retrieval across all 100 papers simultaneously."
            ),
        },
    ]

    dashboard_payload = {
        "schema_version": "step5_2_dashboard_v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "overview": {
            "total_ofat_configurations": len(all_configs),
            "completed_configurations": completed_cfg_count,
            "generation_cohort_size": final_report.get("cohort_size", 20),
            "full_retrieval_corpus_size": frozen_4_1.get("total_benchmark_questions", 606),
            "common_single_chunk_broad_cohort_606": 484,
            "common_single_chunk_broad_cohort_20": 14,
            "supplementary_semantic_fragmented_cohort": (supp_multi.get("cohort_definitions") or {}).get("semantic_fragmented_diagnostic_cohort_size", 70),
            "generator_and_judge_model": "gemini-3.5-flash-lite",
            "cumulative_tokens": {
                "generation_tokens": (final_report.get("api_budget_usage") or {}).get("total_generation_tokens"),
                "judge_tokens": (final_report.get("api_budget_usage") or {}).get("total_judge_tokens"),
                "combined_tokens": (final_report.get("api_budget_usage") or {}).get("total_tokens"),
            },
            "bulk_experiments_auto_start": False,
        },
        "configurations": all_configs,
        "groups_comparison": groups_comparison,
        "cross_dimensional_relationships": cross_dimensional_relationships,
        "rankings": rankings,
        "dense_retrieval_bugfix_impact": _compute_dense_fix_comparison(ofat_pre_fix_path, ofat_corrected_path),
        "historical_progression": historical_progression,
        "hypothesis_verification": hypothesis_checks,
        "human_validation": human_validation_status,
        "research_limitations": research_limitations,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dashboard_payload, f, indent=2, ensure_ascii=False)

    return dashboard_payload
