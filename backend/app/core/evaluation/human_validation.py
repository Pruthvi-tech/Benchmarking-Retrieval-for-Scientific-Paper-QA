"""Human validation workflow and Human-LLM agreement metrics (Cohen's Kappa).

Implements Step 4.3 human validation requirements:
1. Reproducible, stratified sample selection across chunking & retrieval configurations.
2. Strictly blind annotation template export (JSON + CSV) with clear instructions,
   never exposing LLM judge verdicts or justifications to human reviewers.
3. Validation and loading of genuine human annotations (never generating artificial labels).
4. Integration helpers for the existing SQLAlchemy HumanValidationSample table.
5. Exact agreement metrics: Cohen's Kappa, percentage agreement, 3x3 confusion matrix,
   missing-label tracking, undefined-Kappa handling, and disagreement analysis.
"""

import csv
import json
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import uuid

from app.core.evaluation.faithfulness_metrics import (
    FAITHFULNESS_RUBRIC,
    FaithfulnessEvalResult,
    FaithfulnessVerdict,
    VERDICT_TO_SCORE,
)

VALID_HUMAN_VERDICTS: Tuple[str, ...] = (
    FaithfulnessVerdict.FAITHFUL.value,
    FaithfulnessVerdict.PARTIALLY_FAITHFUL.value,
    FaithfulnessVerdict.UNFAITHFUL.value,
)

SCORE_TO_VERDICT: Dict[float, str] = {
    1.0: FaithfulnessVerdict.FAITHFUL.value,
    0.5: FaithfulnessVerdict.PARTIALLY_FAITHFUL.value,
    0.0: FaithfulnessVerdict.UNFAITHFUL.value,
}

HUMAN_ANNOTATION_INSTRUCTIONS = """HUMAN FAITHFULNESS ANNOTATION INSTRUCTIONS
==========================================
Task:
Independently judge whether the GENERATED ANSWER is factually supported ONLY by the
RETRIEVED EVIDENCE PASSAGES shown for each sample.

Rules:
1. Rely ONLY on the supplied evidence passages. Do NOT use external knowledge or assumptions.
2. Evaluate faithfulness separately from style or whether you personally like the answer.
3. Empty answers must NEVER be marked FAITHFUL (mark UNFAITHFUL).
4. If the retrieved evidence does not contain the answer and the generated answer explicitly
   abstains (e.g., "cannot be answered from the provided context"), mark FAITHFUL.
5. If the generated answer makes factual claims when evidence is missing or off-topic, mark UNFAITHFUL.

Allowed Faithfulness Verdicts (human_faithfulness_verdict):
- FAITHFUL (score 1.0): All material factual claims are supported by the supplied evidence.
- PARTIALLY_FAITHFUL (score 0.5): Some claims are supported, while other material claims lack sufficient evidence.
- UNFAITHFUL (score 0.0): Material claims contradict or are unsupported by the supplied evidence.

Optional Answer Relevance Score (human_relevance_score):
- Float between 0.0 and 1.0 indicating how directly the generated answer addresses the question
  (independent of whether the evidence supports the claims).
"""


def normalize_human_verdict(raw_value: Any) -> Optional[str]:
    """Normalizes a human label (string verdict or 1.0/0.5/0.0 score) to canonical verdict.

    Returns None for missing/blank labels. Raises ValueError for invalid non-empty labels.
    """
    if raw_value is None:
        return None
    text_val = str(raw_value).strip()
    if text_val == "":
        return None

    upper_val = text_val.upper().replace(" ", "_").replace("-", "_")
    if upper_val in VERDICT_TO_SCORE:
        return upper_val

    try:
        num = float(text_val)
        if num in SCORE_TO_VERDICT:
            return SCORE_TO_VERDICT[num]
    except ValueError:
        pass

    raise ValueError(
        f"Invalid human faithfulness verdict '{raw_value}'. "
        f"Expected one of {VALID_HUMAN_VERDICTS} or scores [1.0, 0.5, 0.0]."
    )


def select_stratified_validation_samples(
    candidates: Sequence[Dict[str, Any]],
    sample_size: int = 30,
    seed: int = 42,
    strata_keys: Sequence[str] = ("chunking_strategy", "retrieval_method"),
) -> List[Dict[str, Any]]:
    """Selects a reproducible, stratified sample of RAG-generated answers for human validation.

    Safety guard:
    - Rejects records flagged with `is_reference_answer=True` or `source_type='qasper_reference'`
      so QASPER reference answers are never substituted as RAG-generated outputs.
    - Never attaches LLM judge outputs to returned validation templates.
    """
    if sample_size <= 0 or not candidates:
        return []

    validated_candidates: List[Dict[str, Any]] = []
    for item in candidates:
        if item.get("is_reference_answer") or item.get("source_type") == "qasper_reference":
            raise ValueError(
                "QASPER reference answers cannot be used as RAG-generated answers for human faithfulness validation."
            )
        if "question_id" not in item or "generated_answer" not in item:
            raise ValueError("Each candidate record must contain 'question_id' and 'generated_answer'.")
        validated_candidates.append(dict(item))

    rng = random.Random(seed)

    # Group by deterministic stratum key
    buckets: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
    for item in validated_candidates:
        cfg = item.get("retrieval_config", {})
        key = tuple(
            str(item.get(k) or cfg.get(k) or "unknown")
            for k in strata_keys
        )
        buckets.setdefault(key, []).append(item)

    # Sort strata and records deterministically before shuffling within each stratum
    sorted_keys = sorted(buckets.keys())
    for k in sorted_keys:
        buckets[k].sort(key=lambda r: (str(r.get("question_id")), str(r.get("result_id", ""))))
        rng.shuffle(buckets[k])

    # Round-robin stratified selection for balanced representation
    selected: List[Dict[str, Any]] = []
    target = min(sample_size, len(validated_candidates))
    while len(selected) < target:
        made_progress = False
        for k in sorted_keys:
            if buckets[k] and len(selected) < target:
                selected.append(buckets[k].pop(0))
                made_progress = True
        if not made_progress:
            break

    # Build strictly blind sample entries
    blind_samples: List[Dict[str, Any]] = []
    for idx, rec in enumerate(selected, start=1):
        cfg = rec.get("retrieval_config", {})
        sample_id = rec.get("sample_id") or f"hv_{seed}_{idx:04d}_{rec['question_id'][:12]}"
        blind_samples.append({
            "sample_id": sample_id,
            "result_id": rec.get("result_id"),
            "question_id": rec["question_id"],
            "paper_id": rec.get("paper_id"),
            "chunking_strategy": rec.get("chunking_strategy") or cfg.get("chunking_strategy", "unknown"),
            "retrieval_method": rec.get("retrieval_method") or cfg.get("retrieval_method", "unknown"),
            "question_type": rec.get("question_type", "unknown"),
            "question_text": rec.get("question_text", ""),
            "retrieved_passages": rec.get("retrieved_passages", []),
            "generated_answer": rec.get("generated_answer", ""),
            # Blind annotation columns (explicitly empty; never pre-filled with LLM verdicts)
            "human_faithfulness_verdict": "",
            "human_relevance_score": "",
            "human_notes": "",
        })

    return blind_samples


def export_human_annotation_template(
    blind_samples: Sequence[Dict[str, Any]],
    json_output_path: Optional[Path] = None,
    csv_output_path: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exports a strictly blind human annotation template (JSON and/or CSV)."""
    # Strip any accidental LLM fields defensively before writing
    forbidden_llm_keys = {
        "faithfulness_verdict",
        "faithfulness_score",
        "llm_faithfulness_verdict",
        "llm_faithfulness_score",
        "supported_claims",
        "unsupported_claims",
        "supporting_evidence_ids",
        "brief_justification",
        "judge_model",
    }

    sanitized_samples: List[Dict[str, Any]] = []
    for s in blind_samples:
        clean = {k: v for k, v in s.items() if k not in forbidden_llm_keys}
        clean.setdefault("human_faithfulness_verdict", "")
        clean.setdefault("human_relevance_score", "")
        clean.setdefault("human_notes", "")
        sanitized_samples.append(clean)

    payload = {
        "metadata": {
            "purpose": "Blind Human Faithfulness Validation Worksheet",
            "sampling_seed": seed,
            "sample_count": len(sanitized_samples),
            "blind_protocol": True,
            "rubric": FAITHFULNESS_RUBRIC,
            "instructions": HUMAN_ANNOTATION_INSTRUCTIONS,
        },
        "samples": sanitized_samples,
    }

    if json_output_path is not None:
        json_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    if csv_output_path is not None:
        csv_output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "sample_id",
            "result_id",
            "question_id",
            "paper_id",
            "chunking_strategy",
            "retrieval_method",
            "question_type",
            "question_text",
            "retrieved_passages_formatted",
            "generated_answer",
            "human_faithfulness_verdict",
            "human_relevance_score",
            "human_notes",
        ]
        with open(csv_output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in sanitized_samples:
                passages = s.get("retrieved_passages", [])
                formatted = "\n\n".join(
                    f"[{p.get('chunk_id', 'unknown')} | {p.get('section_title') or 'No Section'}]\n{p.get('content', '')}"
                    for p in passages
                )
                writer.writerow({
                    "sample_id": s.get("sample_id", ""),
                    "result_id": s.get("result_id") or "",
                    "question_id": s.get("question_id", ""),
                    "paper_id": s.get("paper_id") or "",
                    "chunking_strategy": s.get("chunking_strategy", ""),
                    "retrieval_method": s.get("retrieval_method", ""),
                    "question_type": s.get("question_type", ""),
                    "question_text": s.get("question_text", ""),
                    "retrieved_passages_formatted": formatted,
                    "generated_answer": s.get("generated_answer", ""),
                    "human_faithfulness_verdict": "",
                    "human_relevance_score": "",
                    "human_notes": "",
                })

    return payload


def load_human_annotations(input_path: Path) -> List[Dict[str, Any]]:
    """Loads completed human annotations from JSON or CSV without fabricating missing labels."""
    if not input_path.exists():
        raise FileNotFoundError(f"Human annotation file not found: {input_path}")

    suffix = input_path.suffix.lower()
    records: List[Dict[str, Any]] = []

    if suffix == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_samples = data["samples"] if isinstance(data, dict) and "samples" in data else data
        if not isinstance(raw_samples, list):
            raise ValueError("JSON human annotation file must contain a list or {'samples': [...]}.")
        records = raw_samples
    elif suffix == ".csv":
        with open(input_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            records = list(reader)
    else:
        raise ValueError(f"Unsupported human annotation format '{suffix}'. Use .json or .csv.")

    parsed: List[Dict[str, Any]] = []
    for rec in records:
        verdict = normalize_human_verdict(rec.get("human_faithfulness_verdict"))
        raw_rel = rec.get("human_relevance_score")
        rel_score: Optional[float] = None
        if raw_rel is not None and str(raw_rel).strip() != "":
            rel_score = float(raw_rel)
            if not (0.0 <= rel_score <= 1.0):
                raise ValueError(f"human_relevance_score must be in [0.0, 1.0], got {rel_score}.")

        parsed.append({
            "sample_id": rec.get("sample_id"),
            "result_id": rec.get("result_id") or None,
            "question_id": rec.get("question_id"),
            "human_faithfulness_verdict": verdict,
            "human_faithfulness_score": VERDICT_TO_SCORE[verdict] if verdict is not None else None,
            "human_relevance_score": rel_score,
            "human_notes": (rec.get("human_notes") or "").strip(),
        })

    return parsed


def compute_cohens_kappa(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    categories: Sequence[str] = VALID_HUMAN_VERDICTS,
) -> Dict[str, Any]:
    """Computes unweighted categorical Cohen's Kappa and confusion matrix.

    Handles edge cases explicitly:
    - N == 0 -> cohens_kappa = None, status = 'undefined_no_samples'
    - p_e == 1.0 (zero variance / single shared category) -> cohens_kappa = None, status = 'undefined_zero_variance'
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("Label lists must have identical length.")

    n = len(labels_a)
    matrix: Dict[str, Dict[str, int]] = {
        c1: {c2: 0 for c2 in categories}
        for c1 in categories
    }

    if n == 0:
        return {
            "n": 0,
            "cohens_kappa": None,
            "kappa_status": "undefined_no_samples",
            "observed_agreement": None,
            "expected_agreement": None,
            "percentage_agreement": None,
            "confusion_matrix": matrix,
        }

    for la, lb in zip(labels_a, labels_b):
        if la not in matrix or lb not in matrix:
            raise ValueError(f"Label pair ({la}, {lb}) outside allowed categories {categories}.")
        matrix[la][lb] += 1

    observed = sum(matrix[c][c] for c in categories) / n

    row_marginals = {c: sum(matrix[c][c2] for c2 in categories) for c in categories}
    col_marginals = {c: sum(matrix[c1][c] for c1 in categories) for c in categories}
    expected = sum((row_marginals[c] * col_marginals[c]) for c in categories) / (n * n)

    denom = 1.0 - expected
    if abs(denom) < 1e-12:
        kappa = None
        kappa_status = "undefined_zero_variance"
    else:
        kappa = round((observed - expected) / denom, 4)
        kappa_status = "computed"

    return {
        "n": n,
        "cohens_kappa": kappa,
        "kappa_status": kappa_status,
        "observed_agreement": round(observed, 4),
        "expected_agreement": round(expected, 4),
        "percentage_agreement": round(observed * 100.0, 2),
        "confusion_matrix": matrix,
    }


def compute_human_llm_agreement(
    human_annotations: Sequence[Dict[str, Any]],
    llm_results: Sequence[FaithfulnessEvalResult],
    require_real_llm: bool = True,
) -> Dict[str, Any]:
    """Compares genuine human labels against LLM judge verdicts.

    Pairs by `sample_id` if present in both, otherwise falls back to `question_id`.
    Missing labels or failed LLM calls are tracked explicitly and excluded from Kappa.
    """
    llm_by_qid: Dict[str, FaithfulnessEvalResult] = {}
    llm_by_sample_id: Dict[str, FaithfulnessEvalResult] = {}
    for res in llm_results:
        if require_real_llm and res.evaluation_mode == "mock":
            raise ValueError(
                "Mock LLM judge results cannot be used in genuine human-LLM agreement computation."
            )
        llm_by_qid[res.question_id] = res
        sid = res.retrieval_config.get("sample_id") if res.retrieval_config else None
        if sid:
            llm_by_sample_id[str(sid)] = res

    human_labels: List[str] = []
    llm_labels: List[str] = []
    disagreements: List[Dict[str, Any]] = []

    missing_human_count = 0
    missing_llm_count = 0
    llm_stricter_count = 0
    llm_more_lenient_count = 0

    for ann in human_annotations:
        h_verdict = ann.get("human_faithfulness_verdict")
        if h_verdict is None:
            # Normalize raw string if user passed raw annotation dict directly
            h_verdict = normalize_human_verdict(ann.get("human_faithfulness_score"))
        if h_verdict is None:
            missing_human_count += 1
            continue

        sid = ann.get("sample_id")
        qid = ann.get("question_id")
        llm_res = llm_by_sample_id.get(str(sid)) if sid else None
        if llm_res is None and qid:
            llm_res = llm_by_qid.get(str(qid))

        if (
            llm_res is None
            or not llm_res.is_valid
            or llm_res.faithfulness_verdict not in VERDICT_TO_SCORE
        ):
            missing_llm_count += 1
            continue

        l_verdict = llm_res.faithfulness_verdict
        human_labels.append(h_verdict)
        llm_labels.append(l_verdict)

        if h_verdict != l_verdict:
            h_score = VERDICT_TO_SCORE[h_verdict]
            l_score = VERDICT_TO_SCORE[l_verdict]
            if l_score < h_score:
                direction = "llm_stricter"
                llm_stricter_count += 1
            else:
                direction = "llm_more_lenient"
                llm_more_lenient_count += 1

            disagreements.append({
                "sample_id": sid,
                "question_id": qid or llm_res.question_id,
                "human_verdict": h_verdict,
                "human_score": h_score,
                "llm_verdict": l_verdict,
                "llm_score": l_score,
                "direction": direction,
                "human_notes": ann.get("human_notes", ""),
                "llm_justification": llm_res.brief_justification,
            })

    kappa_stats = compute_cohens_kappa(human_labels, llm_labels)

    return {
        "total_human_records": len(human_annotations),
        "evaluated_samples": kappa_stats["n"],
        "missing_human_labels_count": missing_human_count,
        "missing_or_failed_llm_count": missing_llm_count,
        "cohens_kappa": kappa_stats["cohens_kappa"],
        "kappa_status": kappa_stats["kappa_status"],
        "percentage_agreement": kappa_stats["percentage_agreement"],
        "observed_agreement": kappa_stats["observed_agreement"],
        "expected_agreement": kappa_stats["expected_agreement"],
        "confusion_matrix": kappa_stats["confusion_matrix"],
        "disagreement_analysis": {
            "total_disagreements": len(disagreements),
            "llm_stricter_count": llm_stricter_count,
            "llm_more_lenient_count": llm_more_lenient_count,
            "items": disagreements,
        },
    }


def save_human_validation_records_to_db(
    db,
    human_annotations: Sequence[Dict[str, Any]],
    llm_results_by_qid: Dict[str, FaithfulnessEvalResult],
) -> int:
    """Persists genuine human-vs-LLM pairs into the SQLite HumanValidationSample table.

    Requires valid `result_id` foreign keys in `experiment_results` and non-null human scores.
    """
    from app.db.models import ExperimentResult, HumanValidationSample

    inserted_or_updated = 0
    for ann in human_annotations:
        result_id = ann.get("result_id")
        h_score = ann.get("human_faithfulness_score")
        qid = ann.get("question_id")
        if not result_id or h_score is None or not qid or qid not in llm_results_by_qid:
            continue

        llm_res = llm_results_by_qid[qid]
        if not llm_res.is_valid or llm_res.faithfulness_score is None:
            continue

        exp_res = db.query(ExperimentResult).filter_by(result_id=result_id).first()
        if exp_res is None:
            continue

        existing = db.query(HumanValidationSample).filter_by(result_id=result_id).first()
        if existing is not None:
            existing.human_faithfulness_score = float(h_score)
            existing.llm_faithfulness_score = float(llm_res.faithfulness_score)
            existing.human_notes = ann.get("human_notes", "")
        else:
            sample = HumanValidationSample(
                sample_id=str(ann.get("sample_id") or f"hvs_{uuid.uuid4().hex[:16]}"),
                result_id=result_id,
                human_faithfulness_score=float(h_score),
                llm_faithfulness_score=float(llm_res.faithfulness_score),
                human_notes=ann.get("human_notes", ""),
            )
            db.add(sample)
        inserted_or_updated += 1

    db.commit()
    return inserted_or_updated
