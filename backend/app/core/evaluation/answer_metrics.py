"""Extractive and generative answer evaluation metrics for scientific question answering.

This module implements:
1. Standard QASPER / SQuAD text normalization (lowercasing, punctuation stripping,
   article removal, whitespace normalization).
2. Exact Match (EM) metric.
3. Token-level Precision, Recall, and F1 metric using multiset token overlap.
4. Support for all four QASPER answer categories:
   - Extractive answers
   - Abstractive answers
   - Yes/No answers
   - Unanswerable questions
5. Maximum-over-annotators aggregation for multi-annotator evaluation.
6. Breakdown by answer type and cohort.
"""

import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple


# Unanswerable cue tokens / phrases
UNANSWERABLE_INDICATORS = {
    "",
    "unanswerable",
    "cannot be answered",
    "not answerable",
    "no answer",
    "unknown",
    "none",
    "n/a",
    "na",
    "not mentioned",
    "not provided",
    "not given",
    "<unanswerable>",
}


def normalize_answer(text: Optional[str]) -> str:
    """Normalizes an answer string following standard QASPER/SQuAD evaluation conventions.
    
    Procedure:
    1. Lowercase the input string.
    2. Remove punctuation characters (string.punctuation).
    3. Remove English definite and indefinite articles ('a', 'an', 'the') as standalone words.
    4. Normalize whitespace: collapse multiple consecutive spaces into a single space, strip margins.
    """
    if text is None:
        return ""

    text = str(text).lower()

    # Remove punctuation
    text = "".join(ch for ch in text if ch not in set(string.punctuation))

    # Remove articles (a, an, the) as standalone words
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    # Normalize whitespace
    return " ".join(text.split())


def is_unanswerable_prediction(prediction: Optional[str]) -> bool:
    """Detects whether a model's predicted answer signals that the question is unanswerable."""
    if prediction is None:
        return True
    normalized = normalize_answer(prediction)
    if normalized in UNANSWERABLE_INDICATORS:
        return True
    # Check if normalized string matches any indicator prefix or exact phrasing
    raw_lower = str(prediction).strip().lower()
    return raw_lower in UNANSWERABLE_INDICATORS or normalized in UNANSWERABLE_INDICATORS


def compute_exact_match(
    prediction: Optional[str],
    reference: Optional[str],
    is_unanswerable: bool = False,
    answer_type: str = "extractive",
) -> float:
    """Computes binary Exact Match (EM) score (1.0 or 0.0) between prediction and reference.
    
    Evaluation Rules by Answer Type:
    - Unanswerable Reference (is_unanswerable=True):
        * If prediction signals unanswerable: EM = 1.0.
        * If prediction provides an answer string: EM = 0.0.
    - Answerable Reference (is_unanswerable=False):
        * If prediction signals unanswerable: EM = 0.0.
        * Otherwise: EM = 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0.
    - Yes/No answers:
        * Normalized to 'yes' or 'no'. Matches exactly if both indicate the same polarity.
    """
    # Case 1: Ground truth reference is Unanswerable
    if is_unanswerable:
        return 1.0 if is_unanswerable_prediction(prediction) else 0.0

    # Case 2: Ground truth reference is Answerable, but prediction is Unanswerable
    if is_unanswerable_prediction(prediction):
        return 0.0

    norm_pred = normalize_answer(prediction)
    norm_ref = normalize_answer(reference)

    # Empty normalized string check
    if not norm_pred or not norm_ref:
        return 1.0 if norm_pred == norm_ref else 0.0

    # Yes/No specialization
    if answer_type == "yes_no":
        pred_is_yes = "yes" in norm_pred.split()
        pred_is_no = "no" in norm_pred.split()
        ref_is_yes = "yes" in norm_ref.split()
        ref_is_no = "no" in norm_ref.split()
        
        if (pred_is_yes and ref_is_yes) or (pred_is_no and ref_is_no):
            return 1.0
        return 0.0

    return 1.0 if norm_pred == norm_ref else 0.0


def compute_token_f1(
    prediction: Optional[str],
    reference: Optional[str],
    is_unanswerable: bool = False,
    answer_type: str = "extractive",
) -> Tuple[float, float, float]:
    """Computes token-level Precision, Recall, and F1 between prediction and reference.
    
    Tokens are extracted from normalized strings.
    Multiset token overlap is computed via Counter intersection.
    
    Returns:
        (precision, recall, f1)
    """
    # Case 1: Ground truth reference is Unanswerable
    if is_unanswerable:
        if is_unanswerable_prediction(prediction):
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0

    # Case 2: Ground truth reference is Answerable, but prediction is Unanswerable
    if is_unanswerable_prediction(prediction):
        return 0.0, 0.0, 0.0

    # Case 3: Yes/No specialization (binary token F1)
    if answer_type == "yes_no":
        em = compute_exact_match(prediction, reference, is_unanswerable=False, answer_type="yes_no")
        return em, em, em

    norm_pred = normalize_answer(prediction)
    norm_ref = normalize_answer(reference)

    pred_tokens = norm_pred.split()
    ref_tokens = norm_ref.split()

    if not pred_tokens or not ref_tokens:
        if pred_tokens == ref_tokens:
            return 1.0, 1.0, 1.0
        return 0.0, 0.0, 0.0

    # Multiset intersection (bag of words)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return precision, recall, f1


def evaluate_answer_multi_annotator(
    prediction: Optional[str],
    references: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluates a predicted answer against multiple human annotators using Max-Over-Annotators.
    
    Parameters:
        prediction: The candidate/predicted answer string.
        references: List of ground-truth annotator dictionaries, each containing:
            - reference_answer: Optional[str]
            - is_answerable: bool
            - answer_type: str ('extractive', 'abstractive', 'yes_no', 'unanswerable')
            
    Returns:
        {
            "exact_match": float (1.0 or 0.0),
            "f1": float,
            "precision": float,
            "recall": float,
            "best_annotator_index": int,
            "annotator_scores": List[Dict[str, float]],
            "num_annotators": int
        }
    """
    if not references:
        # No reference provided
        return {
            "exact_match": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "best_annotator_index": -1,
            "annotator_scores": [],
            "num_annotators": 0,
        }

    scores = []
    for idx, ref in enumerate(references):
        ref_text = ref.get("reference_answer")
        is_ans = ref.get("is_answerable", True)
        atype = ref.get("answer_type", "extractive")

        # If answer_type is explicitly 'unanswerable', treat is_answerable as False
        if atype == "unanswerable":
            is_unanswerable = True
        else:
            is_unanswerable = not is_ans

        em = compute_exact_match(
            prediction=prediction,
            reference=ref_text,
            is_unanswerable=is_unanswerable,
            answer_type=atype,
        )
        prec, rec, f1 = compute_token_f1(
            prediction=prediction,
            reference=ref_text,
            is_unanswerable=is_unanswerable,
            answer_type=atype,
        )

        scores.append({
            "annotator_index": idx,
            "exact_match": round(em, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "answer_type": atype,
            "is_unanswerable": is_unanswerable,
        })

    # Select best annotator maximizing F1, breaking ties by exact match and precision
    best_idx = 0
    best_tuple = (-1.0, -1.0, -1.0)
    for idx, s in enumerate(scores):
        t = (s["f1"], s["exact_match"], s["precision"])
        if t > best_tuple:
            best_tuple = t
            best_idx = idx

    best = scores[best_idx]

    return {
        "exact_match": best["exact_match"],
        "f1": best["f1"],
        "precision": best["precision"],
        "recall": best["recall"],
        "best_annotator_index": best_idx,
        "annotator_scores": scores,
        "num_annotators": len(references),
    }


def aggregate_answer_metrics(
    evaluations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes macro-averaged metrics across evaluated questions, with breakdowns by answer type.
    
    Each item in evaluations must have:
    - exact_match: float
    - f1: float
    - precision: float
    - recall: float
    - primary_answer_type: str (e.g. 'extractive', 'abstractive', 'yes_no', 'unanswerable')
    """
    if not evaluations:
        return {
            "total_questions": 0,
            "overall": {"mean_em": 0.0, "mean_f1": 0.0, "mean_precision": 0.0, "mean_recall": 0.0},
            "by_answer_type": {},
        }

    n_total = len(evaluations)
    overall_em = sum(e["exact_match"] for e in evaluations) / n_total
    overall_f1 = sum(e["f1"] for e in evaluations) / n_total
    overall_prec = sum(e["precision"] for e in evaluations) / n_total
    overall_rec = sum(e["recall"] for e in evaluations) / n_total

    # Group by primary answer type
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for e in evaluations:
        atype = e.get("primary_answer_type", "unknown")
        if atype not in by_type:
            by_type[atype] = []
        by_type[atype].append(e)

    breakdown = {}
    for atype, type_evals in sorted(by_type.items()):
        n_t = len(type_evals)
        breakdown[atype] = {
            "question_count": n_t,
            "percentage_of_total": round(n_t / n_total * 100, 2),
            "mean_em": round(sum(e["exact_match"] for e in type_evals) / n_t, 4),
            "mean_f1": round(sum(e["f1"] for e in type_evals) / n_t, 4),
            "mean_precision": round(sum(e["precision"] for e in type_evals) / n_t, 4),
            "mean_recall": round(sum(e["recall"] for e in type_evals) / n_t, 4),
        }

    return {
        "total_questions": n_total,
        "overall": {
            "mean_em": round(overall_em, 4),
            "mean_f1": round(overall_f1, 4),
            "mean_precision": round(overall_prec, 4),
            "mean_recall": round(overall_rec, 4),
        },
        "by_answer_type": breakdown,
    }
