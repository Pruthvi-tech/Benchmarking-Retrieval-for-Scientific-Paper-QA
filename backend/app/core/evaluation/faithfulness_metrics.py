"""Faithfulness and Answer Relevance evaluation schemas, rubric, and aggregation metrics.

Implements Step 4.3 evaluation definitions for scientific-paper QA:
1. Three-level Faithfulness Rubric:
   - FAITHFUL (1.0): All material factual claims are supported by the supplied evidence.
   - PARTIALLY_FAITHFUL (0.5): Some claims are supported, while others lack sufficient evidence.
   - UNFAITHFUL (0.0): Material claims contradict or are unsupported by the evidence.
2. Answer Relevance (independent dimension, 0.0 to 1.0):
   - Measures whether the generated answer directly addresses the question,
     independent of faithfulness or reference correctness.
3. Explicit edge-case rules for empty answers, missing evidence, and appropriate abstentions.
4. Separation of real LLM evaluations from mock/synthetic evaluations during aggregation.
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional, Sequence
from pydantic import BaseModel, Field


class FaithfulnessVerdict(str, Enum):
    """Supported categorical faithfulness verdicts."""

    FAITHFUL = "FAITHFUL"
    PARTIALLY_FAITHFUL = "PARTIALLY_FAITHFUL"
    UNFAITHFUL = "UNFAITHFUL"
    ERROR = "ERROR"


class RelevanceVerdict(str, Enum):
    """Categorical answer relevance labels derived from relevance_score."""

    RELEVANT = "RELEVANT"
    PARTIALLY_RELEVANT = "PARTIALLY_RELEVANT"
    IRRELEVANT = "IRRELEVANT"
    ERROR = "ERROR"


FAITHFULNESS_RUBRIC: Dict[str, Dict[str, Any]] = {
    FaithfulnessVerdict.FAITHFUL.value: {
        "score": 1.0,
        "definition": "All material factual claims in the generated answer are supported by the supplied evidence passages.",
    },
    FaithfulnessVerdict.PARTIALLY_FAITHFUL.value: {
        "score": 0.5,
        "definition": "Some claims in the generated answer are supported by the supplied evidence, but other material claims lack sufficient support.",
    },
    FaithfulnessVerdict.UNFAITHFUL.value: {
        "score": 0.0,
        "definition": "Material factual claims contradict the supplied evidence or are unsupported by it.",
    },
}

VERDICT_TO_SCORE: Dict[str, float] = {
    FaithfulnessVerdict.FAITHFUL.value: 1.0,
    FaithfulnessVerdict.PARTIALLY_FAITHFUL.value: 0.5,
    FaithfulnessVerdict.UNFAITHFUL.value: 0.0,
}

# Explicit phrases indicating responsible abstention rather than an empty output or hallucination.
ABSTENTION_PATTERNS = [
    r"\bcannot be answered\b",
    r"\bcan(?:not|'t) answer\b",
    r"\bunable to answer\b",
    r"\bnot enough (?:information|evidence|context)\b",
    r"\binsufficient (?:information|evidence|context)\b",
    r"\bdoes not (?:mention|specify|state|provide|contain|indicate)\b",
    r"\bdo not (?:mention|specify|state|provide|contain|indicate)\b",
    r"\bnot (?:mentioned|specified|stated|provided|given|present|found|supported) in (?:the )?(?:provided|supplied|given)?\s*(?:evidence|context|passages?|text)\b",
    r"\bno (?:relevant )?(?:evidence|information|context) (?:was )?(?:provided|found|available)\b",
    r"^\s*unanswerable\s*[.!]?\s*$",
]
_COMPILED_ABSTENTION_REGEXES = [re.compile(p, flags=re.IGNORECASE) for p in ABSTENTION_PATTERNS]


def score_to_relevance_verdict(score: Optional[float]) -> RelevanceVerdict:
    """Maps a numeric relevance score in [0.0, 1.0] to a categorical RelevanceVerdict."""
    if score is None:
        return RelevanceVerdict.ERROR
    if score >= 0.75:
        return RelevanceVerdict.RELEVANT
    if score >= 0.40:
        return RelevanceVerdict.PARTIALLY_RELEVANT
    return RelevanceVerdict.IRRELEVANT


def is_empty_answer(answer: Optional[str]) -> bool:
    """Returns True if the generated answer is None or whitespace-only."""
    return answer is None or str(answer).strip() == ""


def is_explicit_abstention(answer: Optional[str]) -> bool:
    """Detects whether a non-empty answer explicitly abstains due to missing/insufficient evidence.

    Empty strings are explicitly NOT treated as valid abstentions.
    """
    if is_empty_answer(answer):
        return False
    text = str(answer).strip()
    return any(rx.search(text) for rx in _COMPILED_ABSTENTION_REGEXES)


class EvidencePassage(BaseModel):
    """Single retrieved passage supplied to the faithfulness judge."""

    chunk_id: str
    paper_id: Optional[str] = None
    content: str
    section_title: Optional[str] = None
    rank: Optional[int] = None
    score: Optional[float] = None


class FaithfulnessEvalRequest(BaseModel):
    """Structured input contract for evaluating faithfulness and relevance of one RAG answer."""

    question_id: str
    question_text: str
    generated_answer: Optional[str] = ""
    retrieved_passages: List[EvidencePassage] = Field(default_factory=list)
    paper_id: Optional[str] = None
    chunk_ids: List[str] = Field(default_factory=list)
    retrieval_config: Dict[str, Any] = Field(default_factory=dict)

    def resolved_chunk_ids(self) -> List[str]:
        """Returns unique ordered chunk IDs from explicit chunk_ids or retrieved_passages."""
        seen = set()
        ordered: List[str] = []
        for cid in list(self.chunk_ids) + [p.chunk_id for p in self.retrieved_passages]:
            if cid and cid not in seen:
                seen.add(cid)
                ordered.append(cid)
        return ordered

    def non_empty_passages(self) -> List[EvidencePassage]:
        """Returns supplied passages that contain non-whitespace text."""
        return [p for p in self.retrieved_passages if p.content and p.content.strip()]


class FaithfulnessEvalResult(BaseModel):
    """Structured output contract produced by the faithfulness evaluator."""

    question_id: str
    paper_id: Optional[str] = None
    chunk_ids: List[str] = Field(default_factory=list)
    retrieval_config: Dict[str, Any] = Field(default_factory=dict)

    faithfulness_verdict: str
    faithfulness_score: Optional[float] = None
    relevance_score: Optional[float] = None
    relevance_verdict: str = RelevanceVerdict.ERROR.value

    supported_claims: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    brief_justification: str = ""

    judge_model: str
    judge_provider: str
    prompt_version: str
    evaluation_mode: str = "real"  # "real" | "mock" | "deterministic_edge_rule"
    evaluation_status: str = "completed"  # completed | cached | empty_answer | missing_evidence | appropriate_abstention | failed
    execution_time_seconds: float = 0.0
    token_usage: Optional[Dict[str, Any]] = None
    is_valid: bool = True
    error_message: Optional[str] = None


def evaluate_edge_case(
    request: FaithfulnessEvalRequest,
    judge_model: str,
    judge_provider: str,
    prompt_version: str,
) -> Optional[FaithfulnessEvalResult]:
    """Handles deterministic edge cases before calling an LLM judge.

    Policies:
    1. Empty or whitespace-only answer -> NEVER rewarded.
       Marked UNFAITHFUL (0.0), relevance_score=0.0, status='empty_answer'.
    2. Missing/empty evidence passages:
       - Explicit abstention -> FAITHFUL (1.0), relevance_score=0.5, status='appropriate_abstention'.
       - Non-abstaining answer -> UNFAITHFUL (0.0), relevance_score=0.0, status='missing_evidence'.
    3. Non-empty evidence + non-empty answer (including abstentions when evidence exists) ->
       returns None so the LLM judge evaluates whether the claims/abstention are supported.
    """
    chunk_ids = request.resolved_chunk_ids()
    valid_passages = request.non_empty_passages()

    # Policy 1: Empty answers are never automatically rewarded
    if is_empty_answer(request.generated_answer):
        return FaithfulnessEvalResult(
            question_id=request.question_id,
            paper_id=request.paper_id,
            chunk_ids=chunk_ids,
            retrieval_config=request.retrieval_config,
            faithfulness_verdict=FaithfulnessVerdict.UNFAITHFUL.value,
            faithfulness_score=0.0,
            relevance_score=0.0,
            relevance_verdict=RelevanceVerdict.IRRELEVANT.value,
            supported_claims=[],
            unsupported_claims=["Generated answer is empty or missing."],
            supporting_evidence_ids=[],
            brief_justification="Empty or whitespace-only answers do not answer the question and are scored 0.0.",
            judge_model=judge_model,
            judge_provider=judge_provider,
            prompt_version=prompt_version,
            evaluation_mode="deterministic_edge_rule",
            evaluation_status="empty_answer",
            execution_time_seconds=0.0,
            is_valid=True,
        )

    # Policy 2: Missing evidence passages
    if not valid_passages:
        ans_text = str(request.generated_answer).strip()
        if is_explicit_abstention(ans_text):
            return FaithfulnessEvalResult(
                question_id=request.question_id,
                paper_id=request.paper_id,
                chunk_ids=chunk_ids,
                retrieval_config=request.retrieval_config,
                faithfulness_verdict=FaithfulnessVerdict.FAITHFUL.value,
                faithfulness_score=1.0,
                relevance_score=0.5,
                relevance_verdict=RelevanceVerdict.PARTIALLY_RELEVANT.value,
                supported_claims=[],
                unsupported_claims=[],
                supporting_evidence_ids=[],
                brief_justification=(
                    "Appropriate abstention: no evidence passages were retrieved, and the answer "
                    "explicitly declined to make unsupported claims."
                ),
                judge_model=judge_model,
                judge_provider=judge_provider,
                prompt_version=prompt_version,
                evaluation_mode="deterministic_edge_rule",
                evaluation_status="appropriate_abstention",
                execution_time_seconds=0.0,
                is_valid=True,
            )

        return FaithfulnessEvalResult(
            question_id=request.question_id,
            paper_id=request.paper_id,
            chunk_ids=chunk_ids,
            retrieval_config=request.retrieval_config,
            faithfulness_verdict=FaithfulnessVerdict.UNFAITHFUL.value,
            faithfulness_score=0.0,
            relevance_score=0.0,
            relevance_verdict=RelevanceVerdict.IRRELEVANT.value,
            supported_claims=[],
            unsupported_claims=[ans_text],
            supporting_evidence_ids=[],
            brief_justification=(
                "Missing evidence: no retrieved evidence passages were supplied to support the generated claims."
            ),
            judge_model=judge_model,
            judge_provider=judge_provider,
            prompt_version=prompt_version,
            evaluation_mode="deterministic_edge_rule",
            evaluation_status="missing_evidence",
            execution_time_seconds=0.0,
            is_valid=True,
        )

    return None


def validate_judge_response_dict(
    payload: Any,
    supplied_chunk_ids: Sequence[str],
) -> Dict[str, Any]:
    """Validates and normalizes raw JSON dict returned by an LLM judge.

    Raises ValueError if required fields are missing or types/ranges are invalid.
    Filters supporting_evidence_ids to only chunk IDs actually supplied in the request.
    """
    if not isinstance(payload, dict):
        raise ValueError(f"Judge response must be a JSON object, got {type(payload).__name__}.")

    verdict_raw = str(payload.get("faithfulness_verdict", "")).strip().upper()
    if verdict_raw not in VERDICT_TO_SCORE:
        raise ValueError(
            f"Invalid faithfulness_verdict '{verdict_raw}'. Expected one of {list(VERDICT_TO_SCORE.keys())}."
        )

    if "relevance_score" not in payload or payload["relevance_score"] is None:
        raise ValueError("Judge response missing required field 'relevance_score'.")
    try:
        relevance_score = float(payload["relevance_score"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid relevance_score: {payload.get('relevance_score')}") from exc
    if not (0.0 <= relevance_score <= 1.0):
        raise ValueError(f"relevance_score must be in [0.0, 1.0], got {relevance_score}.")

    def _validate_str_list(key: str) -> List[str]:
        val = payload.get(key, [])
        if val is None:
            return []
        if not isinstance(val, list):
            raise ValueError(f"Field '{key}' must be a list of strings, got {type(val).__name__}.")
        return [str(item).strip() for item in val if str(item).strip()]

    supported_claims = _validate_str_list("supported_claims")
    unsupported_claims = _validate_str_list("unsupported_claims")
    raw_evidence_ids = _validate_str_list("supporting_evidence_ids")

    supplied_set = set(supplied_chunk_ids)
    valid_evidence_ids = [cid for cid in raw_evidence_ids if cid in supplied_set]

    justification = str(payload.get("brief_justification", "")).strip()
    if not justification:
        raise ValueError("Judge response missing non-empty 'brief_justification'.")

    # Rubric consistency check: score is strictly derived from canonical verdict
    canonical_score = VERDICT_TO_SCORE[verdict_raw]

    return {
        "faithfulness_verdict": verdict_raw,
        "faithfulness_score": canonical_score,
        "relevance_score": round(relevance_score, 4),
        "relevance_verdict": score_to_relevance_verdict(relevance_score).value,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "supporting_evidence_ids": valid_evidence_ids,
        "brief_justification": justification,
    }


def aggregate_faithfulness_results(
    results: Sequence[FaithfulnessEvalResult],
    allow_mixed_modes: bool = False,
) -> Dict[str, Any]:
    """Aggregates faithfulness and relevance scores across evaluated samples.

    Separates real evaluations from mock evaluations so synthetic dry-runs
    can never be mistaken for real LLM evaluation metrics.
    """
    if not results:
        return {
            "total_records": 0,
            "valid_evaluated_count": 0,
            "failed_count": 0,
            "modes_present": [],
            "mean_faithfulness_score": None,
            "mean_relevance_score": None,
            "verdict_distribution": {},
            "by_mode": {},
        }

    modes = sorted({r.evaluation_mode for r in results})
    if not allow_mixed_modes and "mock" in modes and "real" in modes:
        raise ValueError(
            "Cannot aggregate 'mock' and 'real' evaluation results together unless allow_mixed_modes=True."
        )

    def _summarize(subset: Sequence[FaithfulnessEvalResult]) -> Dict[str, Any]:
        valid = [r for r in subset if r.is_valid and r.faithfulness_score is not None]
        failed = [r for r in subset if not r.is_valid]
        verdict_counts = {
            FaithfulnessVerdict.FAITHFUL.value: 0,
            FaithfulnessVerdict.PARTIALLY_FAITHFUL.value: 0,
            FaithfulnessVerdict.UNFAITHFUL.value: 0,
        }
        status_counts: Dict[str, int] = {}
        for r in subset:
            status_counts[r.evaluation_status] = status_counts.get(r.evaluation_status, 0) + 1
            if r.faithfulness_verdict in verdict_counts:
                verdict_counts[r.faithfulness_verdict] += 1

        rel_vals = [r.relevance_score for r in valid if r.relevance_score is not None]
        mean_faith = (
            round(sum(r.faithfulness_score for r in valid if r.faithfulness_score is not None) / len(valid), 4)
            if valid
            else None
        )
        mean_rel = round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None

        return {
            "total_records": len(subset),
            "valid_evaluated_count": len(valid),
            "failed_count": len(failed),
            "mean_faithfulness_score": mean_faith,
            "mean_relevance_score": mean_rel,
            "verdict_distribution": verdict_counts,
            "status_distribution": status_counts,
        }

    overall = _summarize(results)
    by_mode: Dict[str, Any] = {}
    for mode in modes:
        mode_subset = [r for r in results if r.evaluation_mode == mode]
        by_mode[mode] = _summarize(mode_subset)

    overall["modes_present"] = modes
    overall["contains_mock_results"] = "mock" in modes
    overall["by_mode"] = by_mode
    return overall
